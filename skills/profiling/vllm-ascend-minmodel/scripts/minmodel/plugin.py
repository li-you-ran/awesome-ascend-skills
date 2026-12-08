"""vLLM 通用插件：逻辑 TP/EP 分片 + 最小模型构建。

加载：本包通过 ``vllm.general_plugins`` 入口被 vLLM 发现，装上即加载；
多个插件共存时可用 ``VLLM_PLUGINS=minmodel`` 限定只加载本插件。

激活：只有拉起命令显式带上 ``--additional-config`` 且包含 ``minmodel`` 段时才生效：

    vllm serve Qwen/Qwen3.6-27B \
      --additional-config '{"minmodel": {"tp": 8, "ep": 8, "num_layers": 1}}'

不带该参数时，插件只做一次无害的方法替换，完全不改写任何配置，不影响正常业务。
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from .fake_parallel import LogicalParallel

logger = logging.getLogger(__name__)

_SPEC_KEY = "minmodel"
_DEFAULT_MODEL_LEN = 128

# 依赖真实通信域的融合通算算子在单卡模拟下必须关闭。
_SIM_ADDITIONAL_CONFIG = {
    "enable_fused_mc2": 0,
    "enable_prefill_mc2": False,
    "enable_mc2_hierarchy_comm": False,
    "multistream_overlap_shared_expert": False,
}

_ACTIVE = False


def _env_active() -> bool:
    return os.getenv("VLLM_MINMODEL_ENABLE") == "1"


def _env_spec() -> Dict[str, Any]:
    """兼容纯环境变量激活（供子进程与旧用法使用）。"""
    return {
        "tp": int(os.getenv("VLLM_MINMODEL_TP", "1")),
        "ep": int(os.getenv("VLLM_MINMODEL_EP", "1")),
    }


def _logical(spec: Dict[str, Any]) -> LogicalParallel:
    return LogicalParallel(
        tp=int(spec.get("tp", spec.get("tensor_parallel_size", 1))),
        ep=int(spec.get("ep", spec.get("ep_size", 1))),
        pp=1,
        dp=1,
    )


def _take_spec(engine_args: Any) -> Optional[Dict[str, Any]]:
    """从 EngineArgs.additional_config 取出并移除 ``minmodel`` 段。"""
    additional = getattr(engine_args, "additional_config", None)
    if not isinstance(additional, dict):
        return None
    spec = additional.pop(_SPEC_KEY, None)
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(
            f"additional_config.{_SPEC_KEY} 必须是 JSON 对象，当前为 {type(spec).__name__}"
        )
    return spec


def _materialize_model(engine_args: Any, spec: Dict[str, Any]) -> None:
    """按内置模板或本地 config 生成裁剪后的模型目录。"""
    keys = ("template", "model", "num_layers", "layer_index", "layer_start", "hf_overrides")
    if not any(k in spec for k in keys):
        return
    from . import templates

    source = spec.get("template") or spec.get("model") or engine_args.model
    workdir = Path(spec.get("workdir") or tempfile.mkdtemp(prefix="minmodel_"))
    out = templates.materialize(
        source,
        str(workdir / "config"),
        num_layers=int(spec.get("num_layers", 1)),
        layer_index=spec.get("layer_index"),
        layer_start=spec.get("layer_start"),
        dtype=spec.get("dtype"),
        hf_overrides=spec.get("hf_overrides"),
    )
    logger.info("minmodel: 使用裁剪后的模型目录 %s（来源 %s）", out, source)
    engine_args.model = str(out)


def _apply_engine_args(engine_args: Any, spec: Dict[str, Any]) -> None:
    """把 minmodel 段翻译成 EngineArgs 配置。"""
    logical = _logical(spec)
    max_len = int(spec.get("max_model_len", _DEFAULT_MODEL_LEN))
    engine_args.load_format = spec.get("load_format", "dummy")
    engine_args.skip_tokenizer_init = True
    engine_args.tensor_parallel_size = logical.tp
    engine_args.enable_expert_parallel = logical.ep > 1
    # world_size 被压到 1，必须用单进程执行器，避免真的拉起 N 个 worker。
    engine_args.distributed_executor_backend = "uni"
    engine_args.enforce_eager = True
    engine_args.max_model_len = max_len
    engine_args.max_num_batched_tokens = int(spec.get("max_num_batched_tokens", max_len))
    engine_args.max_num_seqs = int(spec.get("max_num_seqs", 1))
    engine_args.block_size = int(spec.get("block_size", 128))
    engine_args.num_gpu_blocks_override = int(spec.get("num_gpu_blocks_override", 8))
    engine_args.gpu_memory_utilization = float(spec.get("gpu_mem_util", 0.9))

    additional = dict(engine_args.additional_config or {})
    for key, value in _SIM_ADDITIONAL_CONFIG.items():
        additional.setdefault(key, value)
    engine_args.additional_config = additional

    _materialize_model(engine_args, spec)


def _activate(spec: Dict[str, Any]) -> None:
    """安装伪造并行域；同时写回环境变量，保证派生的 worker 进程一致。"""
    global _ACTIVE
    from . import fake_parallel

    logical = _logical(spec)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ["VLLM_MINMODEL_ENABLE"] = "1"
    os.environ["VLLM_MINMODEL_TP"] = str(logical.tp)
    os.environ["VLLM_MINMODEL_EP"] = str(logical.ep)
    fake_parallel.set_logical(logical)
    if not _ACTIVE:
        fake_parallel.install_hooks()
        _ACTIVE = True


def _after_config(cfg: Any) -> None:
    from . import sim

    # 只保留一个物理 worker；模型侧仍按 tp/ep 分片。
    cfg.parallel_config.world_size = 1
    sim._force_text_only(cfg)


def register() -> None:
    from vllm.engine.arg_utils import EngineArgs

    if not getattr(EngineArgs, "_minmodel_hooked", False):
        orig_create_engine_config = EngineArgs.create_engine_config

        def create_engine_config(self, *args, **kwargs):
            spec = _take_spec(self)
            env_only = spec is None
            if env_only and _env_active():
                # 纯环境变量激活：只做逻辑分片，不改写用户的其余配置。
                spec = _env_spec()
            if spec is not None:
                if not env_only:
                    _apply_engine_args(self, spec)
                _activate(spec)
            cfg = orig_create_engine_config(self, *args, **kwargs)
            if spec is not None:
                _after_config(cfg)
            return cfg

        EngineArgs.create_engine_config = create_engine_config
        EngineArgs._minmodel_hooked = True

    # worker 进程不会构造 EngineArgs，靠环境变量在这里直接装上伪造域。
    if _env_active():
        _activate(_env_spec())
