"""vLLM 通用插件：逻辑 TP/EP 分片 + 最小模型构建。

加载：本包通过 ``vllm.general_plugins`` 入口被 vLLM 发现，装上即加载；
多个插件共存时可用 ``VLLM_PLUGINS=minmodel`` 限定只加载本插件。

激活：只有拉起命令显式带上 ``--additional-config`` 且包含 ``minmodel`` 段时才生效：

    vllm serve Qwen/Qwen3.6-27B \
      --additional-config '{"minmodel": {"tp": 8, "ep": 8, "num_layers": 1}}'

参数随 ``VllmConfig.additional_config`` 一起传入 worker 进程，worker 里按同一段配置
自行安装伪造并行域，不依赖额外的环境变量通道。不带该参数时插件对业务零影响。
"""
from __future__ import annotations

import logging
import os
import sys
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


def _spec_from(additional_config: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(additional_config, dict):
        return None
    spec = additional_config.get(_SPEC_KEY)
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError(
            f"additional_config.{_SPEC_KEY} 必须是 JSON 对象，当前为 {type(spec).__name__}"
        )
    return spec


def _spec_from_vllm_config(vllm_config: Any) -> Optional[Dict[str, Any]]:
    return _spec_from(getattr(vllm_config, "additional_config", None))


def _logical(spec: Dict[str, Any]) -> LogicalParallel:
    return LogicalParallel(
        tp=int(spec.get("tp", spec.get("tensor_parallel_size", 1))),
        ep=int(spec.get("ep", spec.get("ep_size", 1))),
        pp=1,
        dp=1,
    )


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
    """在当前进程安装伪造并行域。"""
    global _ACTIVE
    from . import fake_parallel

    # vLLM 自身的进程控制开关，与本插件的参数通道无关。
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    fake_parallel.set_logical(_logical(spec))
    if not _ACTIVE:
        fake_parallel.install_hooks()
        _ACTIVE = True


def _activate_from_vllm_config(vllm_config: Any) -> None:
    spec = _spec_from_vllm_config(vllm_config)
    if spec is not None:
        _activate(spec)


def _after_config(cfg: Any) -> None:
    from . import sim

    # 只保留一个物理 worker；模型侧仍按 tp/ep 分片。
    cfg.parallel_config.world_size = 1
    sim._force_text_only(cfg)


def _hook_worker_distributed_init() -> None:
    """worker 进程在分布式初始化前，从 VllmConfig 里取 minmodel 段并激活。"""
    try:
        from vllm_ascend.worker.worker import NPUWorker

        orig = NPUWorker._init_worker_distributed_environment
        if not getattr(orig, "_minmodel_hooked", False):

            def init_worker_distributed_environment(self):
                _activate_from_vllm_config(getattr(self, "vllm_config", None))
                return orig(self)

            init_worker_distributed_environment._minmodel_hooked = True
            NPUWorker._init_worker_distributed_environment = init_worker_distributed_environment
    except Exception:  # noqa: BLE001 - 非 Ascend 环境或版本差异时降级
        pass

    try:
        import vllm.v1.worker.gpu_worker as gpu_worker

        orig_fn = gpu_worker.init_worker_distributed_environment
        if not getattr(orig_fn, "_minmodel_hooked", False):

            def hook(vllm_config, *args, **kwargs):
                _activate_from_vllm_config(vllm_config)
                return orig_fn(vllm_config, *args, **kwargs)

            hook._minmodel_hooked = True
            gpu_worker.init_worker_distributed_environment = hook
            for mod in list(sys.modules.values()):
                if getattr(mod, "init_worker_distributed_environment", None) is orig_fn:
                    setattr(mod, "init_worker_distributed_environment", hook)
    except Exception:  # noqa: BLE001
        pass


def _hook_ascend_config() -> None:
    """绕过 vllm-ascend 对 additional_config 未知键的校验（minmodel 段由本插件消费）。"""
    try:
        from vllm_ascend import ascend_config

        orig = ascend_config.init_ascend_config
        if getattr(orig, "_minmodel_hooked", False):
            return

        def init_ascend_config(vllm_config):
            additional = getattr(vllm_config, "additional_config", None)
            hidden = None
            if isinstance(additional, dict):
                hidden = additional.pop(_SPEC_KEY, None)
            try:
                return orig(vllm_config)
            finally:
                if hidden is not None:
                    additional[_SPEC_KEY] = hidden

        init_ascend_config._minmodel_hooked = True
        ascend_config.init_ascend_config = init_ascend_config
        # 各模块可能已经 from-import 过原函数，逐个替换。
        for mod in list(sys.modules.values()):
            if getattr(mod, "init_ascend_config", None) is orig:
                setattr(mod, "init_ascend_config", init_ascend_config)
    except Exception:  # noqa: BLE001
        pass


def register() -> None:
    from vllm.engine.arg_utils import EngineArgs

    _hook_ascend_config()
    _hook_worker_distributed_init()

    if not getattr(EngineArgs, "_minmodel_hooked", False):
        orig_create_engine_config = EngineArgs.create_engine_config

        def create_engine_config(self, *args, **kwargs):
            spec = _spec_from(getattr(self, "additional_config", None))
            if spec is not None:
                _apply_engine_args(self, spec)
                _activate(spec)
            cfg = orig_create_engine_config(self, *args, **kwargs)
            if spec is not None:
                _after_config(cfg)
            return cfg

        EngineArgs.create_engine_config = create_engine_config
        EngineArgs._minmodel_hooked = True
