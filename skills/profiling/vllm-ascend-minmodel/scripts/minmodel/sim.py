#!/usr/bin/env python3
"""单卡最小模型运行器：dummy 权重 + 按需减层 + 逻辑分片。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

from . import fake_parallel
from .fake_parallel import LogicalParallel

_PATCHED = False


def _force_text_only(cfg) -> None:
    """多模态模型只画像语言主干：跳过前端 mm processor，但不破坏模型侧 mm 配置。"""
    try:
        from vllm.config.model import ModelConfig

        if not getattr(ModelConfig, "_minmodel_text_patched", False):
            ModelConfig.supports_multimodal_inputs = property(lambda self: False)  # noqa: ARG005
            ModelConfig._minmodel_text_patched = True
    except Exception:
        pass
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        if not getattr(GPUModelRunner, "_minmodel_mamba_patched", False):
            orig_mamba = GPUModelRunner._get_mamba_bufs

            def safe_mamba(self):
                try:
                    return orig_mamba(self)
                except AssertionError:
                    # 裁剪后可能只剩 full-attention 层，此时不需要 Mamba buffer。
                    return None

            GPUModelRunner._get_mamba_bufs = safe_mamba
            GPUModelRunner._minmodel_mamba_patched = True
    except Exception:
        pass


def patch_engine_config(logical: LogicalParallel) -> None:
    """让单 worker 进程看到 world_size=1、TP/EP=N 的并行配置。"""
    global _PATCHED
    if _PATCHED:
        return
    from vllm.engine.arg_utils import EngineArgs

    orig = EngineArgs.create_engine_config

    def patched(self, *args, **kwargs):
        cfg = orig(self, *args, **kwargs)
        if logical.tp * logical.pp > 1:
            # 只保留一个物理 worker；模型侧仍按 tp/pp 分片。
            cfg.parallel_config.world_size = 1
        _force_text_only(cfg)
        return cfg

    EngineArgs.create_engine_config = patched
    _PATCHED = True


def _profile_ctx(profile_dir: str):
    import torch_npu

    level = getattr(torch_npu.profiler.ProfilerLevel, "Level1", None)
    try:
        experimental = torch_npu.profiler._ExperimentalConfig(profiler_level=level)
        return torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            experimental_config=experimental,
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profile_dir),
        )
    except Exception:
        return torch.npu.profile(profile_dir)


def run(
    config_dir: str,
    logical: LogicalParallel,
    max_model_len: int = 128,
    max_tokens: int = 4,
    profile_dir: Optional[str] = None,
    block_size: int = 128,
    gpu_mem_util: float = 0.9,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    fake_parallel.set_logical(logical)
    fake_parallel.install_hooks()
    patch_engine_config(logical)

    from vllm import LLM, SamplingParams

    additional = {
        # 关闭依赖真实通信域的融合通算算子，避免伪造 HCCL 域。
        "enable_fused_mc2": 0,
        "enable_prefill_mc2": False,
        "enable_mc2_hierarchy_comm": False,
        "multistream_overlap_shared_expert": False,
    }
    if extra:
        additional.update(extra)

    t0 = time.time()
    llm = LLM(
        model=config_dir,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        max_num_seqs=1,
        block_size=block_size,
        num_gpu_blocks_override=8,
        gpu_memory_utilization=gpu_mem_util,
        enforce_eager=True,
        trust_remote_code=False,
        tensor_parallel_size=logical.tp,
        enable_expert_parallel=logical.ep > 1,
        distributed_executor_backend="uni",
        additional_config=additional,
        disable_log_stats=True,
    )
    build_s = time.time() - t0

    params = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    prompt = [{"prompt_token_ids": [1, 100, 1000, 100]}]
    t1 = time.time()
    out = llm.generate(prompt, params)
    warm_s = time.time() - t1

    result: Dict[str, Any] = {
        "ok": True,
        "build_s": round(build_s, 3),
        "warmup_s": round(warm_s, 3),
        "output_tokens": len(out[0].outputs[0].token_ids),
        "logical": logical.__dict__,
    }

    if profile_dir:
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        t2 = time.time()
        with _profile_ctx(profile_dir) as prof:
            llm.generate(prompt, params)
            step = getattr(prof, "step", None)
            if step is not None:
                step()
        result["profile_s"] = round(time.time() - t2, 3)
        result["profile_dir"] = profile_dir

    try:
        import torch

        result["peak_mem_mb"] = round(torch.npu.max_memory_allocated() / 1024 / 1024, 1)
    except Exception:
        pass

    return result
