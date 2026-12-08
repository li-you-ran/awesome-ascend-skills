#!/usr/bin/env python3
"""子进程入口：必须在设置 ASCEND_RT_VISIBLE_DEVICES 之后再导入 vLLM。"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

from . import templates
from .fake_parallel import LogicalParallel


def main() -> int:
    # EngineCore 默认会 fork/起子进程；单卡模拟必须在同进程内应用伪造并行域。
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    spec_path = sys.argv[1]
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    # V4.1 等模型强制 V2；其余默认 V1，避免裁剪掉 Mamba 层后 V2 断言失败。
    if spec.get("runner") == "v2":
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    else:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    workdir = Path(spec["workdir"])
    workdir.mkdir(parents=True, exist_ok=True)
    result_path = workdir / "worker_result.json"
    try:
        cfg_dir = templates.materialize(
            spec["model"],
            str(workdir / "config"),
            num_layers=spec.get("num_layers", 1),
            layer_index=spec.get("layer_index"),
            layer_start=spec.get("layer_start"),
            dtype=spec.get("dtype", "bfloat16"),
            hf_overrides=spec.get("hf_overrides"),
        )
        logical = LogicalParallel(
            tp=int(spec.get("tp", 1)),
            ep=int(spec.get("ep_size", spec.get("ep", 1))),
            pp=1,
            dp=1,
        )
        from . import sim

        result = sim.run(
            str(cfg_dir),
            logical,
            max_model_len=int(spec.get("max_model_len", 128)),
            max_tokens=int(spec.get("max_tokens", 4)),
            profile_dir=str(workdir / "profiler") if spec.get("profile") else None,
            block_size=int(spec.get("block_size", 128)),
            gpu_mem_util=float(spec.get("gpu_mem_util", 0.9)),
        )
        result["model"] = spec["model"]
        result["visible_card"] = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        err = {
            "ok": False,
            "model": spec.get("model"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        result_path.write_text(json.dumps(err, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
