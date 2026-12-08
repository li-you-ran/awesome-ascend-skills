"""vLLM 通用插件入口。

安装为 Python 包后，vLLM 启动时会通过 ``vllm.general_plugins`` 入口自动加载；
只有显式设置 ``VLLM_MINMODEL_ENABLE=1`` 才会改写并行初始化，避免影响正常业务。
"""
from __future__ import annotations

import os


def register() -> None:
    if os.getenv("VLLM_MINMODEL_ENABLE") != "1":
        return
    from . import fake_parallel, sim
    from .fake_parallel import LogicalParallel

    logical = LogicalParallel(
        tp=int(os.getenv("VLLM_MINMODEL_TP", "1")),
        ep=int(os.getenv("VLLM_MINMODEL_EP", "1")),
        pp=1,
        dp=1,
    )
    fake_parallel.set_logical(logical)
    fake_parallel.install_hooks()
    sim.patch_engine_config(logical)
