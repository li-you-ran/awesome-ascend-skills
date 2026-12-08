#!/usr/bin/env python3
"""逻辑分片：单进程内伪造 TP/EP 通信域。

只伪造“域的大小和 rank”，不伪造通信时间：
- 权重/激活按 N 卡分片后的 shape 构建，等价于真实单卡上的计算量；
- all_reduce / all_gather 等按真实语义补齐 shape，但不产生 HCCL 通信；
- 因此采集到的是“单卡计算 + 访存”画像，不含通信耗时。
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType
from typing import Any, Optional

import torch


@dataclass
class LogicalParallel:
    tp: int = 1
    ep: int = 1
    pp: int = 1
    dp: int = 1


_STATE = LogicalParallel()


def set_logical(parallel: LogicalParallel) -> None:
    global _STATE
    _STATE = parallel


def get_logical() -> LogicalParallel:
    return _STATE


def _all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    return input_


def _all_reduce_dict(self, data: dict, op=None):  # noqa: ARG001
    return data


def _all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if self.world_size == 1:
        return input_
    return torch.cat([input_] * self.world_size, dim=dim)


def _all_gatherv(self, input_, sizes=None, dim=0, output=None):  # noqa: ARG001
    if self.world_size == 1:
        return output if output is not None else input_
    out = torch.cat([input_] * self.world_size, dim=dim)
    if output is not None:
        output.copy_(out[: output.numel()].view_as(output))
        return output
    return out


def _reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if self.world_size == 1:
        return input_
    size = input_.size(dim) // self.world_size
    idx = [slice(None)] * input_.dim()
    idx[dim] = slice(self.rank_in_group * size, (self.rank_in_group + 1) * size)
    return input_[tuple(idx)].contiguous()


def _reduce_scatterv(self, input_, sizes=None, dim=0, output=None):  # noqa: ARG001
    return _reduce_scatter(self, input_, dim)


def _gather(self, input_: torch.Tensor, dst: int = 0, dim: int = -1) -> torch.Tensor:  # noqa: ARG001
    if self.world_size == 1:
        return input_
    return torch.cat([input_] * self.world_size, dim=dim)


def _broadcast(self, input_: torch.Tensor, src: int = 0):  # noqa: ARG001
    return input_


def _broadcast_object(self, obj: Any = None, src: int = 0):  # noqa: ARG001
    return obj


def _broadcast_object_list(self, obj_list, src=0, group=None):  # noqa: ARG001
    return obj_list


def _broadcast_tensor_dict(self, tensor_dict, src=0):  # noqa: ARG001
    return tensor_dict


def _send(self, tensor, dst=None):  # noqa: ARG001
    return None


def _recv(self, size, dtype, src=None):  # noqa: ARG001
    return torch.empty(size, dtype=dtype, device=self.device)


def _barrier(self):
    return None


def _noop(self, *args, **kwargs):  # noqa: ARG001
    return None


def _graph_capture(self, graph_capture_context=None):  # noqa: ARG001
    @contextmanager
    def _ctx():
        yield None

    return _ctx()


def _make_fake(base, world_size: int, rank: int, name: str):
    group = copy.copy(base)
    group.world_size = world_size
    group.rank = rank
    group.rank_in_group = rank
    group.ranks = list(range(world_size))
    group.unique_name = name
    # 关闭设备通信器，强制走非融合通信分支，避免伪造 HCCL 域。
    group.device_communicator = None
    group.use_device_communicator = False
    group.use_custom_op_call = False
    group.use_cpu_custom_send_recv = False
    group.all_reduce = MethodType(_all_reduce, group)
    group.all_reduce_dict = MethodType(_all_reduce_dict, group)
    group.all_gather = MethodType(_all_gather, group)
    group.all_gatherv = MethodType(_all_gatherv, group)
    group.reduce_scatter = MethodType(_reduce_scatter, group)
    group.reduce_scatterv = MethodType(_reduce_scatterv, group)
    # 自定义算子 torch.ops.vllm.all_reduce 会直接走 *_out_place 分支。
    group._all_reduce_out_place = MethodType(_all_reduce, group)
    group._all_gather_out_place = MethodType(_all_gather, group)
    group._reduce_scatter_out_place = MethodType(_reduce_scatter, group)
    group.gather = MethodType(_gather, group)
    group.broadcast = MethodType(_broadcast, group)
    group.broadcast_object = MethodType(_broadcast_object, group)
    group.broadcast_object_list = MethodType(_broadcast_object_list, group)
    group.broadcast_tensor_dict = MethodType(_broadcast_tensor_dict, group)
    group.send = MethodType(_send, group)
    group.recv = MethodType(_recv, group)
    group.barrier = MethodType(_barrier, group)
    group.destroy = MethodType(_noop, group)
    group.graph_capture = MethodType(_graph_capture, group)
    return group


def install_ascend(tp: int, ep: int) -> None:
    """伪造 vllm-ascend 自己的细粒度并行 group（MC2/OTP/MLP-TP 等）。"""
    try:
        import vllm_ascend.distributed.parallel_state as aps
    except Exception:
        return
    world = aps.get_world_group()
    fake = _make_fake(world, tp, 0, "minmodel_ascend_tp")
    for name in ("_MC2", "_MLP_TP", "_OTP", "_LMTP", "_EMBED_TP", "_P_TP", "_DYNAMIC_EPLB"):
        setattr(aps, name, fake)
    kvpp = _make_fake(world, tp, 0, "minmodel_kvpp")
    setattr(aps, "_KVPP", kvpp)
    # vLLM 自定义算子按 unique_name 查 _groups，必须注册。
    try:
        import vllm.distributed.parallel_state as ps

        for group in (fake, kvpp):
            ps._groups[group.unique_name] = (lambda g=group: g)
    except Exception:
        pass


def install(tp: Optional[int] = None, ep: Optional[int] = None, pp: int = 1) -> None:
    """在 init_distributed_environment 之后调用，替换全局并行 group。"""
    import vllm.distributed.parallel_state as ps

    tp = int(tp if tp is not None else _STATE.tp)
    ep = int(ep if ep is not None else _STATE.ep)
    world = ps.get_world_group()

    fake_tp = _make_fake(world, tp, 0, "minmodel_tp")
    fake_pp = _make_fake(world, pp, 0, "minmodel_pp")
    fake_ep = _make_fake(world, ep, 0, "minmodel_ep")
    fake_dp = world

    ps._TP = fake_tp
    ps._PP = fake_pp
    ps._EP = fake_ep
    ps._DP = fake_dp
    ps._PCP = fake_pp
    ps._DCP = fake_pp
    ps._ETP = fake_tp
    ps._ENGRAM_DP = fake_dp
    ps._EPLB = fake_tp
    for group in (fake_tp, fake_pp, fake_ep):
        ps._groups[group.unique_name] = (lambda g=group: g)
    install_ascend(tp, ep)


def install_hooks() -> None:
    """把 vLLM 的并行初始化替换为“只建假域、不建真实通信组”。"""
    import vllm.distributed.parallel_state as ps

    if getattr(ps, "_minmodel_hooked", False):
        return

    def fake_initialize(
        tensor_model_parallel_size: int = 1,
        pipeline_model_parallel_size: int = 1,
        prefill_context_model_parallel_size: int = 1,
        decode_context_model_parallel_size: Optional[int] = 1,
        backend: Optional[str] = None,
    ) -> None:  # noqa: ARG001
        install(
            tp=_STATE.tp or tensor_model_parallel_size,
            ep=_STATE.ep,
            pp=1,
        )

    ps.initialize_model_parallel = fake_initialize
    ps._minmodel_hooked = True

    # vllm-ascend 有独立的并行初始化入口，必须一起替换。
    try:
        import sys

        import vllm_ascend.distributed.parallel_state as aps

        orig_ascend = aps.init_ascend_model_parallel

        def fake_ascend_init(parallel_config=None, engram_config=None):  # noqa: ARG001
            install(tp=_STATE.tp, ep=_STATE.ep, pp=1)

        aps.init_ascend_model_parallel = fake_ascend_init
        # worker.py 可能已经用 from-import 绑定过原函数，逐个模块替换。
        for mod in list(sys.modules.values()):
            if getattr(mod, "init_ascend_model_parallel", None) is orig_ascend:
                setattr(mod, "init_ascend_model_parallel", fake_ascend_init)
    except Exception:
        pass
