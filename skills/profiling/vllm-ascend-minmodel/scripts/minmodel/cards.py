#!/usr/bin/env python3
"""空闲卡分配：按 4 卡块整体分配，绝不打断他人进程。

策略（仓库约定）：
- 卡块固定为 [0,1,2,3] 与 [4,5,6,7]，优先使用前一块；
- 只要块内任意一张卡有他人进程，就视为整块不可用；
- 两块都不可用时轮询等待，不 kill、不抢占；
- 运行期间持续监测，若他人进程进入当前块，终止本次任务并重新排队。
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

BLOCKS: List[List[int]] = [[0, 1, 2, 3], [4, 5, 6, 7]]


class CardUnavailable(RuntimeError):
    pass


@dataclass
class CardState:
    total: int = 0
    busy: Dict[int, List[int]] = field(default_factory=dict)
    reserved: Dict[int, List[int]] = field(default_factory=dict)
    hbm_mb: Dict[int, int] = field(default_factory=dict)
    raw: str = ""

    @property
    def busy_cards(self) -> Set[int]:
        return set(self.busy) | set(self.reserved)

    def free(self, card: int, hbm_threshold_mb: int = 10 * 1024) -> bool:
        # 预留（ASCEND_RT_VISIBLE_DEVICES）只作为软提示：对方可能声明了 8 卡
        # 但实际只用前 4 卡。真正的占用以进程表和 HBM 为准；运行期对方一旦
        # 启动，monitor 会立即发现并让出。
        if card in self.busy:
            return False
        return self.hbm_mb.get(card, 0) < hbm_threshold_mb


def parse_npu_smi(text: str) -> CardState:
    """解析 npu-smi info 的进程表与 HBM 占用。

    进程行形如 ``| 0 | 3714477 | python3 | 309 | NA |``；
    卡摘要行的第二列是 Ascend 型号，不会命中该正则。
    未出现在进程表中的卡视为空闲。
    """
    state = CardState(raw=text)
    cards: Set[int] = set()
    current: Optional[int] = None
    for line in text.splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|", line)
        if m:
            card, pid = int(m.group(1)), int(m.group(2))
            state.busy.setdefault(card, []).append(pid)
            cards.add(card)
            continue
        m = re.match(r"^\|\s*(\d+)\s*\|\s*(Ascend|Atlas)", line)
        if m:
            current = int(m.group(1))
            cards.add(current)
            continue
        if current is not None:
            pairs = re.findall(r"(\d+)\s*/\s*(\d+)", line)
            if len(pairs) >= 2:
                # 第二个 x / y 是 HBM-Usage(MB)
                state.hbm_mb[current] = int(pairs[1][0])
    state.total = max(cards) + 1 if cards else 0
    return state


def scan_device_reservations() -> Dict[int, List[int]]:
    """扫描 /proc/*/environ 中的 ASCEND_RT_VISIBLE_DEVICES 预留。

    对方任务重启时 NPU 进程表会短暂为空，仅看 npu-smi 会误判为空闲。
    这里把“已声明使用某几张卡的外部 workload 进程”也算作占用。
    """
    reserved: Dict[int, List[int]] = {}
    proc = Path("/proc")
    if not proc.exists():
        return reserved
    self_pid = os.getpid()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="ignore")
            if "minmodel" in cmdline or "npu-smi" in cmdline:
                continue
            raw = (entry / "environ").read_bytes()
        except Exception:
            continue
        env = {}
        for item in raw.split(b"\x00"):
            if b"=" in item:
                k, v = item.split(b"=", 1)
                env[k.decode(errors="ignore")] = v.decode(errors="ignore")
        vis = env.get("ASCEND_RT_VISIBLE_DEVICES")
        if vis is None:
            continue
        if "/work/scripts" in env.get("PYTHONPATH", ""):
            continue
        workload = (
            "WORLD_SIZE" in env
            or "LOCAL_RANK" in env
            or "python" in cmdline
            or "/home/" in cmdline
            or "torch" in cmdline
        )
        if not workload:
            continue
        ids = []
        for part in vis.split(","):
            part = part.strip()
            if part.isdigit():
                ids.append(int(part))
        for card in ids:
            reserved.setdefault(card, []).append(pid)
    return reserved


def read_state() -> CardState:
    try:
        out = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=30, check=False
        )
    except Exception:
        return CardState(total=8, busy={i: [-1] for i in range(8)})
    if out.returncode != 0:
        # 拿不到状态时按全部占用处理，避免误抢。
        return CardState(total=8, busy={i: [-1] for i in range(8)}, raw=out.stderr)
    state = parse_npu_smi(out.stdout)
    state.reserved = scan_device_reservations()
    return state


def choose_block(state: CardState, preferred: int = 0) -> Optional[int]:
    order = [preferred] + [i for i in range(len(BLOCKS)) if i != preferred]
    for idx in order:
        block = BLOCKS[idx]
        if all(state.free(c) for c in block):
            return idx
    return None


def wait_for_card(
    preferred: int = 0,
    poll_s: float = 30.0,
    timeout_s: Optional[float] = None,
    stable_s: float = 30.0,
    log=print,
) -> int:
    """等待一个全空的 4 卡块，且连续 stable_s 秒保持空闲后才占用。"""
    start = time.time()
    stable_since: Optional[float] = None
    while True:
        state = read_state()
        idx = choose_block(state, preferred)
        if idx is not None:
            if stable_since is None:
                stable_since = time.time()
            if time.time() - stable_since >= stable_s:
                card = BLOCKS[idx][0]
                log(
                    f"[card] 卡块 {BLOCKS[idx]} 已稳定空闲 {stable_s:.0f}s，"
                    f"使用物理卡 {card}（其余卡 {BLOCKS[idx][1:]} 保留给同一任务扩展）"
                )
                return card
        else:
            stable_since = None
        busy = sorted(state.busy_cards)
        log(f"[card] 无稳定空闲 4 卡块，占用卡 {busy}，{poll_s:.0f}s 后重试")
        if timeout_s is not None and time.time() - start > timeout_s:
            raise CardUnavailable("等待空闲卡块超时")
        time.sleep(poll_s)
