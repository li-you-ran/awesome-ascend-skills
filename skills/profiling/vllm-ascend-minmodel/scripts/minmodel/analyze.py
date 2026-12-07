#!/usr/bin/env python3
"""解析 torch_npu profiler 输出，生成 top 算子表。"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _read_csv(path: Path) -> List[dict]:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    return []


def _pick(row: dict, names: List[str]) -> Optional[str]:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    lowered = {k.lower(): k for k in row}
    for name in names:
        key = lowered.get(name.lower())
        if key and row[key] not in (None, ""):
            return row[key]
    return None


def _to_float(value: str) -> float:
    if value is None:
        return 0.0
    m = _NUM.search(str(value).replace(",", ""))
    return float(m.group(0)) if m else 0.0


def _find(root: Path, names: List[str]) -> Optional[Path]:
    for name in names:
        hits = sorted(root.rglob(name))
        if hits:
            return hits[0]
    return None


def parse_profiler(profile_dir: str, top_n: int = 20) -> Dict:
    root = Path(profile_dir)
    if not root.exists():
        return {"ok": False, "error": f"profiler 目录不存在: {profile_dir}"}

    stat = _find(root, ["op_statistic.csv", "operator_statistic.csv"])
    if stat:
        rows = _read_csv(stat)
        agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"calls": 0.0, "total_us": 0.0})
        for row in rows:
            op = _pick(row, ["OP Type", "Op Type", "Operator", "Name", "Type"])
            if not op:
                continue
            calls = _to_float(_pick(row, ["Count", "CALLS", "Calls"])) or 1.0
            total = _to_float(_pick(row, ["Total Time(us)", "Total Time (us)", "Total Time", "Duration(us)"]))
            agg[op]["calls"] += calls
            agg[op]["total_us"] += total
        ops = [
            {"op": k, "calls": int(v["calls"]), "total_us": round(v["total_us"], 2)}
            for k, v in agg.items()
        ]
        source = str(stat)
    else:
        kern = _find(root, ["kernel_details.csv", "kernel_detail.csv"])
        if not kern:
            return {
                "ok": False,
                "error": "未找到 op_statistic.csv / kernel_details.csv",
                "files": [str(p) for p in root.rglob("*.csv")][:20],
            }
        rows = _read_csv(kern)
        agg = defaultdict(lambda: {"calls": 0.0, "total_us": 0.0})
        for row in rows:
            op = _pick(row, ["Name", "OP Type", "Op Type", "Type"])
            if not op:
                continue
            dur = _to_float(_pick(row, ["Duration(us)", "Duration (us)", "Duration"]))
            agg[op]["calls"] += 1
            agg[op]["total_us"] += dur
        ops = [
            {"op": k, "calls": int(v["calls"]), "total_us": round(v["total_us"], 2)}
            for k, v in agg.items()
        ]
        source = str(kern)

    ops.sort(key=lambda x: x["total_us"], reverse=True)
    total_us = sum(o["total_us"] for o in ops) or 1.0
    for o in ops:
        o["pct"] = round(100.0 * o["total_us"] / total_us, 2)
        o["avg_us"] = round(o["total_us"] / max(1, o["calls"]), 2)

    result = {
        "ok": True,
        "source": source,
        "total_us": round(total_us, 2),
        "op_count": len(ops),
        "top_ops": ops[:top_n],
    }
    out = root / "top_ops.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = root / "top_ops.md"
    lines = [
        "| # | 算子 | 调用次数 | 总耗时(us) | 占比(%) | 平均(us) |",
        "|---|------|---------:|-----------:|--------:|---------:|",
    ]
    for i, o in enumerate(ops[:top_n], 1):
        lines.append(
            f"| {i} | {o['op']} | {o['calls']} | {o['total_us']} | {o['pct']} | {o['avg_us']} |"
        )
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
