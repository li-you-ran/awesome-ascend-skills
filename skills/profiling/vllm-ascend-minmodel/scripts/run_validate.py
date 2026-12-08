#!/usr/bin/env python3
"""批量验证 A5 支持模型：逐个模型跑 tp=1 与逻辑分片两种模式。

用法（容器内，/work/scripts 下）：
    python3 run_validate.py --out /work/runs/validate --tp-list 1,8 --profile
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

from minmodel import templates


def _run_one(
    model: str,
    tp: int,
    ep: bool,
    profile: bool,
    out: Path,
    opts: Dict,
) -> Dict:
    cmd = [
        sys.executable,
        "-m",
        "minmodel",
        "run",
        "-m",
        model,
        "--tp",
        str(tp),
        "--out",
        str(out / f"{model}_tp{tp}"),
        "--poll",
        "30",
    ]
    if opts.get("ep_size"):
        cmd += ["--ep-size", str(opts["ep_size"])]
    elif ep:
        cmd.append("--ep")
    if opts.get("layer_start") is not None:
        cmd += [
            "--layer-start",
            str(opts["layer_start"]),
            "--num-layers",
            str(opts.get("num_layers", 2)),
        ]
    elif opts.get("layer_index") is not None:
        cmd += ["--layer-index", str(opts["layer_index"])]
    else:
        cmd += ["--num-layers", str(opts.get("num_layers", 1))]
    for key, flag in (
        ("max_model_len", "--max-model-len"),
        ("block_size", "--block-size"),
    ):
        if opts.get(key) is not None:
            cmd += [flag, str(opts[key])]
    if opts.get("gpu_mem_util") is not None:
        cmd += ["--gpu-mem-util", str(opts["gpu_mem_util"])]
    if profile:
        cmd.append("--profile")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 1)
    summary_path = out / f"{model}_tp{tp}" / "summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data["status"] = "ok" if data.get("ok") else "fail"
    else:
        data = {
            "status": "fail",
            "model": model,
            "tp": tp,
            "error": (proc.stderr or proc.stdout)[-1500:],
        }
    data["elapsed_s"] = elapsed
    data["tp"] = tp
    data["ep"] = ep
    return data


def _pick_layer_index(model: str) -> int:
    """优先选第一个 MoE 层，保证 EP 路径被覆盖。"""
    path = templates.TEMPLATES_DIR / f"{model}.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    first = text.get("first_k_dense_replace")
    if isinstance(first, int):
        return max(0, first)
    types = text.get("mlp_layer_types")
    if isinstance(types, list):
        for i, t in enumerate(types):
            if "moe" in str(t).lower():
                return i
    return 0


def _top_line(data: Dict) -> str:
    prof = data.get("top_ops") or {}
    ops = prof.get("top_ops") or []
    if not ops:
        return "-"
    return f"{ops[0]['op']} ({ops[0]['pct']}%)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="minmodel_runs/validate")
    ap.add_argument("--models", default="", help="逗号分隔，默认全部内置模板")
    ap.add_argument("--tp-list", default="1,8")
    ap.add_argument("--layer-index", type=int, default=None, help="默认按模型自动选第一个 MoE 层")
    ap.add_argument("--profile", action="store_true", help="仅对 tp>1 的轮次采集 profiling")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        help="按模型覆盖切分参数，如 kimi_k3:tp=32 或 v41:layer_start=2",
    )
    ap.add_argument(
        "--hf-override",
        action="append",
        default=[],
        help="按模型覆盖 config 字段，如 kimi_k3:attn_res_block_size=6",
    )
    args = ap.parse_args()

    overrides = {}
    for item in args.override:
        model, _, kv = item.partition(":")
        key, _, raw = kv.partition("=")
        if not model or not key:
            raise SystemExit(f"无效 --override: {item}")
        if raw.isdigit():
            value = int(raw)
        else:
            try:
                value = float(raw)
            except ValueError:
                value = raw
        overrides.setdefault(model, {})[key] = value
    for item in args.hf_override:
        model, _, kv = item.partition(":")
        key, _, raw = kv.partition("=")
        if not model or not key:
            raise SystemExit(f"无效 --hf-override: {item}")
        if "," in raw:
            value = [int(x) for x in raw.split(",") if x.strip()]
        elif raw.isdigit():
            value = int(raw)
        else:
            value = raw
        overrides.setdefault(model, {}).setdefault("hf_overrides", {})[key] = value

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()] or [
        t["name"] for t in templates.list_templates()
    ]
    tps = [int(x) for x in args.tp_list.split(",") if x.strip()]

    rows = []
    for model in models:
        meta = next((t for t in templates.list_templates() if t["name"] == model), {})
        opts = dict(overrides.get(model, {}))
        if (
            opts.get("layer_index") is None
            and opts.get("layer_start") is None
            and opts.get("num_layers") is None
        ):
            opts["layer_index"] = (
                args.layer_index if args.layer_index is not None else _pick_layer_index(model)
            )
        model_tps = [int(opts["tp"])] if opts.get("tp") is not None else tps
        for tp in model_tps:
            is_moe = bool(meta.get("num_experts"))
            ep = bool(opts.get("ep_size")) or (is_moe and tp > 1)
            do_profile = args.profile and tp > 1
            print(
                f"[validate] {model} tp={tp} ep={ep} opts={opts} profile={do_profile}",
                flush=True,
            )
            data = _run_one(model, tp, ep, do_profile, out, opts)
            rows.append(data)
            (out / "validation_report.json").write_text(
                json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    lines = [
        "| 模型 | TP | EP | 状态 | 构建(s) | 预热(s) | 峰值显存(MB) | Top1 算子 | 备注 |",
        "|------|----|----|------|--------:|--------:|-------------:|-----------|------|",
    ]
    for r in rows:
        lines.append(
            "| {model} | {tp} | {ep} | {status} | {build} | {warm} | {mem} | {top} | {note} |".format(
                model=r.get("model"),
                tp=r.get("tp"),
                ep=r.get("ep"),
                status=r.get("status"),
                build=r.get("build_s", "-"),
                warm=r.get("warmup_s", "-"),
                mem=r.get("peak_mem_mb", "-"),
                top=_top_line(r),
                note=(r.get("error") or "")[:80].replace("\n", " "),
            )
        )
    (out / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = sum(1 for r in rows if r.get("status") == "ok")
    print(f"[validate] 完成：{ok}/{len(rows)} 成功，报告 {out}/validation_report.md")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
