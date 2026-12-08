#!/usr/bin/env python3
"""minmodel 命令行：最小模型构建、性能穿刺与 top 算子分析。"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Set

from . import analyze, cards, templates

SCRIPTS_DIR = Path(__file__).resolve().parent.parent


def _descendants(pid: int) -> Set[int]:
    children = {}
    proc = Path("/proc")
    if not proc.exists():
        return {pid}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text().split()
            ppid = int(stat[3])
        except Exception:
            continue
        children.setdefault(ppid, []).append(int(entry.name))
    seen: Set[int] = set()
    stack = [pid]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(children.get(cur, []))
    return seen


def _card_pids(card: int) -> List[int]:
    return cards.read_state().busy.get(card, [])


def _spawn_worker(spec_path: Path, card: int, env_extra: dict) -> subprocess.Popen:
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(card)
    env["PYTHONPATH"] = str(SCRIPTS_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(env_extra)
    return subprocess.Popen(
        [sys.executable, "-m", "minmodel.worker", str(spec_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        preexec_fn=os.setsid,
    )


def _monitor(proc: subprocess.Popen, card: int, interval: float, stream: bool) -> tuple:
    """运行期监测：出现非本进程树的 PID 即判定被打断。"""
    import threading

    def _pump():
        if proc.stdout is None:
            return
        for line in proc.stdout:
            if stream:
                print(line.rstrip(), flush=True)

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()
    external = False
    last_check = 0.0
    while proc.poll() is None:
        now = time.time()
        if now - last_check < interval:
            time.sleep(0.2)
            continue
        last_check = now
        allowed = _descendants(proc.pid)
        pids = _card_pids(card)
        alien = [p for p in pids if p not in allowed]
        if alien:
            external = True
            print(f"[card] 检测到卡 {card} 被其他进程占用 {alien}，终止本次任务并重新排队", file=sys.stderr)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
            break
    rc = proc.wait()
    return rc, external


def cmd_list(_: argparse.Namespace) -> int:
    rows = templates.list_templates()
    print(f"{'模板':<22} {'model_type':<18} {'layers':>6} {'hidden':>7} {'experts':>8}")
    print("-" * 70)
    for r in rows:
        print(
            f"{r['name']:<22} {str(r['model_type']):<18} "
            f"{str(r['num_hidden_layers']):>6} {str(r['hidden_size']):>7} {str(r['num_experts']):>8}"
        )
    print(f"\n共 {len(rows)} 个内置模板，目录：{templates.TEMPLATES_DIR}")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    state = cards.read_state()
    print("== 卡状态 ==")
    for i in range(state.total or 8):
        pids = state.busy.get(i) or state.reserved.get(i)
        hbm = state.hbm_mb.get(i)
        print(
            f"NPU {i}: {'占用 ' + str(pids) if pids else '空闲'}"
            + (f"，HBM {hbm}MB" if hbm is not None else "")
        )
    print("\n== vLLM / vllm-ascend ==")
    code = (
        "import importlib.util, torch, torch_npu, vllm;"
        "s=importlib.util.find_spec('vllm_ascend');"
        "print('vllm', vllm.__version__);"
        "print('torch', torch.__version__, 'torch_npu', torch_npu.__version__);"
        "print('vllm_ascend', s.submodule_search_locations[0] if s else '未安装')"
    )
    subprocess.run([sys.executable, "-c", code], check=False)
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    result = analyze.parse_profiler(args.profile_dir, top_n=args.top_n)
    if not result.get("ok"):
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 1
    print(f"总耗时 {result['total_us']} us，算子种类 {result['op_count']}")
    print(f"{'#':>3} {'算子':<50} {'次数':>8} {'总耗时(us)':>12} {'占比%':>7}")
    for i, op in enumerate(result["top_ops"], 1):
        name = op["op"] if len(op["op"]) <= 50 else op["op"][:47] + "..."
        print(f"{i:>3} {name:<50} {op['calls']:>8} {op['total_us']:>12} {op['pct']:>7}")
    return 0


def _pick_runner(model: str, requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        mt = templates.model_type(model)
    except Exception:
        return "v1"
    # V4.1 在 A5 上强制要求 V2 runner。
    return "v2" if mt == "deepseek_v41" else "v1"


def _parse_hf_overrides(items: List[str]) -> dict:
    out = {}
    for item in items:
        key, _, raw = item.partition("=")
        if not key:
            continue
        if "," in raw:
            out[key] = [int(x) for x in raw.split(",") if x.strip()]
        elif raw.isdigit():
            out[key] = int(raw)
        else:
            try:
                out[key] = float(raw)
            except ValueError:
                out[key] = raw
    return out


def cmd_run(args: argparse.Namespace) -> int:
    out = Path(args.out or f"minmodel_runs/{args.model.replace('/', '_')}_{int(time.time())}")
    out.mkdir(parents=True, exist_ok=True)
    spec = {
        "model": args.model,
        "workdir": str(out.resolve()),
        "num_layers": args.num_layers,
        "layer_index": args.layer_index,
        "tp": args.tp,
        "ep": args.tp if args.ep else 1,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "profile": args.profile,
        "dtype": "bfloat16",
        "runner": _pick_runner(args.model, args.runner),
    }
    spec_path = out / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    attempt = 0
    while True:
        attempt += 1
        if args.card is not None:
            if not cards.read_state().free(args.card):
                print(f"[card] 指定卡 {args.card} 已被占用，等待释放", file=sys.stderr)
            card = args.card
            if not cards.read_state().free(card):
                if args.wait_timeout and attempt * args.poll > args.wait_timeout:
                    return 2
                time.sleep(args.poll)
                continue
        else:
            card = cards.wait_for_card(
                preferred=args.prefer_block,
                poll_s=args.poll,
                timeout_s=args.wait_timeout or None,
            )
        print(f"[minmodel] 尝试 {attempt}: {args.model} tp={args.tp} ep={spec['ep']} card={card}")

        proc = _spawn_worker(spec_path, card, {})
        rc, external = _monitor(proc, card, args.monitor_interval, stream=not args.quiet)

        if external and (args.retries == 0 or attempt <= args.retries):
            print("[card] 等待空闲卡后重试", file=sys.stderr)
            time.sleep(args.poll)
            continue
        break

    result_path = out / "worker_result.json"
    if not result_path.exists():
        print(f"[minmodel] 失败：未生成 {result_path}", file=sys.stderr)
        return rc or 1
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not result.get("ok"):
        print(json.dumps(result, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.profile:
        prof = analyze.parse_profiler(str(out / "profiler"), top_n=args.top_n)
        result["top_ops"] = prof
        print(f"\n== Top 算子（{args.model}）==")
        print(f"总耗时 {prof.get('total_us')} us")
        for i, op in enumerate(prof.get("top_ops", [])[: args.top_n], 1):
            print(f"{i:>3}. {op['op'][:70]:<70} {op['total_us']:>10} us  {op['pct']:>6}%")
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[minmodel] 结果目录：{out.resolve()}")
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="minmodel", description="单卡最小模型构建 / profiling / top 算子分析")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="列出内置模型模板").set_defaults(func=cmd_list)
    sub.add_parser("doctor", help="检查卡状态与 vLLM 环境").set_defaults(func=cmd_doctor)

    a = sub.add_parser("analyze", help="分析已有 profiler 目录")
    a.add_argument("profile_dir")
    a.add_argument("--top-n", type=int, default=20)
    a.set_defaults(func=cmd_analyze)

    r = sub.add_parser("run", help="构建最小模型并可选采集 profiling")
    r.add_argument("--model", "-m", required=True, help="内置模板名或 config 目录")
    r.add_argument("--num-layers", type=int, default=1, help="保留的层数，0 表示沿用原 config")
    r.add_argument("--layer-index", type=int, default=None, help="只保留指定层（按 layer_types 选择层型）")
    r.add_argument("--layer-start", type=int, default=None, help="保留 [start, start+num_layers) 层窗口")
    r.add_argument("--tp", type=int, default=1, help="逻辑张量并行度（单卡模拟）")
    r.add_argument("--ep", action="store_true", help="开启逻辑专家并行（EP=tp）")
    r.add_argument("--ep-size", type=int, default=None, help="显式指定逻辑 EP 大小，覆盖 --ep")
    r.add_argument("--block-size", type=int, default=128, help="KV cache block size")
    r.add_argument("--gpu-mem-util", type=float, default=0.9, help="显存利用率")
    r.add_argument("--max-model-len", type=int, default=128)
    r.add_argument("--max-tokens", type=int, default=4)
    r.add_argument("--profile", action="store_true", help="采集 torch_npu profiling")
    r.add_argument("--runner", choices=["auto", "v1", "v2"], default="auto", help="Model Runner 版本")
    r.add_argument(
        "--hf-override",
        action="append",
        default=[],
        help="覆盖 config 字段，如 attn_res_block_size=6 或 compress_ratios=2,2",
    )
    r.add_argument("--out", default=None)
    r.add_argument("--card", type=int, default=None, help="手动指定物理卡（仍需空闲）")
    r.add_argument("--prefer-block", type=int, default=0, choices=[0, 1], help="优先 0-3 或 4-7 卡块")
    r.add_argument("--poll", type=float, default=30.0, help="等待空闲卡的轮询间隔（秒）")
    r.add_argument("--wait-timeout", type=float, default=0, help="等待超时（秒），0 表示一直等")
    r.add_argument("--monitor-interval", type=float, default=10.0)
    r.add_argument("--retries", type=int, default=0, help="被打断后的重试次数，0 表示一直重试")
    r.add_argument("--top-n", type=int, default=20)
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_run)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
