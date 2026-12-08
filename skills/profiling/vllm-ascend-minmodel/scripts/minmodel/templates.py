#!/usr/bin/env python3
"""内置最小 config 模板与按需减层。

模板只包含 config.json，不含任何权重；运行时写入临时目录交给 vLLM。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 仓库内运行/editable 安装走前者；wheel 安装时模板随 data-files 落到 share 目录。
_TEMPLATE_DIRS = (
    Path(__file__).resolve().parent.parent / "templates",
    Path(sys.prefix) / "share" / "vllm-ascend-minmodel" / "templates",
)
TEMPLATES_DIR = next((p for p in _TEMPLATE_DIRS if p.is_dir()), _TEMPLATE_DIRS[0])

# 需要从模板中剔除的字段：量化配置会让 dummy 权重走量化 kernel，bf16 画像更稳定。
_DROP_KEYS = {"quantization_config"}
_LAYER_LIST_KEYS = ("layer_types", "mlp_layer_types", "indexer_types", "moe_layer_freq")
_MTP_KEYS = ("num_nextn_predict_layers", "mtp_num_hidden_layers")


def list_templates() -> List[Dict[str, Any]]:
    items = []
    for path in sorted(TEMPLATES_DIR.glob("*.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        items.append(
            {
                "name": path.stem,
                "model_type": cfg.get("model_type") or text.get("model_type"),
                "architectures": cfg.get("architectures"),
                "num_hidden_layers": text.get("num_hidden_layers"),
                "hidden_size": text.get("hidden_size"),
                "num_experts": (
                    text.get("n_routed_experts")
                    or text.get("num_experts")
                    or text.get("num_local_experts")
                    or text.get("moe_num_experts")
                ),
                "path": str(path),
            }
        )
    return items


def model_type(source: str) -> str:
    _, cfg = resolve_config(source)
    text = _text_cfg(cfg)
    return str(cfg.get("model_type") or text.get("model_type") or "")


def resolve_config(source: str) -> Tuple[Path, dict]:
    """source 可以是内置模板名、config.json 路径或模型目录。"""
    p = Path(source)
    if p.is_dir() and (p / "config.json").is_file():
        return p / "config.json", json.loads((p / "config.json").read_text(encoding="utf-8"))
    if p.is_file() and p.name.endswith(".json"):
        return p, json.loads(p.read_text(encoding="utf-8"))
    tpl = TEMPLATES_DIR / f"{source}.json"
    if tpl.is_file():
        return tpl, json.loads(tpl.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"找不到内置模板或 config：{source}")


def _strip(cfg: dict) -> dict:
    if isinstance(cfg, dict):
        return {k: _strip(v) for k, v in cfg.items() if k not in _DROP_KEYS}
    if isinstance(cfg, list):
        return [_strip(v) for v in cfg]
    return cfg


def _text_cfg(cfg: dict) -> dict:
    text = cfg.get("text_config")
    return text if isinstance(text, dict) else cfg


def _truncate_lists(text: dict, n: int) -> None:
    for key in _LAYER_LIST_KEYS:
        value = text.get(key)
        if isinstance(value, list) and len(value) > n:
            text[key] = value[:n]
        elif isinstance(value, list) and len(value) < n:
            # 保持与层数一致，避免自定义 config 校验失败。
            while len(value) < n:
                value.append(value[-1] if value else 0)
    for key in ("moe_layer_list",):
        value = text.get(key)
        if isinstance(value, list):
            text[key] = [i for i in value if i < n]


def _prune_layer_refs(
    text: dict,
    original_n: Optional[int],
    n: int,
    selected: Optional[int],
    offset: int = 0,
) -> None:
    """裁剪层后，把 engram/kv/index 等层引用限制在 [0, n-1]。"""
    for key in list(text.keys()):
        value = text[key]
        lower = key.lower()
        if isinstance(value, list) and "layer_ids" in lower and all(isinstance(x, int) for x in value):
            if key == "engram_layer_ids":
                # Engram 需要额外 tokenizer；最小模型画像时关闭，避免强依赖权重目录。
                text[key] = []
            elif key == "ple_layer_ids":
                # PLE 层索引是 1-based，且至少有一个元素。
                text[key] = [1] if value else []
            else:
                kept = [x - offset for x in value if offset <= x < offset + n]
                # kv_source/index_source 等字段不能为空，模型会对它取 max()。
                text[key] = kept or ([0] if value else [])
        elif isinstance(value, int) and lower.endswith("_layer_id"):
            text[key] = value - offset if offset <= value < offset + n else max(0, n - 1)
        elif (
            original_n
            and isinstance(value, list)
            and len(value) == original_n
            and key not in _LAYER_LIST_KEYS
            and key != "compress_ratios"
        ):
            text[key] = value[offset : offset + n]

    # linear_attn_config 里还嵌套了 full_attn_layers / kda_layers 等层索引。
    lac = text.get("linear_attn_config")
    if isinstance(lac, dict):
        for key, value in list(lac.items()):
            if isinstance(value, list) and all(isinstance(x, int) for x in value):
                lac[key] = [x - offset for x in value if offset <= x < offset + n]
        kda = lac.get("kda_layers")
        full = lac.get("full_attn_layers")
        if isinstance(kda, list) and isinstance(full, list) and (kda or full):
            if not kda and full:
                text["layer_types"] = ["full_attention"] * n
            elif kda and not full:
                text["layer_types"] = ["linear_attention"] * n

    # engram 的 layer_ids 与 num_embeddings 必须等长。
    if isinstance(text.get("engram_layer_ids"), list):
        eng_n = len(text["engram_layer_ids"])
        for key in ("engram_num_embeddings", "engram_compressed_vocab_size"):
            pair = text.get(key)
            if isinstance(pair, list) and len(pair) != eng_n:
                text[key] = pair[:eng_n]


def _select_layer(text: dict, layer_index: int) -> None:
    """只保留指定层的层型，用于“指定层”穿刺。"""
    for key in _LAYER_LIST_KEYS:
        value = text.get(key)
        if isinstance(value, list) and len(value) > layer_index:
            text[key] = [value[layer_index]]
    cr = text.get("compress_ratios")
    if isinstance(cr, list) and len(cr) > layer_index:
        text["compress_ratios"] = [cr[layer_index]]
    k = text.get("first_k_dense_replace")
    if isinstance(k, int):
        # 让唯一保留的 layer 0 呈现目标层的 dense/MoE 属性。
        text["first_k_dense_replace"] = 0 if layer_index >= k else 1
    moe_list = text.get("moe_layer_list")
    if isinstance(moe_list, list):
        text["moe_layer_list"] = [0] if layer_index in moe_list else []


def materialize(
    source: str,
    out_dir: str,
    num_layers: int = 1,
    layer_index: Optional[int] = None,
    layer_start: Optional[int] = None,
    dtype: Optional[str] = None,
    hf_overrides: Optional[Dict[str, Any]] = None,
) -> Path:
    """生成只含 config.json 的临时模型目录。"""
    _, cfg = resolve_config(source)
    cfg = _strip(cfg)
    text = _text_cfg(cfg)
    original = text.get("num_hidden_layers")

    if layer_start is not None:
        text["num_hidden_layers"] = int(num_layers)
        for key in (*_LAYER_LIST_KEYS, "compress_ratios"):
            value = text.get(key)
            if isinstance(value, list):
                text[key] = value[int(layer_start) : int(layer_start) + int(num_layers)]
    elif layer_index is not None:
        _select_layer(text, int(layer_index))
        text["num_hidden_layers"] = 1
    elif num_layers and num_layers > 0:
        text["num_hidden_layers"] = int(num_layers)
        _truncate_lists(text, int(num_layers))

    final_n = text.get("num_hidden_layers")
    if isinstance(original, int) and isinstance(final_n, int) and final_n < original:
        offset = int(layer_start) if layer_start is not None else int(layer_index or 0)
        _prune_layer_refs(text, original, final_n, layer_index, offset)

    for key in _MTP_KEYS:
        if key in text:
            text[key] = 0
        if key in cfg:
            cfg[key] = 0

    # 多模态 config 的 layer_types 在 text_config 内，但 vLLM 的 is_hybrid 读顶层；
    # 必须同步，否则裁剪掉 Mamba 层后 runner 仍会去找 Mamba buffer。
    if cfg is not text:
        cfg["num_hidden_layers"] = text.get("num_hidden_layers")
        if isinstance(text.get("layer_types"), list):
            cfg["layer_types"] = list(text["layer_types"])
            if "full_attention_interval" in text:
                cfg["full_attention_interval"] = text["full_attention_interval"]

    if dtype:
        text["dtype"] = dtype
    for key, value in (hf_overrides or {}).items():
        text[key] = value
        if cfg is not text:
            cfg[key] = value
    # Step-5 的官方 config 使用 step5_vl，vLLM 侧注册名是 step3p5 家族。
    if cfg.get("model_type") in ("step5_vl", "step3p5"):
        cfg["model_type"] = "step3p5"
        text["model_type"] = "step3p5"
    cfg.setdefault("model_type", text.get("model_type"))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "config.json"
    target.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {
        "source": source,
        "original_num_layers": original,
        "num_layers": text.get("num_hidden_layers"),
        "layer_index": layer_index,
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
    }
    (out / "minmodel_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def copy_config_dir(source: str, out_dir: str) -> Path:
    """用户自带 config 目录时，复制一份避免污染原目录。"""
    src = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json"):
        f = src / name
        if f.is_file():
            shutil.copy2(f, out / name)
    return out
