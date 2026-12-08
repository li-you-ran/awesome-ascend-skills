# A5 支持模型与内置模板

内置模板来自官方 `config.json`（仅几 KB，不含权重），已剔除 `quantization_config`，默认按 BF16 建随机权重。模型支持矩阵以 vLLM-Ascend `docs/source/user_guide/support_matrix/supported_models.md` 中 950PR/950DT 列为准。

## 1. 模板矩阵

| 模板 | 模型 | `model_type` | 层数 | hidden | 专家 | A5 支持 |
|------|------|--------------|-----:|-------:|-----:|:--------:|
| `deepseek_v4_flash` | DeepSeek V4-Flash | `deepseek_v4` | 43 | 4096 | 256 | ✅ |
| `deepseek_v4_pro` | DeepSeek V4-Pro | `deepseek_v4` | 61 | 7168 | 384 | ✅ |
| `deepseek_v41_flash` | DeepSeek V4.1-Flash | `deepseek_v41` | 40 | 5120 | 384 | ✅ |
| `glm5_1` | GLM-5.1 | `glm_moe_dsa` | 78 | 6144 | 256 | ✅ |
| `glm5_2` | GLM-5.2 | `glm_moe_dsa` | 78 | 6144 | 256 | ✅ |
| `glm5_3` | GLM-5.3 | `glm_moe_dsa` | 78 | 6144 | 256 | ✅ |
| `glm53_flash` | GLM-5.3-Flash | `glm5_next` | 45 | 4096 | 288 | ✅ |
| `qwen35_397b` | Qwen3.5-397B-A17B | `qwen3_5_moe` | 60 | 4096 | 512 | ✅ |
| `qwen36_27b` | Qwen3.6-27B | `qwen3_5` | 64 | 5120 | - | ✅ |
| `qwen36_35b_a3b` | Qwen3.6-35B-A3B | `qwen3_5_moe` | 40 | 2048 | 256 | ✅ |
| `qwen38_flash_next` | Qwen3.8-Flash-Next | `qwen4_exp` | 48 | 2560 | 512 | ✅ |
| `kimi_k3` | Kimi-K3 | `kimi_k3` | 93 | 7168 | 896 | ✅ |
| `minimax_m3` | MiniMax-M3 | `minimax_m3_vl` | 60 | 6144 | 256 | ✅ |
| `minimax_m31_flash` | MiniMax-M3.1-Flash | `minimax_m3_vl` | 60 | 6144 | 256 | 🔵 |
| `step5_preview` | Step-5-Preview | `step5_vl` | 92 | 4096 | 256 | 🔵 |

说明：

- ✅ 为支持矩阵中标记“支持”的模型；🔵 为实验性支持。
- 多模态模型的模板保留 `text_config` 与 `vision_config`；本工具的 profiling 默认只跑语言主干，视觉塔构建但不喂图。
- 层数、hidden、专家数来自官方 config，实际运行时会被 `--num-layers` / `--layer-index` 覆盖。

## 2. 按层裁剪规则

不同模型族的层型表达方式不同，工具统一处理：

| 字段 | 含义 | 裁剪方式 |
|------|------|----------|
| `num_hidden_layers` | 总层数 | `--num-layers N` 直接改写 |
| `layer_types` | 每层是 linear/full attention | `--layer-index i` 时只保留 `layer_types[i]` |
| `mlp_layer_types` | 每层 dense/MoE | 同上 |
| `indexer_types` | sparse attention 层型 | 同上 |
| `first_k_dense_replace` | 前 k 层 dense | `--layer-index i` 时改写为 0 或 1，保持目标层属性 |
| `moe_layer_list` / `moe_layer_freq` | MoE 层位置 | 只保留目标层对应项 |
| `num_nextn_predict_layers` / `mtp_num_hidden_layers` | MTP 草稿层 | 统一置 0，避免额外层干扰画像 |

## 3. 新增模型

1. 从模型仓库只下载 `config.json`（不要下载权重）。
2. 删除 `quantization_config`（否则 dummy 权重会走量化 kernel）。
3. 放到 `scripts/templates/<模型名>.json`。
4. 运行：

```bash
python -m minmodel list
python -m minmodel run -m <模型名> --num-layers 1 --tp 1
```

5. 若模型需要额外的 config 字段，从官方 `config.json` 原样保留；工具只改写层数/层型相关字段。

也可以不放进模板目录，直接传本地 config 目录：

```bash
python -m minmodel run -m /path/to/model_dir --num-layers 1 --profile
```

## 4. 配置来源

模板基线来自 ModelScope 官方模型仓库的 `config.json`（仅配置文件）：

- `deepseek-ai/DeepSeek-V4-Flash-0731`、`DeepSeek-V4-Pro-0813`、`DeepSeek-V4.1-Flash-1017`
- `ZhipuAI/GLM-5.1`、`GLM-5.2`、`GLM-5.3`、`GLM-5.3-Flash`
- `Qwen/Qwen3.5-397B-A17B`、`Qwen/Qwen3.6-27B`、`Qwen/Qwen3.6-35B-A3B`、`Qwen/Qwen3.8-Flash-Next`
- `moonshotai/Kimi-K3`
- `MiniMax/MiniMax-M3`、`MiniMax/MiniMax-M3.1-Flash`
- `stepfun-ai/Step-5-Preview`

## 5. A5 单卡验证结果

环境：1 × Ascend 950DT（96GB）、CANN 9.2.1、vLLM 0.32.0、vllm-ascend v0.32.0rc1；只建 1 层（Kimi 与 V4.1 见备注），dummy 随机权重。

| 模型 | TP=1 峰值显存 | TP=8 + EP 峰值显存 | 结果 |
|------|-------------:|------------------:|------|
| DeepSeek V4-Flash | 15135.7 MB | 2406.2 MB | ✅ 通过 |
| GLM-5.1 | 22591.1 MB | 2975.4 MB | ✅ 通过 |
| GLM-5.2 | 22900.9 MB | 3285.1 MB | ✅ 通过 |
| GLM-5.3 | 22900.9 MB | 3285.1 MB | ✅ 通过 |
| Qwen3.5-397B-A17B | 17452.7 MB | 2269.5 MB | ✅ 通过 |
| Qwen3.6-27B | 6607.9 MB | 912.1 MB | ✅ 通过 |
| Qwen3.6-35B-A3B | 4538.4 MB | 650.8 MB | ✅ 通过 |
| MiniMax-M3 | 7403.0 MB | 1285.1 MB | ✅ 通过 |
| MiniMax-M3.1-Flash | 7410.5 MB | 1288.1 MB | ✅ 通过 |

TP=8 + EP 的显存约为 TP=1 的 1/7～1/8，与逻辑分片预期一致。

### 受限项

| 模型 | 现象 | 结论 |
|------|------|------|
| DeepSeek V4-Pro | 单层权重 + KV 已超过单卡可用显存（TP=8+EP 仍不足） | 需要更多卡或更大显存；模板保留，单卡最小画像暂不支持 |
| DeepSeek V4.1-Flash | Engram 需要 tokenizer，folded index cache 依赖完整层结构，单层/窗口裁剪触发 shape 断言 | 需要完整层结构或专用裁剪适配 |
| Kimi-K3 | 896 专家在单卡 EP=32 时 `attn_res_fwd` 的 prefix/bank shape 不匹配 | 需要按真实多节点拓扑验证 |

### 修复中（参数已开放，待空闲卡复跑）

`GLM-5.3-Flash`、`Qwen3.8-Flash-Next`、`Step-5-Preview` 已完成配置兼容修复（linear_attn 层映射、PLE 关闭、`step5_vl → step3p5`），复跑命令：

```bash
python3 run_validate.py --out runs/fixed \
  --models glm53_flash,qwen38_flash_next,step5_preview --tp-list 1,8 --profile
```

### 受限模型的拉起参数

这些参数都可以在拉起命令里调整，不需要改代码：

```bash
# DeepSeek V4-Pro：放大 EP 并压缩 KV block
python -m minmodel run -m deepseek_v4_pro --num-layers 1 --tp 32 --ep \
  --max-model-len 32 --block-size 32

# DeepSeek V4.1-Flash：保留 folded index cache 依赖的层窗口
python -m minmodel run -m deepseek_v41_flash --layer-start 2 --num-layers 2 \
  --tp 32 --ep --max-model-len 32 --block-size 32

# Kimi-K3：896 专家，放大 EP 并同步 attn_res_block_size
python -m minmodel run -m kimi_k3 --num-layers 1 --tp 16 --ep \
  --hf-override attn_res_block_size=6
```
