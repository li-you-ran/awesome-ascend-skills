---
name: vllm-ascend-minmodel
description: 在单张空闲昇腾 NPU 上，不下载权重、按模型 config 直接构造最小 vLLM-Ascend 模型，用于最小开销的性能穿刺、torch_npu profiling 采集和 top 算子分析。支持按层裁剪、指定层型、逻辑 TP/EP 分片模拟，以及按 4 卡块自动等待空闲卡、不打断他人任务。适用于 vLLM-Ascend 推理模型（含 MoE/多模态语言主干）的算子画像与性能归因。
keywords:
  - 性能穿刺
  - profiling
  - top算子
  - 最小模型
  - 随机权重
  - 不下载权重
  - vllm-ascend
  - 单卡模拟
  - 张量并行模拟
  - expert parallel
  - torch_npu profiler
  - 算子画像
  - A5
  - 950DT
  - 空闲卡
---

# vLLM-Ascend 最小模型性能穿刺

不下载权重、不占满整机，只用一张空闲卡，按模型 `config.json` 构造可运行的 vLLM-Ascend 模型，采集 profiling 并输出 top 算子。

## 适用场景

- 只想看某个模型在单卡上的算子耗时分布，不想下载几十 GB 权重。
- 需要按层裁剪（1 层 / N 层 / 指定层型）做快速性能穿刺。
- 需要模拟 TP/EP 分片后的单卡 shape，但不启动多卡通信。
- 机器上已有他人任务，需要自动等待整块空闲卡，绝不打断他人。

## 快速开始

命令都在装有 vLLM-Ascend 的容器内执行：

```bash
# 1. 查看内置模板与卡状态
python -m minmodel list
python -m minmodel doctor

# 2. 最小构建：Qwen3.6-27B，只建 1 层，不采集性能
python -m minmodel run -m qwen36_27b --num-layers 1

# 3. 采集 profiling 并输出 top 算子
python -m minmodel run -m qwen36_27b --num-layers 1 --profile

# 4. 单卡逻辑 TP=8 + EP=8 分片模拟（仍只用一张卡）
python -m minmodel run -m deepseek_v4_flash --num-layers 1 --tp 8 --ep --profile

# 5. 指定层型（按 config 的 layer_types / moe 层表选择）
python -m minmodel run -m qwen36_27b --layer-index 4 --profile

# 6. 分析已有 profiling 目录
python -m minmodel analyze minmodel_runs/qwen36_27b_xxx/profiler
```

## 切分策略（全部由拉起命令控制）

不写死模型专属策略，按需组合：

| 参数 | 作用 |
|------|------|
| `--tp N` | 逻辑 TP 大小（单卡模拟） |
| `--ep` / `--ep-size N` | 逻辑 EP 大小；`--ep` 表示 EP=TP，`--ep-size` 可单独指定 |
| `--num-layers N` | 保留前 N 层；0 表示沿用原 config |
| `--layer-index i` | 只保留第 i 层的层型（按 layer_types / dense-MoE 表选择） |
| `--layer-start s` | 保留 `[s, s+num_layers)` 层窗口，适合依赖固定层结构的模型 |
| `--block-size N` | KV cache block size |
| `--max-model-len N` / `--gpu-mem-util F` | KV 长度与显存预算 |
| `--runner v1/v2/auto` | Model Runner 版本 |
| `--hf-override key=value` | 直接覆盖 config 字段，如 `attn_res_block_size=6`、`compress_ratios=2,2` |

示例：

```bash
# Kimi-K3：单卡放下 896 专家，放大 EP
python -m minmodel run -m kimi_k3 --num-layers 1 --tp 32 --ep

# V4.1：保留依赖 folded index cache 的层窗口
python -m minmodel run -m deepseek_v41_flash --layer-start 2 --num-layers 2 --tp 32 --ep

# V4-Pro：KV 预算不足时降低 max-model-len / 放大 EP
python -m minmodel run -m deepseek_v4_pro --num-layers 1 --tp 32 --ep --max-model-len 32 --block-size 32
```

## 工作原理

1. **不下载权重**：vLLM `load_format=dummy` 用随机值初始化全部参数。
2. **按需构造**：读取内置 `config.json` 模板或本地 config 目录，改写 `num_hidden_layers` / `layer_types` / `first_k_dense_replace` 等字段，只建需要的层。
3. **逻辑分片**：单进程 `world_size=1`，注入伪造的 TP/EP 通信域（报告 N 卡大小与 rank），模型按真实单卡 shard shape 建权重；集合通信按 shape 语义补齐但不产生 HCCL 流量。
4. **采集**：`torch_npu.profiler` 包住一次生成，解析 `op_statistic.csv` / `kernel_details.csv` 输出 top 算子。
5. **空闲卡**：按 `[0,1,2,3]` / `[4,5,6,7]` 4 卡块整体分配；任一块全空且稳定空闲一段时间才使用，优先前一块；同时检查 NPU 进程表、`/proc/*/environ` 的设备预留和 HBM 占用，避免在他人任务重启间隙误抢。运行期发现他人进程进入当前块，立即终止本次任务并重新排队。

> 建议容器以 `--pid=host` 启动，这样能读取宿主机其它进程的 `ASCEND_RT_VISIBLE_DEVICES` 预留；否则只能依赖 `npu-smi` 进程表，仍可能遇到重启间隙的竞态。

## 关键限制

- 单卡模拟**不含真实 HCCL 通信**，端到端时间偏乐观；结论用于算子画像和单卡算力/访存归因，不用于对外吞吐 benchmark。
- EP 的 token 分发为近似：权重按 EP 分片，但 all-to-all 分发不执行，MoE 专家计算量会偏高。
- 多模态模型默认只画像语言主干；视觉塔按 config 正常构建，但不会喂真实图片。
- 融合通算算子（MC2 / FlashComm）在模拟模式下被显式关闭，避免伪造通信域。

## 输出

结果目录默认 `minmodel_runs/<model>_<timestamp>/`：

- `config/config.json`：本次实际使用的裁剪后 config
- `profiler/`：torch_npu profiler 原始输出
- `profiler/top_ops.json` / `top_ops.md`：top 算子表
- `summary.json`：构建/预热耗时、峰值显存、逻辑并行度

## 内置模板

覆盖 A5（950DT/950PR）文档中标记支持的模型，完整矩阵与字段说明见 [references/models.md](references/models.md)。用户自有模型可直接传 config 目录：

```bash
python -m minmodel run -m /path/to/model_dir --num-layers 1 --profile
```

## 作为 vLLM 插件使用（不改业务拉起方式）

`pyproject.toml` 提供 `vllm.general_plugins` 入口：安装后 vLLM 启动时自动发现并加载；多个插件共存时可用环境变量 `VLLM_PLUGINS=minmodel` 限定只加载本插件。

```bash
pip install -e .        # 或在 scripts/ 目录下 pip install .
export VLLM_PLUGINS=minmodel   # 可选：只加载本插件
```

插件默认是空操作；只有拉起命令带上 `--additional-config` 的 `minmodel` 段才会生效：

```bash
# 逻辑 TP=8 / EP=8，按内置模板只建 1 层，dummy 随机权重
vllm serve Qwen/Qwen3.6-27B \
  --additional-config '{"minmodel": {"template": "qwen36_27b", "num_layers": 1, "tp": 8, "ep": 8}}'
```

| `minmodel` 字段 | 作用 |
|---|---|
| `tp` / `ep` | 逻辑 TP/EP，`world_size` 自动压到 1 |
| `template` / `model` | 内置模板名或本地 config 目录（缺省用 `--model`） |
| `num_layers` / `layer_index` / `layer_start` | 按层裁剪 |
| `hf_overrides` | 覆盖任意 config 字段 |
| `max_model_len` / `block_size` / `num_gpu_blocks_override` / `gpu_mem_util` / `max_num_seqs` | KV 与显存预算 |

激活后插件会强制 `load_format=dummy`、`enforce_eager`、单进程执行器，并关闭 MC2/FlashComm；不带该参数时对业务零影响。`python -m minmodel run` 走同一套逻辑分片实现，额外提供空闲卡分配、profiling 采集与 top 算子分析。

## 相关文档

- [references/design.md](references/design.md)：逻辑分片实现、版本适配与保真度边界
- [references/models.md](references/models.md)：A5 支持模型矩阵、模板字段与新增模型方法
- [references/profiling.md](references/profiling.md)：profiling 采集、top 算子解读与排障

## 相关 Skill

- [pytorch-profiling-collection](../pytorch-profiling-collection/SKILL.md)：通用 torch_npu profiler 采集
- [profiling-analysis](../profiling-analysis/SKILL.md)：profiling 瓶颈分析
- [../inference/vllm-ascend](../../inference/vllm-ascend/SKILL.md)：vLLM-Ascend 部署与推理
