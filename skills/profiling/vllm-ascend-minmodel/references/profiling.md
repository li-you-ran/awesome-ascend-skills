# Profiling 采集与 top 算子分析

## 1. 采集

```bash
# 最小采集：1 层，tp=1
python -m minmodel run -m qwen36_27b --num-layers 1 --profile

# 单卡逻辑 TP/EP 分片
python -m minmodel run -m deepseek_v4_flash --num-layers 1 --tp 8 --ep --profile

# 指定层型
python -m minmodel run -m qwen36_27b --layer-index 4 --profile
```

一次运行包含：

1. 构建模型（dummy 权重，计时写入 `build_s`）；
2. 预热一次生成（`warmup_s`）；
3. profiler 包住第二次生成（`profile_s`）。

结果目录：

```text
minmodel_runs/<model>_<timestamp>/
├── config/config.json        # 实际使用的裁剪后 config
├── profiler/                 # torch_npu profiler 原始输出
│   ├── op_statistic.csv      # 算子聚合（优先解析）
│   ├── kernel_details.csv    # kernel 明细（回退）
│   ├── top_ops.json
│   └── top_ops.md
├── spec.json
├── worker_result.json
└── summary.json
```

## 2. 解析已有结果

```bash
python -m minmodel analyze minmodel_runs/qwen36_27b_xxx/profiler --top-n 30
```

输出示例：

```text
总耗时 12345.6 us，算子种类 42
  # 算子                                                 次数     总耗时(us)   占比%
  1 MatMulV3                                              120       6200.0   50.2
  2 SwiGlu                                                 40       1800.0   14.6
  3 RmsNorm                                                 64        900.0    7.3
```

## 3. 指标解读

| 指标 | 含义 | 用途 |
|------|------|------|
| `total_us` | 本次采集区间内所有算子耗时之和 | 同一模型不同层的相对比较 |
| `pct` | 单算子占总耗时比例 | 找 top 算子 |
| `calls` | 调用次数 | 判断是否层数放大或重复调用 |
| `avg_us` | 单次平均耗时 | 判断是算子本身慢还是调用次数多 |
| `build_s` | 模型构建耗时 | 排除构建/加载对采集的干扰 |
| `peak_mem_mb` | NPU 峰值显存 | 判断分片后的显存是否符合预期 |

建议对比方式：

- 同一模型、同一 `--num-layers`，只改 `--tp`，观察单卡算子耗时是否按分片下降。
- 同一模型、不同 `--layer-index`，对比 dense / MoE / linear attention 层的算子构成。
- 与真实多卡 profiling 对比时，只比较计算类算子；HCCL 通信算子在单卡模拟中不会出现。

## 4. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| 一直等待空闲卡 | 两个 4 卡块都有他人进程 | 正常行为；用 `--poll` 调整轮询间隔，或等他人任务结束 |
| 运行中被终止并重排 | 他人进程进入当前卡块 | 工具主动让出，不打断他人；会无限重试 |
| `Model architectures [...] failed to be inspected` | 模型类导入依赖设备/triton 初始化 | 确认 `ASCEND_RT_VISIBLE_DEVICES` 指向空闲卡，且卡未被占满 |
| OOM | `--num-layers` 太大或 tp=1 建了完整大模型 | 减小 `--num-layers`，或提高 `--tp` 做逻辑分片 |
| MoE 耗时偏高 | EP all-to-all 未执行，本 rank 处理全部 token | 预期内；用趋势对比，不要当作真实专家负载 |
| profiler 没有 csv | torch_npu profiler 版本差异 | `python -m minmodel analyze <dir>` 会列出候选文件；确认采集目录完整 |

## 5. 与真实多卡的分工

- 单卡模拟：算子画像、层型对比、分片后单卡计算量评估。
- 真实多卡：端到端吞吐、通信占比、通信计算 overlap、PD 分离性能。

两者结论不要混用。
