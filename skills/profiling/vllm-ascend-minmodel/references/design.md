# 逻辑分片设计与保真度

## 1. 要还原什么

单卡模拟的目标不是复刻多卡通信，而是让**单卡上的算子 shape、显存占用和调用序列**与真实 TP/EP 环境中的本 rank 一致：

| 维度 | 真实多卡 | 本工具单卡模拟 |
|------|----------|----------------|
| 权重/GEMM shape | 按 TP rank 切分 | 一致（伪造 TP 域大小后由模型代码自行切分） |
| MoE 专家集合 | 按 EP rank 分专家 | 一致（伪造 EP 域大小） |
| 层集合 | PP stage 内 | 用 `--num-layers` / `--layer-index` 选取 |
| 集合通信 | HCCL all-reduce/all-gather/all-to-all | 不执行；按 shape 语义补齐 |
| 融合通算 kernel | MC2 / FlashComm | 显式关闭，走非融合分支 |

## 2. 为什么不能只用 `--tensor-parallel-size`

vLLM 在 `tensor_parallel_size>1` 时会启动多个 worker。单卡环境下无法提供 N 个独立 device，直接设置会失败或让多个进程抢同一张卡，性能不可信。

本工具的做法是**一个物理 worker + 伪造并行域**：

1. `EngineArgs.create_engine_config()` 生成配置后，把 `parallel_config.world_size` 改为 `1`，但保留 `tensor_parallel_size=N`。
2. 执行器因此选择 `UniProcExecutor`，只启动一个 worker、只占一张卡。
3. worker 内 `initialize_model_parallel()` 被替换：不建真实 HCCL 组，而是把 `_TP/_EP/_PP` 等全局 group 换成“伪造 group”。
4. 模型代码通过 `get_tensor_model_parallel_world_size()` / `get_ep_group()` 读到的仍是 N，于是：
   - `Qwen3Attention` 按 `num_heads // N` 建本 rank 的头数；
   - `ColumnParallelLinear` / `RowParallelLinear` / `QKVParallelLinear` 按 N 切权重；
   - `FusedMoE` 按 EP=N 只建本 rank 的专家。

### 关键代码位置

- 模型侧读取并行度：`vllm/model_executor/models/*.py` 中的 `get_tensor_model_parallel_world_size()`。
- 层切分：`vllm/model_executor/layers/linear.py`（0.32 起也支持 `tp_size` / `tp_rank` 参数覆盖）。
- 并行初始化：`vllm/distributed/parallel_state.py` 的 `initialize_model_parallel()`。
- 引擎配置：`vllm/engine/arg_utils.py` 的 `EngineArgs.create_engine_config()`。

## 3. 伪造 group 的语义

`fake_parallel.py` 复用真实 world group（world_size=1）的进程组句柄，再复制一份修改 `world_size` / `rank_in_group`：

| 方法 | 模拟实现 | 说明 |
|------|----------|------|
| `all_reduce` | 原样返回 | 单 rank 无通信 |
| `all_gather(dim)` | `cat([x]*N, dim)` | 补齐拼接后的 shape |
| `reduce_scatter(dim)` | 取本 rank 对应 chunk | 补齐切分后的 shape |
| `all_gatherv/reduce_scatterv` | 同上 | 忽略 split sizes |
| `broadcast / send / recv / barrier` | no-op | 不产生流量 |
| `device_communicator` | `None` | 强制走非融合通信分支 |

同时关闭 `use_custom_op_call` 和 `use_custom_send_recv`，避免自定义通信算子绕过伪造 group。

## 4. vLLM-Ascend 特有适配

A5 版本（vllm-ascend v0.32 / vLLM 0.32）在通用并行初始化之外还有几处必须处理：

1. **独立并行入口**：`vllm_ascend.distributed.parallel_state.init_ascend_model_parallel()` 会额外创建 MC2、MLP-TP、OTP、LMTP、EMBED-TP、P-TP、KVPP 等 group。工具把它替换为只安装伪造 group 的版本，并同时替换 `worker.py` 里 from-import 的绑定。
2. **自定义算子按名字查 group**：`torch.ops.vllm.all_reduce(tensor, group_name)` 会在 `vllm.distributed.parallel_state._groups` 中查找 group，并调用 `_all_reduce_out_place()`。伪造 group 必须注册进 `_groups`，并覆盖 `_all_reduce_out_place` / `_all_gather_out_place` / `_reduce_scatter_out_place`。
3. **单进程 EngineCore**：设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，否则 EngineCore 会在 fork 出的子进程里初始化 NPU，导致 `Cannot re-initialize NPU in forked subprocess`；同时伪造 group 也无法跨进程生效。
4. **Model Runner 版本**：默认使用 V1 runner（`VLLM_USE_V2_MODEL_RUNNER=0`）。裁剪后的 hybrid 模型可能没有 Mamba 层，V2 runner 会断言 `no mamba layers in the model`。
5. **多模态只跑文本**：把 `ModelConfig.supports_multimodal_inputs` 置为 False，跳过前端 mm processor（它要求 tokenizer）；但保留 `multimodal_config`，因为模型 `__init__` 仍会读取它。
6. **layer_types 同步**：多模态 config 的 `layer_types` 在 `text_config` 内，而 `ModelConfig.is_hybrid` 读顶层。裁剪后必须把 `text_config.layer_types` 同步到顶层，否则会把纯 full-attention 层误判为 hybrid。

## 5. 插件激活时序

插件分“加载”和“激活”两步，环境变量只负责加载，参数才决定是否生效：

1. **加载**：`pyproject.toml` 注册 `vllm.general_plugins` 入口。vLLM 在 `EngineArgs.__post_init__`、`AsyncEngineArgs.add_cli_args`、worker 初始化等位置调用 `load_general_plugins()`，因此主进程和 worker 进程都会执行 `plugin:register()`；`VLLM_PLUGINS=minmodel` 可做入口白名单。
2. **激活**：`register()` 只把 `EngineArgs.create_engine_config` 包一层，不读业务参数；只有拉起命令带 `--additional-config '{"minmodel": {...}}'` 时，包装函数才在配置生成前改写 EngineArgs（dummy 权重、按层裁剪、TP/EP、KV 预算），并在配置生成后把 `parallel_config.world_size` 压到 1、关闭多模态前端。

时序要点：

- `additional_config` 是 vLLM 自带的 `VllmConfig.additional_config`；`minmodel` 段会原样跟随配置传到 worker。vllm-ascend 的 `init_ascend_config()` 用 `extra="forbid"` 校验该字典，插件把它包一层：调用期间临时摘掉 `minmodel`，返回前再放回，既不触发未知键报错，又保证 worker 还能读到。
- 并行初始化发生在 engine 创建阶段（`create_engine_config` 之后），因此在这一步安装伪造 group 一定早于 `initialize_model_parallel()` / `init_ascend_model_parallel()`。
- worker 进程不构造 EngineArgs：插件把 `NPUWorker._init_worker_distributed_environment()`（以及上游的 `init_worker_distributed_environment()`）包一层，在真正的分布式初始化前从 `self.vllm_config.additional_config` 取出 `minmodel` 段，安装伪造 group。
- 不带参数时只多几层无副作用的函数包装，对正常业务零影响。

## 6. 版本适配

vLLM / vLLM-Ascend 迭代很快，工具只依赖稳定接口，并对变化做降级：

- **层切分**：优先依赖模型代码读取全局 group；若未来版本改为显式 `tp_size` 参数，伪造 group 仍然生效。
- **整型开关**：`additional_config` 中关闭 `enable_fused_mc2` / `enable_prefill_mc2` / `enable_mc2_hierarchy_comm` / `multistream_overlap_shared_expert`；旧版本不认识这些键时会被忽略。
- **profiler**：优先 `torch_npu.profiler.profile`，失败时回退 `torch.npu.profile`；分析器同时支持 `op_statistic.csv` 与 `kernel_details.csv`。
- **跑不起来时**：用 `--num-layers 1 --tp 1` 先验证最小链路，再逐步加 `--tp/--ep`，参考 [profiling.md](profiling.md) 的排障表。

## 7. 保真度边界

可以相信：

- 单卡算子 shape、算子种类、调用次数、单算子耗时、单卡权重显存。
- 同一模型不同层型（dense / MoE / linear attention / full attention）的相对开销。
- TP/EP 增大后单卡计算量下降的趋势。

不能直接相信：

- 端到端 token/s、TPOT、吞吐：通信被完全省略。
- MoE 的专家负载分布：all-to-all 不执行，本 rank 会处理全部 token。
- 依赖真实通信域的融合算子性能。

需要通信数据时，用真实多卡跑对照，或单独用 hccl-test / 集合通信 benchmark。
