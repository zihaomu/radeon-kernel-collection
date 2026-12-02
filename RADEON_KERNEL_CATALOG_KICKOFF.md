# Radeon 开源算子收集与实测启动文档

2026-12-02 · 首轮范围与执行清单

## 目标

把散落在开源项目里的 GPU 算子整理成一份可查、可复现、可接入的 Radeon 实测目录。开发者给出自己的 GPU、算子、shape、精度和布局，就能查到哪些实现适用、各自的性能和误差、实际跑到哪个内核，以及如何在自己的代码里调用。

项目维护者负责找上游实现、核对语义和依赖、写最小调用适配、在真卡上测试、归档结果，并把可复现的缺口反馈给上游。长期持续扩充来源，优先覆盖社区真实使用的推理场景。

沿用 AMDKernelBench 的算子定义、provider 适配、suite、结果校验和报告生成。现有 `p0_smoke` 标记的是 MI300X 测试场景，可借来检查运行链路。首轮正式 Radeon 数据使用独立的 Radeon suite，并记录完整的卡型和软件环境。 [AMDKernelBench 起点](https://github.com/zihaomu/AMDKernelBench/tree/c4de1e13c5292670876a88fcf54bb1728ae2a4ee) · [测试协议](https://github.com/zihaomu/AMDKernelBench/blob/main/docs/benchmark_protocol.md)

## 首轮交付

- 一张按 GPU、算子、shape、dtype 或量化格式可筛查的 Markdown 表，以及对应的机器可读原始结果。
- 每个可推荐的实现都有固定 commit 的源码链接、依赖版本、最小调用示例和复现命令。示例调用公开入口，源码片段按上游许可证与署名要求分发。
- 汇总已验证、暂不支持和实测失败的用例。失败记录包含具体原因，方便开发者判断是否适用或向上游复现。

## 首轮范围

先选一张能长期复测的卡。优先选择代表低带宽端侧场景的 Radeon 8060S（`gfx1151`）。如果当前首先能使用的是 Radeon AI PRO R9700（`gfx1201`），就先在 R9700 完成首轮，并按卡型发布结果。后续增加第二张卡检查性能排序能否迁移。 [AMD GPU 规格](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)

| 优先级 | 算子 | 起始用例 | 比较范围 |
| --- | --- | --- | --- |
| P0 | RMSNorm | BF16，`tokens = 1, 32, 512`，`hidden = 4096`；另测 `127 × 4097` 的尾块 | 固定 epsilon、FP32 累积和输出 dtype。比较 PyTorch 参考路径、AMDKernelBench 的 Triton 路径及通过支持检查的 AITER 实现 |
| P0 | Dense GEMM | BF16，`M = 1, 8, 128`，`N = K = 4096` | 固定 `C = A @ W.T`，记录 `A` 和 `W` 的物理布局、stride、累积精度及输出。比较框架默认路径、hipBLASLt 和可用的 Triton 路径 |
| P0 | 量化线性层 | GGML `Q4_K` 权重，`M = 1, 8`，`N = K = 4096` | 使用相同 packed 权重和输入。用解包后 FP32 矩阵乘作为正确性参考，记录 llama.cpp 在 HIP 下实际选择的路径。有第二条语义相同的可用路径时进行横测 |
| P1 | Paged Attention、KV cache、MoE 和专用低比特算子 | 从真实模型的 decode、prefill 或连续批处理获取 shape、布局和量化格式 | 按 workload 热点和社区需求排序。包括 vLLM 的量化 KV 路径、MoE 专家 FFN 和 Radiance IQR v4 的定制路径 |

`Q4_K` 用例记录具体权重张量的编码及 block 布局。模型包的整体标签如 `Q4_K_M` 可用于追溯来源，比较仍以实际张量格式为准。不同量化格式的对比记录模型级的体积、任务质量与推理延迟，并保留各自的算子结果。

## 首批上游候选

下表已核对源码入口。各候选的 Radeon 性能和正确性状态均为**待实测**。

| 来源 | 优先检查的入口 | 要确认的事项 |
| --- | --- | --- |
| PyTorch | RMSNorm、矩阵乘默认调用 | 记录 PyTorch 版本和实际后端，作为参考及框架基线。 [PyTorch 源码](https://github.com/pytorch/pytorch/tree/a520f39b250c836ba413fbb1db56e17210b534db) |
| ROCm AITER | RMSNorm | 在目标卡上核对版本、输入限制及实际调度。 [AITER RMSNorm 源码](https://github.com/ROCm/aiter/blob/a8fbe439ed15801358190a423e829873af32b0e3/aiter/ops/rmsnorm.py) |
| ROCm hipBLASLt | BF16 GEMM | 记录已安装库版本、支持的布局与算法。 [hipBLASLt 源码](https://github.com/ROCm/rocm-libraries/tree/3955dff320f8ddba47aa1cde2af16445d7ddc34a/projects/hipblaslt) |
| llama.cpp | 量化矩阵向量乘和矩阵乘 | 确认 HIP 构建下的 dispatch、权重编码和必要预处理。 [MMVQ 源码](https://github.com/ggml-org/llama.cpp/blob/51b2562cd0db941d14dd58b39ccdd84c3ecd1086/ggml/src/ggml-cuda/mmvq.cu) · [MMQ 源码](https://github.com/ggml-org/llama.cpp/blob/51b2562cd0db941d14dd58b39ccdd84c3ecd1086/ggml/src/ggml-cuda/mmq.cu) |
| vLLM | Radeon attention、低比特 KV cache | 确认 head dim、GQA 比例、分页布局和 KV 格式。 [RDNA attention](https://github.com/vllm-project/vllm/blob/8752b2891163c8ff5cb369c14f66ecc2b0835f38/vllm/v1/attention/backends/rocm_rdna_attn.py) · [Octave KV](https://docs.vllm.ai/en/latest/design/rocm_octave/) |
| Radiance | IQR v4 量化线性层及模型配方 | 核对 packed 权重、解码路径、模型适配范围，记录 decode 和 prefill 的成本。 [Inkling 2 Mini 配方](https://codeberg.org/StillDeadcode/radiance/src/commit/fe12b49a610b6b7f57f747a84369441a258fabe3/data/recipes/inkling2-mini-iq4r-v4.recipe) · [IQR v4 白皮书](https://radiance.stilldeadco.de/whitepapers/iqr-v4.pdf) |

AMDKernelBench 已有 Triton、TileLang、AITER、vLLM 和 SGLang 的 provider。接入时优先复用可用的适配，并记录最终执行的上游版本、源码符号与内核。多个框架入口落到同一内核时，目录保留调用入口，结果注明共享实现。 [现有 provider 目录](https://github.com/zihaomu/AMDKernelBench/tree/c4de1e13c5292670876a88fcf54bb1728ae2a4ee/kernel_bench/providers)

## 收录与验证流程

1. **定位源码。** 记下仓库、commit、文件和符号、许可证、依赖与构建方式，注明来源是独立实现、框架封装还是调度入口。
2. **核对语义。** 固定 shape、stride、精度、累积类型、输出、融合范围和种子。低比特算子补充格式、group size、scale、输入量化方式及是否需要预打包。
3. **验证正确性。** 先跑参考与误差检查，覆盖常规输入和一个有意义的边界。记录绝对误差、阈值和非有限值检查。有预期不支持的配置时保留原因。
4. **上卡实测。** 先预热并完成编译。记录 GPU 计时、样本数和中位数，保留尾延迟或离散程度。在同一套条件下复测接近或抖动明显的结果。kernel-only 和包含预处理的调用延迟各自标明计时范围，原始数据注明缓存、Graph、功耗与软件配置。
5. **生成查表与示例。** 汇总 GPU、用例、实现、正确性、延迟、加速比、利用率口径、源码和复现命令。从 AMDKernelBench 的结果 schema v2 生成报告，并保留各类覆盖状态。只有通过正确性验证且含有效计时样本的行参与性能排序。 [结果 schema](https://github.com/zihaomu/AMDKernelBench/blob/main/docs/result_schema.md)

### 带宽、算力与量化口径

| 指标 | 记录方式 |
| --- | --- |
| 有效带宽 | 逻辑读写字节 ÷ kernel 耗时，注明计入哪些输入、权重、scale 和输出。量化算子记录 packed 字节数和必要的转换开销 |
| 外部内存带宽与利用率 | 在计数器可用时记录实际外部内存读写字节及耗时。利用率注明分母，例如同机实测 streaming 基准，并记录冷热缓存条件。计数器缺失时标记未测 |
| GEMM 算力利用率 | 报告 `2MNK ÷ 时间` 的有效吞吐。引用同卡、同计算精度和同类执行单元的峰值作为分母，记录峰值来源。融合或低比特算子标明用的是有效算子吞吐还是硬件活动计数 |

实际内存流量、逻辑字节数和模型文件大小分别记录。端到端场景可补充每个生成 token 的实测内存字节数和延迟。 [AMD ROCprofiler 计数器文档](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3-avail.html)

## 与 Radeon 算子库协作

AMDKernelBench 维护各来源的对比数据和复现入口。`radeon_ops` 可以作为候选 provider 参加内部对比，已可调用的实现经过精度、稳定性和适用的 HIP Graph 验证后，实测结果可反馈给它的调度配置。公开目录以可公开复现的上游为基础，扩展到私有来源时按其发布权限处理。

## 第一轮开工顺序与验收

- [ ] 确认首张 Radeon 和 ROCm 环境，运行现有 smoke suite 检查链路，并保存环境快照。
- [ ] 建立 Radeon 专用 suite，从 BF16 RMSNorm 开始，实现一条从上游源码到调用示例、正确性和原始计时的完整记录。
- [ ] 补齐 BF16 GEMM 和 `Q4_K` 两组，验证源码链接、错误状态、输入契约和度量公式。
- [ ] 发布或交付一版可复现的 Markdown 表与机器可读结果。每组至少有一条通过正确性验证的 Radeon 路径，至少一组有两个可比实现。任选一条记录，由另一位开发者或使用新环境按命令复跑，核对正确性和延迟范围。

首轮完成后，按社区需求和真实 workload 的剩余热点扩充来源，持续记录版本变化和性能回退。
