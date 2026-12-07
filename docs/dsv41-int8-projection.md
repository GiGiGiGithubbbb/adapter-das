# DSV4.1 INT8 投影原生接口

> **本文用途**：说明 `sgl_kernel.dsv41_int8` 的七算子 ABI、构建与预热方式，以及与 plugin 的职责和验证边界。当前为源码迁入和 CPU ABI 检查完成，HIP 编译、数值与模型服务待验。

## 来源与职责

来源为 DAS 已提交的 `ee0cfdbdd553f036c89a3492deddb831493e002e`，
`python/sglang/kernels/aot/csrc/gemm/int8_gemm_kernel.cu` 的 HIP 分支，保留版权和许可。
本仓将其放在 `sgl_kernel/csrc/dsv41_int8.cu`，不复制或改写官方 SGLang Python。
通用 INT8 量化、INT32 GEMM、缩放和 hipBLASLt plan 归 adapter；模型角色识别、packed 权重、
WoA/Markov/head 调度与融合接线归 **sglang-plugin-das 仓 `docs/dsv41-flash-w4a8-decode-migration.md` §7**。
原子来源哈希与两仓落位清单保存在该仓 `plans/dsv41-w4a8-decode-source.json`。

本轮以 adapter `bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c` 为起点；先前四项 sampling/shadow-matrix
脏修改保持独立。新 plugin 必须配套本接口，旧版 adapter 缺少 ABI 时不能运行新投影。

## ABI 与加载

Python 入口为 `from sgl_kernel.dsv41_int8 import load_native`，返回 `torch.ops.sgl_kernel`。

| 算子后缀（统一前缀 `dsv41_int8_`） | 职责 |
|---|---|
| `quantize_out` | per-token INT8、FP32 scale，half-away 舍入 |
| `gemm_out` / `scale_out` | unpacked grouped GEMM 与输出缩放 |
| `prepare` | 在 eager 创建 packed hipBLASLt plan，返回进程内 handle |
| `gemm_packed` / `scale_packed` | 使用 packed 权重和 plan 执行 GEMM/缩放 |
| `scale_scheduled` | 特定输出布局的 FP32 scale schedule |

加载顺序：完整已注册 ABI → adapter `native_ops` → 随包 `.cu` 的本地 JIT。
仅导入加载器不构建；部分 ABI、非 HIP 调用与 cold Graph capture 均明确拒绝。
JIT 使用 Torch 的扩展缓存与当前 HIP 工具链，不访问网络。目标容器须预装匹配的 Torch/HIP、
hipBLASLt 运行库及头文件、hipcc/C++ 编译器和 ninja；本次没有新增 adapter 环境键。
原生 plan 为进程内资源，不能跨进程传 handle；所有 pack/plan 必须先预热，再 capture。
Graph 内只更新激活；若权重变化，Graph 外重新 pack 并重新 capture。

## 安装与检查

在本仓根目录、目标 HCU 容器已有 Python 中执行：

```bash
python3 -m pip install --no-deps --no-build-isolation -e .
python3 -c 'from sgl_kernel.dsv41_int8 import load_native; print(load_native())'
python3 tests/kernels/test_dsv41_int8_native.py -v
```

也可提前生成已有 `native_ops` 扩展：`python3 setup_hip.py build_ext --inplace`。
`setup_hip.py` 已包含本 `.cu` 并链接 hipBLASLt；普通 wheel 的 package-data 也包含 `.cu`，支持离线 JIT。
已有的 import/bootstrap/平台语义保持原样，关闭 plugin 的 packed service 仍使用本 ABI 的 unpacked 算子。
可选包未装时不能将实际构建/内核错误吞掉并宣称成功。

2026-11-22 在 Windows/Python 3.12、CPU Torch 环境：完整 ABI 复用、部分 ABI 拒绝、CPU 调用拒绝、
cold capture 拒绝四项通过；HIP 量化、packed/unpacked 对拍、变输入 Graph 一项跳过。
尚未构建 HCU wheel、未验证目标 hipBLASLt 算法编号、未执行完整两仓加载/模型/精度/性能。
CPU ABI 结果不能替代这些硬件验收。

本机普通 wheel 内容探针构建成功，已核对 loader 与 `.cu` 随包且字节一致；
该探针包含工作树原有 sampling 改动，不作为发布包。L0 仍报告 45 项既有 shell CRLF 失败、
497 warnings；没有将其记录为全仓门禁通过。

## 使用 Skill 继续适配

使用 [hcu-adapter-dev](../skills/hcu-adapter-dev/SKILL.md)，输入固定两仓 SHA、Torch/HIP/hipBLASLt
版本、目标架构及失败的 shape/dtype/模式。交付 native 数值/Graph、实际包来源与组合调用证据；
新增模型融合由 plugin 仓对应开发 Skill 负责。通用规则见 [治理](governance.md) 和 [CI](ci.md)。
