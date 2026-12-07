# SGLang Engram IDLE 兼容处理

## 用途与范围

适用于官方 SGLang v0.5.22 与 HCU adapter、可选 hcu_sglang plugin 的组合。
DP attention 的空闲 rank 为参加 MLP/EP 同步可能具有补齐后的非空输入，
但 forward mode 仍为 IDLE。官方 EngramHasher.forward 仅对空输入提前返回，
非空 IDLE 会触发 `engram serves extend, target-verify and decode, not 4`。

这是空闲输入的兼容修复，不改变真实请求的哈希、历史初始化、接受判断或采样。
不修改官方源码，也不依赖 sglang-das。此前接受长度约 1、接受率约 0 的根因
尚未由这次崩溃日志证明，不能将本修复当作接受率问题已经解决。

## 实现与加载

- `hcu_adapter/bridges/sglang_engram_idle.py` 使用官方 HookRegistry AROUND seam。
- SGLang 宿主桥在已有平台和算子初始化之后注册，非 HIP 不注册。
- IDLE 返回同设备、int64、形状为 `(token_count, layer_count, hash_head_count)` 的零哈希；
  不读取请求槽位，不修改 Engram 历史。未初始化 history 仍报错。
- 非 IDLE 将原参数直接传给当前原实现，保留前序包装和异常。
- 空闲 rank 仍执行模型和分布式同步；没有跳过整个 forward。
- 重复安装不重复注册；若目标已应用其他 Hook 而本 Hook 尚未注册则拒绝迟到接入。
- adapter 运行时登记归入已有 `platform_detect` 类别，mechanism 为 seam；无新增环境变量或算子档位。

部署时更新 D 进程实际加载的 adapter，完整重启 D。无需为本修复修改 decode.sh、
prefill.sh 或官方 SGLang。正常注册日志为：

```text
HCU adapter: Engram padded-IDLE compatibility hook registered
```

还应核对官方 HookRegistry 日志中 `sglang.srt.layers.engram.EngramHasher.forward`
已应用，再运行有空闲 rank 的 DP8 请求检查不再触发上述断言。只看到注册日志
不能代替模型运行验收。

## 执行与验证（2026-11-25）

使用 Python 3.12 CPU Torch 环境，在新解释器中设置 `HCU_ADAPTER_HOST=none`、
`PYTHONPATH` 指向 adapter，`HCU_TEST_SGLANG_TREE` 指向用户提供的官方 v0.5.22 根目录：

```text
python -m pytest tests/adapter/test_sglang_engram_idle.py -q
python -m pytest tests/adapter/test_sitecustomize_sequence.py -q
python ci/l0_gate.py
```

新增回归 9 项 CPU 用例通过，1 项 HIP Graph 用例因无设备跳过。官方源码回归
从指定树抽取真实 ForwardMode 和 EngramHasher.forward，并加载真实 HookRegistry；
先复现原断言，再经 install/apply_hooks 验证变长 IDLE、历史不变、模块函数别名传播
及重复注册。该验证不是完整 SGLang 模型导入或服务测试。

与既有启动序列测试合跑：13 passed、3 skipped、1 failed。失败为既有
`qsa_pool.install()` 未置于 try/except，HEAD 中已有相同接线；未扩大本次修改范围。
L0 为 45 fail，均是既有 shell 文件 CRLF；另有既有警告。本次没有修改这些 shell 文件。

未验证：真实 HCU Graph、完整 adapter/plugin 加载、DP8/EP8 通信、PD 服务和接受率。
GPU 回归已提供 `test_idle_graph_replay_does_not_modify_history`，待 HIP 环境执行。
现有 sampling/FlashInfer 等用户改动保留。本次未提交、安装到服务器或重启服务。
