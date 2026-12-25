# RNCA Metal 后端

本目录实现 Apple Silicon 上可运行的权重电路机器：整数 PC、分支、循环、动态对象表、shadow 精确存储及其 COMMIT 由单个 Metal 线程组执行。原始 FFN 权重表达式保持为 `coef * a * relu(b)`，没有用原生 GPU 整数 ALU 替换 RASM 算术。

严格连续状态保留 CPU NumPy FP64：GPU 在 UPDATE / RUPDATE、PROJECT / RPROJECT、QUERY.GT 和需要发布连续状态的 COMMIT 处显式暂停，CPU 验证后恢复设备 PC。此类混合程序有可计数的服务同步；纯整数程序没有这些中途服务。

实际结果与性能表见 **RESULTS.md**，原始样本见 performance.json。

## 文件

- `runtime.metal`：一个线程组执行完整指令循环；各电路层通过设备内存 barrier 同步。
- `metal_backend.py`：稀疏权重打包、设备缓存、持久 Session、FP64 服务与恢复协议。
- `metal_plan.py`：设备字节码和运行时定义检查的元数据。
- `cpu_reference.py`：独立的 CPU 控制与对象 VM，整数运算调用原 NumPy 权重电路；严格服务数学与 Metal 主机服务共用 StrictBank。
- `test_metal_backend.py`：15 项真实 Metal 验收测试。
- `grouped_mps.py`：性能对照，逐组 MPS 权重运算、CPU 状态和调度，预热时缓存权重。
- `benchmark.py`：同步端到端计时，对比 CPU / grouped MPS / Metal，及严格 Session。
- `run_metal.py`：命令行入口，可选择 CPU 对拍与诊断快照。
- `validation.log`、`performance.json`、`benchmark.log`：实际执行记录。

## 精度与事务

1. 所有整数 ALU 都执行原始 FP32 权重图。每次结果解码前检查 bit 必须为 0 或 1。
2. 句柄、代次、类型、范围、分配、释放和精确 payload 在 GPU 上检查与操作；`objects` 设备缓冲跨 execute 调用保持同一地址。
3. WRITE / STORE 只修改 pending / shadow。READ / LOAD 读取已提交数据；新代次的 LOAD 在首次 COMMIT 前返回 0。
4. FP64 candidate 保留在 CPU；每次连续更新重新检查所有已触及 target，以及相对已提交状态的保护和 collateral L1 预算。任何失败停止恢复 GPU，丢弃 candidate 与未提交 shadow。
5. COMMIT 在设备内发布精确状态；若有连续 candidate，kernel 随即暂停，由持有 Session 锁的主机服务发布已经验证的 FP64 candidate，然后继续。execute / snapshot / add_direction / set_limits 在同一 Session 内串行化，因此 API 观察者不会看到两部分之间的中间状态。
6. 事务保证覆盖指令陷阱、预算耗尽和契约拒绝；不提供进程崩溃、GPU 硬件故障或外部绕过 Session 锁直接修改缓冲区时的原子性。
7. 更早的 COMMIT 在后续失败后保留。HALT 时未提交的变更返回错误。
8. RRECALL 的静态方向得分在 CPU FP64 计算为顺序秩，动态 live binding 的选择、平局按 slot 选择、句柄生成都在 GPU 执行。添加方向后更新设备秩表。方向与 query 在 execute 中保持不变。

严格预算未自动放宽。测试包含 `1 + 1e-10 > 1`：FP64 服务返回 true，GPU 使用返回的谓词选择分支；FP32 会将这个输入舍入为 1。

## 对拍范围

实际设备上 15 项通过、零跳过，见 validation.log：

- 全部 26 种 ALU，每种 8 组边界/确定性随机输入，共 208 个结果，在同一次 Metal 机器调用中与原 CPU 权重电路对拍。
- 原始 Fibonacci、阶乘、GCD、位运算、十进制词法、自举计算器及两侧分支程序。
- 数组求和、链表遍历、动态分配、释放、过期句柄、类型、越界、容量和代次耗尽。
- 多程序 A/B/C 共享同一设备对象表、带输入字节的句柄传递、非正交严格状态、关联召回及平局规则。
- 预算、未提交 HALT、契约拒绝回滚；先提交再失败保留旧提交。
- GPU 上运行时定义检查，区分真正未初始化读取与静态编译器无法证明的条件关联。

CPUReference 的控制流、精确对象存储与 GPU 实现独立，严格 FP64 服务实现共用。因此还用直接期望状态、保护/目标误差以及低于 FP32 分辨率的谓词测试验证服务；这不构成对任意输入或任意矩阵的形式化证明。

## 状态码

沿用 v0.1 的 0–11：0 HALT；1 budget；2 pending；3 PC；4 输出容量；5 电路非 bit；6 bank index；7 contract；8 非有限 QUERY；9 pool/binding/generation 容量；10 无效句柄/空召回；11 类型/边界。

Metal 新增 12：读取尚未定义的临时值。
原 control_plan 保守拒绝 bootstrap_calc 的关联分支，Metal 编译器保留语法/控制目标检查，并将定义检查下放设备。未定义值不会被初始零值掩盖。

## 复现

需要 macOS + PyTorch MPS 环境（作者环境 CPython 3.13.11 ARM64、PyTorch 2.16.0、NumPy 2.5.5；精确依赖记录见 `requirements-macos-arm64.txt`），无需 CUDA 或 Triton。在仓库根执行：

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 src/rnca/metal/run_metal.py src/rnca/fibonacci.rnca --check
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -m unittest discover -s src/rnca/metal -p test_metal_backend.py -v
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 src/rnca/metal/benchmark.py --repeats 10
```

原 RASM CLI 也已接入 Metal（`--device mps`）：

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 src/rnca/rasm.py src/rnca/fibonacci.rnca --device mps --engine persistent
```

`--device mps` 的默认 legacy 参数也映射到同一 Metal 设备执行器；fused 和 speculate 参数不在这个入口支持。原 CUDA/CPU 分支保持原实现。

需要单独指向另一份 RNCA 源码时设置 `RNCA_SOURCE=/absolute/path/to/src/rnca`。
若 PyTorch 在 agent 沙箱内初始化 ARM JIT 失败，请在获准的系统 shell 中执行。本次所有设备测试均在沙箱外、禁用自动 CPU 回退的条件下执行。

## API

```python
from metal_backend import Session
session = Session(rows=1, dimension=3, slots=4, cells=2,
                  protected=[1.,0.,0.], query=[0.,1.,1.])
session.add_direction([1.,1.,0.], [6.])
a = session.execute(program_a)
b = session.execute(program_b, input_bytes=handle_bytes)
snapshot = session.snapshot()  # 显式诊断回读
```

`Session.bank` 是包含 `.state` FP64 NumPy 矩阵的 StrictBank，`Session.objects` 是持久 MPS i32 表；这一混合布局与原 CUDA Session 的全 GPU FP64 bank 不同。静态 `.object` 是每次调用的兼容存储，跨程序持久对象使用 ALLOC / LOAD / STORE。

## 限制与计时口径

- 当前单程序、单线程组。固定对象池最多 32 slots × 64 cells，连续 bank 最多 16 × 32，方向最多 32。
- 不支持任意 head 电路、任意张量 ISA、设备端生成新方向、批量多程序并行或会话磁盘恢复。
- 使用稀疏 CSR 风格权重表，避免先前 padded 表的空间放大；没有改变电路数学。
- `machine_launches` 只计解释器 dispatch，不包含 Torch 张量初始化、上传、最终输出和诊断回读。
- `branch_readbacks=0` 指普通整数 BR 不向 CPU 回读条件；严格 QUERY 会调用 FP64 主机服务，记录在 `fp64_services`，不能据此称混合程序全 GPU。
- 性能是同步墙钟端到端结果，包含每次执行的分配、初始化和读回；单独记录 shader 编译与首次调用。预热权重缓存适用于两个 GPU 路径。
- 基准为少量小程序、10 次样本，不代表大负载、神经模型端到端或跨设备比较。严格 FP64 服务可能使小型混合 Session 变慢，应以实测表为准。
