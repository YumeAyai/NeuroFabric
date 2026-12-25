# RNCA 权重电路执行器改造

## 状态

已实现跨运行缓存、可选的小电路单 CTA 融合执行器，以及可选的设备端 RASM 控制循环。
ALU 仍执行原始 FFN 权重表达式 `coef * a * relu(b)`，没有以 GPU 原生整数算术代替 RASM 的加减乘除。

更新包交付时仅完成 macOS CPU 验证。合并前在 WSL / NVIDIA CUDA 平台复验了三个 CUDA 测试；合并后整数、张量、整程序、自举和双路分支共 17 项测试通过。

预热 Fibonacci 对照（合并前隔离副本，20 次中位数）为 legacy 5.02 ms、fused 7.99 ms、persistent 2.39 ms；persistent 的分支回读为 0。此结果仅适用于该样例。

## 修改

- `rasm.py`：缓存解析结果，增加 `engine` 参数和 `--engine` 命令行选项。
- `rasm_gpu.py`：跨运行缓存基本块和设备权重，缓存键包含源码解析结构、执行模式、CUDA 设备及 stream。原执行器的共享中间缓冲通过锁保护完整 enqueue 序列。
- `fused_plan.py`：将 FFN 图按依赖层分组，保留原权重、系数、ReLU 和残差累加。包含独立 NumPy 打包格式执行器。
- `fused_gpu.py`：单 CTA 融合基本块；设备端解释器在一次 kernel 内执行 ALU 权重电路、PC 跳转、输入、输出、暂存写入和 COMMIT。
- `control_plan.py`：缓存设备字节码，检查可达路径上的未定义临时值；包含独立 CPU 控制参考。
- `test_fused_runtime.py`：26 种 ALU 的边界值/确定性随机值对拍、程序与状态语义对拍，以及真实 CUDA 验收测试。
- `bench_fused_runtime.py`：先与 CPU 对拍，再分别报告首次调用和预热后的同步端到端耗时。

默认仍使用 `legacy`。其编译缓存已启用；`fused` 和 `persistent` 为显式选择，保留现有默认执行行为。

## 执行模式

| 模式 | 调度 | 权重计算 | 回读 |
|---|---|---|---|
| legacy | CPU 基本块调度 | 原 Triton 分层 kernel | 分支/可见输出 |
| fused | CPU 基本块调度 | 合格基本块单 CTA 融合；不合格回退原执行器 | 分支/可见输出 |
| persistent | GPU 指令 PC 循环 | 单 CTA 内执行打包权重图 | 结束时状态与结果 |

`persistent` 只运行选中的分支，不双路计算，不接受 `--speculate`。
输入字节预先上传；执行期间不支持向主机请求交互输入，耗尽后 IN 返回 -1。
WRITE 只更新 pending；READ 读取已提交状态；COMMIT 后新状态可见；带 pending 的 HALT 报错。
执行预算、越界 PC、输出容量和非 bit 的电路输出均有设备端错误状态。
一次解释器 kernel 启动不包含初始张量分配/清零及最终结果读取。

## 张量模式

`rasm.py protected_tensor.rnca --device cuda --tensor` 使用现有 Torch FP64 张量、非正交状态和提交契约路径。整数 persistent 引擎与张量模式各有自己的执行入口，当前不支持跨入口的单程序运行。

## 限制与取舍

- 单样本、单 CTA，面向小电路减少启动次数；不保证吞吐或耗时优于原版。
- 每组至多 8 个节点，组间 CTA barrier 保证依赖可见；没有依赖无法实现的跨 CTA 全局同步。
- 当前只接收 FFN 图，拒绝 head 图、同层输出冲突、残差维度超过 16384 或 tile 超过 65536 元素的图。
- `fused` 对上述不支持情况回退；`persistent` 明确报错，不悄悄改由 CPU 调度。
- 权重表采用 padding，乘除法可能占用较多内存；单 CTA 内较长循环可能更慢。稀疏压缩、资源阈值调优和较大图的分层策略仍需真实 GPU 数据。
- 缓存是进程内、有界条目数的 LRU，不是磁盘缓存。可通过各模块缓存函数的 `cache_clear()` 清空；Torch allocator 可能保留已释放显存。
- 本节的 CUDA 改造没有实现 CUDA Graph 或批量多程序执行。macOS 的 MPS/Metal 后端是随后加入的独立实现，见 `metal/README.md` 和文末更新；它不是 CUDA fused/persistent 的替代。

## 验证与复验

在更新后的完整工作区中进入：

```sh
cd src/rnca
python3 -m unittest -v test_fused_runtime
```

本机 CPU 验证的原始结果见同目录交付的 `validation.txt`。CUDA 测试在无设备时明确跳过；CPU 打包格式对拍不能替代 Triton 编译与设备同步正确性验收。

在原有兼容 CUDA/Triton 环境中运行（如项目已有 uv 环境，优先使用该环境的 `uv run --no-sync`；不要由此命令创建或安装新环境）：

```sh
python -m unittest -v test_fused_runtime
python rasm.py fibonacci.rnca --device cuda --engine fused
python rasm.py fibonacci.rnca --device cuda --engine persistent
python bench_fused_runtime.py fibonacci.rnca --repeats 20
python bench_fused_runtime.py branch_diamond.rnca --input input.bin --repeats 20
```

GPU 验收要求：三个 CUDA 测试均实际执行并通过，所有引擎与 CPU 输出一致；检查 `fused_block_runs` 确认未全部回退；最后比较预热耗时。首次调用包含构图、上传和 JIT 等成本，不能与热执行混报，也不能凭启动次数宣称加速。

## Bounded hybrid program

The persistent runner accepts a host-loaded FP64 hybrid bank via
`run_persistent(source, hybrid=(state, descriptors, constraints, count))`.
The ordinary instruction image includes `UPDATE %index` and `PROJECT`.
Descriptor rows are the candidate keys, their matching write directions,
one protected read direction, and one projection direction. The constraints
vector contains absolute L1 budgets for the target read, protected read and
collateral reads, followed by row values in index order.

A transaction permits multiple continuous updates and staged exact writes.
UPDATE builds on the last candidate. Each step checks the latest candidate
against all touched target reads and checks protected/collateral drift against
committed state. Any rejection stops before publication. COMMIT publishes
both categories; ordinary reads and projections see committed state only.

`QUERY.GT %predicate, row, threshold` compares the selected committed FP64
projection element with an exact i32 threshold, converted exactly to FP64.
It yields i32 1 iff the finite value is strictly greater, otherwise 0.
Equality chooses false. Invalid rows and nonfinite values trap. This contract
does not define a general floating-point-to-integer conversion.
`bidirectional_hybrid.rnca` uses the predicate in a device branch and then
executes a second transaction. See `test_bidirectional_hybrid.py` for both
branches, equality, and rollback when an update corrupts an earlier staged
target. The state
description is static for the duration of a launch. Dynamic handles,
arbitrary tensor opcodes and model-generated hybrid images remain separate
implementation work.

Run `python -m unittest -v test_hybrid_program` for success and rollback on CUDA.

## Task status

- U02: static shared bank descriptors and bounds checks are available. Device
  allocation, generation-checked handles and transactional lifetime changes remain open.
- U03: bounded bidirectional control passes on CUDA. Query-to-branch and
  integer-selected updates execute within the same kernel.
- U04: multiple bound continuous updates plus exact writes pass within the
  static bank; fixed protection and collateral budgets are validated on device.
- U05: Hybrid and Bidirectional Hybrid success/rollback are covered. Dynamic
  Representation Memory, Associative Recall, Array Sum, Bubble Sort and Linked
  List still require dedicated program-level acceptance.
- U06: model-independent ABI and model adapter remain follow-on work.

## Device main memory

Pass `memory=(object_slots, cells_per_slot)` to `run_persistent`. The GPU
starts with a zeroed fixed-capacity physical table and selects free slots at
runtime. No logical objects are created by loading the pool. Limits are
32 object slots and 64 i32 cells per physical slot. Allocation uses whole
slots; it does not compact variable-length extents.

- `ALLOC %handle, 1, length` allocates a zero-initialized exact array.
- `ALLOC %handle, 2, key_index` binds a new logical representation object
  to a direction in the physical bank catalog. Index -1 selects the first
  unbound direction on-device. Simultaneous duplicate
  bindings are rejected. FREE unbinds the object and leaves the shared
  matrix intact; re-binding can observe information still in that matrix.
- `LOAD %value, %handle, index` and `STORE %handle, index, %value` accept
  literal or register indices. Handles are i32 values and can be stored in
  exact cells. FREE, LOAD, STORE, RUPDATE and RPROJECT validate the slot,
  generation and live object kind on-device.
- `RUPDATE %handle` stages a continuous write; `RPROJECT %handle` reads
  the committed projection. `RRECALL %handle` searches live representation
  bindings by dot product against the bank query, breaking ties by slot.
  It returns an ordinary generation-checked handle.
- Allocations and frees are visible to execution inside the transaction
  through the descriptor shadow. LOAD reads committed payload, or zero
  for a newly allocated generation. COMMIT publishes shadow descriptors,
  exact payloads and staged continuous state. Traps leave committed state
  intact. A pending mutation at HALT is rejected.
- Status 9 is pool or binding exhaustion, 10 invalid/stale handle or empty
  recall, 11 wrong object type or bounds, and 7 continuous contract rejection.

The bank catalog is preloaded physical geometry, not a logical object
table. Arbitrary device-generated key vectors and cross-launch session
persistence are not part of this bounded pool. Older static RASM objects
are retained as a compatibility path with separate storage. Run
`python -m unittest -v test_main_memory` for the dynamic GPU programs.

## v0.1 persistent sessions

See ABI.md and ISA.md. Session owns device allocations across launches.
Pending scratch is initialized by device-to-device copy. New directions can
be registered between executions, with logical binding still decided by
device ALLOC. Static objects retain their existing compatibility path.
test_runtime_abi covers Program A/B/C, traps, and budget failure.




## macOS / Apple Silicon Metal update

The optimized Metal backend is in `src/rnca/metal/`. It preserves FFN weight circuits and runs integer control, dynamic objects and exact storage on MPS. The default kernel uses a 512-thread group and 16 SIMD lanes per weight node. Strict continuous state remains CPU FP64 with explicit service pauses. GCD analysis, ablation, performance and reproduction details are in `src/rnca/metal/README.md` and `../RNCA-METAL-REPORT.md`.
