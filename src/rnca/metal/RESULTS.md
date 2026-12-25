# GCD 权重电路优化结果

## 瓶颈

一个 RV 程序的 MOD 电路包含 135 个依赖层、6,611 个 FFN 节点、82,232 个权重系数项。GCD 1071 / 462 执行 3 次 MOD。原 Metal kernel 每个节点由一个 thread 逐项计算，使用 32 线程 threadgroup；较宽节点最多有 60 个 SwiGLU 权重项。
消融显示：threadgroup 从 32 扩到 128 线程后 GCD 从约 80 ms 降到 29.8 ms；16 条 SIMD lane 协作计算节点内的权重项，继续降到 13.8 ms；提高至 256 / 512 线程后为 8.0 / 5.2 ms。把残差搬到 threadgroup memory 几乎没有收益。
## 保留的电路语义

没有改变权重、系数、ReLU 或 `coef * a * relu(b)` 表达式。每个节点由 16 条 SIMD lane 分摊原始权重项；lane 0 按原顺序累加项结果，保留 FP32 的加法顺序，输出继续逐 bit 检查。512 线程共同承担一个电路图的各节点，不用 GPU 原生整数 ALU 代替电路。
## GCD 消融

| 变体 | GCD 预热中位数 ms |
|---|---:|
| baseline | 79.97 |
| wide | 29.84 |
| coop16 | 13.79 |
| coop16x256 | 8.01 |
| coop16x512 | 5.18 |

默认选择 512 线程、每节点 16 lane 协作、device memory 残差。

## 端到端性能

最终基准同步墙钟计时 10 次，包含张量分配、初始化与最终读回。GPU event 时间另列于 performance.json。对照列来自前一版 Metal 后端的相同程序测试；CPU 与 grouped MPS 为本次同机重测。

| 程序 | 前一版 Metal ms | 优化 Metal ms | 相对前版 | MPS 主机调度 ms | 优化 GPU event ms |
|---|---:|---:|---:|---:|---:|
| fibonacci | 10.78 | 2.23 | 4.83× | 30.44 | 1.03 |
| factorial | 8.25 | 2.19 | 3.76× | 95.60 | 1.26 |
| gcd | 79.52 | 5.34 | 14.88× | 118.64 | 3.92 |
| bit_operations | 2.26 | 2.08 | 1.09× | 9.74 | 0.26 |
| branch_diamond | 2.37 | 1.50 | 1.59× | 2.08 | 0.18 |

GCD 端到端约快 14.9×；单次 GPU event 约 3.92 ms，CPU 提交/分配/读回约占余下部分。

基准机器为 Apple Silicon、macOS、PyTorch 2.16.0；自动 CPU fallback 关闭。首次 shader 编译约 12 ms，逐程序冷首次与所有样本在 performance.json。

## 对拍

最终 Metal 回归 15 项通过、零跳过。另有 512 组随机与边界 DIV/MOD 输入，以及 32 组输入驱动 GCD（包括 0、1、Fibonacci 大数和随机正整数），都与 CPU 参考机逐值相等。跨程序 Session、动态对象、撤销、保护契约、FP64 阈值分支也通过。
