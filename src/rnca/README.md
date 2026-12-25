# RNCA — 权重电路有界机器（当前工作树）

本目录是当前 RNCA 工作树（`src/rnca/`）。它是研究原型，不是产品。

## 快速入口

| 文件 | 作用 |
|---|---|
| `rasm.py` | RASM 解析/汇编、26 种 ALU 的权重电路展开、CPU 参考路径；`--device cuda` 走 Triton，`--device mps` 走 Metal |
| `rasm_gpu.py`、`fused_plan.py`、`fused_gpu.py`、`control_plan.py` | CUDA/Triton 的 legacy/fused/persistent 路径；需要 CUDA 设备与 Triton |
| `rasm_tensor.py`、`runtime_abi.py` | 张量指令 profile 与持久 FP64 Session ABI（CUDA） |
| `metal/` | Apple Silicon Metal 后端（单 threadgroup、512 线程、每节点 16 lane）；见 `metal/README.md` |
| `compiler/` | C → RASM 原型、共享 CFG/SSA/依赖 IR、MPS C 前端；见 `compiler/README.md` |
| `ISA.md`、`ABI.md`、`RUNTIME.md` | ISA/ABI/运行时语义与已知边界 |
| `test_*.py`、`metal/test_metal_backend.py`、`compiler/test_*.py` | 验收测试 |

## 复验（Apple Silicon macOS）

在装好 `requirements.txt` 依赖的 Python 环境（作者环境 CPython 3.13.11、torch 2.16.0、numpy 2.5.5）中执行：

```sh
cd src/rnca

# 顶层 CPU 测试：35 项，13 通过（含 4 项 find_diamond 测试），22 项因无 CUDA 跳过
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -m unittest discover -p 'test_*.py'

# Metal 后端：15 项通过
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -m unittest discover -s metal -p test_metal_backend.py

# 共享 IR / 编译器：6 项通过；另有 test_ir.py、test_c2rasm.py、gpu/test_c_frontend.py
cd compiler
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -m unittest test_unified_compiler
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 test_ir.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 test_c2rasm.py
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 gpu/test_c_frontend.py
```

单程序快速检查：

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 rasm.py fibonacci.rnca --device mps --engine persistent   # 55
```

**CUDA 路径需要 CUDA 设备与 Triton 才能复验**；无 CUDA 的机器上相关测试会明确跳过。

## 已知边界（详见 RUNTIME / ISA / metal README）

- 单程序、单线程组、固定容量对象池（32×64 cells）与连续 bank（16×32）；无批量、无 CUDA Graph。
- 严格 FP64 连续状态由 CPU 服务（Metal 路径在 UPDATE/COMMIT/QUERY 处暂停）；纯整数程序不需要服务。
- 权重 ALU 保留原始 FP32 表达式 `coef * a * relu(b)`；bit-exact 依赖累加顺序与具体设备栈。
- C 子集不含指针/数组/结构体/浮点/函数调用/初始化全局量；GPU C 前端只认极简语法。
- 性能数字仅来自 5 个微程序 × 10 次采样 × 单台 Apple Silicon 机器；不能外推到大图、批量或 LLM 推理。
