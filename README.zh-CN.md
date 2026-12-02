# polaris-8gb-moe

**在 2018 年的 AMD Polaris 显卡上，用 25 tok/s 跑 35B 参数的 MoE 大模型——不用 ROCm，不用 CUDA，不联网。**

这里记录了把 Qwen3.6-35B-A3B 塞进 RX 590 GME（8 GB 显存，256 GB/s）的完整过程：自编译 Vulkan 后端、专家级 CPU 卸载、投机解码，以及**自建混合精度量化**。

如果你手里是 RX 470 / 480 / 570 / 580 / 590，这份记录是给你的。这些卡在 ROCm v5.x 被彻底移除，几乎所有教程都不再管它们——但它们还能用，只是配置方式和 N 卡完全不同。

```
RX 590 GME 8GB · Xeon E-2174G · 64GB DDR4-2667 · Windows 11 · Vulkan
Qwen3.6-35B-A3B（35B 总参数 / 3B 激活，256 专家，40 层）
→ 解码 24.87 tok/s，预填充 80.5 tok/s，8K 上下文
```

> **版本锁定。** 本文数字来自 llama.cpp commit `bf062c60187c94a50aa292ed79fda3e1f0e03ab1`（Vulkan 推理）和 `b12858`（CPU 版 `llama-quantize`）。`--moe-cache-mib`、`--spec-type draft-mtp`、`-cmoe` 这几个参数在不同版本间会变；换 commit 编译前先用 `llama-server --help` 核对。

## 两步跑通

假设 `llama-server.exe` 已在 `PATH`，且已备好 Q4_K_M 模型和 MTP 草稿头，两条命令：

```powershell
# 1. 生成混合精度专家版本（纯 CPU，3–9 分钟；输出默认是 <输入名>-MIX2.gguf）
.\scripts\quantize_mix.ps1 -InputModel Qwen3.6-35B-A3B-Q4_K_M.gguf -Preset mix2 -OutputModel Qwen3.6-35B-A3B-MIX2.gguf

# 2. 启动
.\scripts\start_qwen_mix.ps1 -Model Qwen3.6-35B-A3B-MIX2.gguf -Draft mtp-Qwen3.6-35B-A3B-Q4_0.gguf -Cache 3840
```

Windows 默认禁止运行未签名脚本，报 `cannot be loaded because running scripts is disabled` 时，先 `Unblock-File .\scripts\*.ps1`，或者用 `powershell -ExecutionPolicy Bypass -File .\scripts\start_qwen_mix.ps1 -Model ...` 调用。

---

## 为什么要有这个仓库

Polaris（GCN 第四代）没有 ROCm 支持，也没有 INT8 点积指令。现有教程基本只有两种结论：要么显存装得下整个模型，要么放弃。

| 硬件 | 配置 | 解码速度 |
|---|---|---|
| Radeon Pro 580 8 GB（Polaris） | Q4_K_M，`ncmoe 35`，Metal | 9.83 tok/s |
| RX 480 4 GB | Q4_K_M，`ncmoe 48` | 3.41 tok/s |
| RX 7800 XT 16 GB（RDNA3，576 GB/s） | Q4_K_M，整层卸载 | ~13 tok/s |
| **RX 590 GME 8 GB（本仓库）** | **MIX2 + 3840 MB 专家缓存 + MTP** | **24.87 tok/s** |
> 第三方数据来自 [ToshLLM](https://toshllm.com/es/benchmarks/model/qwen3-coder-30b-a3b) 和 [RunLLMLocal](https://runllmlocal.com/model/qwen3-30b-a3b/) 的社区提交，跑的是 Qwen3-Coder-30B-A3B（128 专家），提示与引擎都不同，只能作量级参考，不是受控对比。只有 RX 590 那一行是本机实测。

RX 7800 XT 的显存带宽是 RX 590 的 2.25 倍，速度却只有一半——因为它卸载的是整个 transformer 层，而我们卸载的是单个专家。这是本仓库唯一的主题：**在小显存卡上，怎么切模型比卡有多快更重要。**

---

## 实测结果

同一台机器、同一提示（5283 token 中文）、`temp 0`、`seed 42`、`n_predict 96`、每次关闭前缀缓存。模型 Qwen3.6-35B-A3B。

| 版本 | 专家精度 | 文件大小 | BPW | 解码 | 预填充 |
|---|---|---|---|---|---|
| 官方 Q4_K_M | q4_K | 19.13 GB | 4.74 | 21.94 | 69.4 |
| MIX3 | q3_K | 14.25 GB | 3.53 | 22.94 | 69.8 |
| **MIX2** | **q2_K** | **11.21 GB** | **2.78** | **24.87** | **80.5** |

调优前的基线是 18.63 tok/s，全套工作净提升 **+33.5%**。

---

## 真正起作用的只有三件事

### 1. 专家级卸载，不是整层卸载

`-cmoe` 把所有专家张量留在内存，只把当前激活的专家按需搬进显存，并用固定大小的池（`--moe-cache-mib`）缓存。35B-A3B 每个 token 只碰约 3B 参数，所以 PCIe 流量远小于整层卸载。

这台机器上 3840 MB 是上限：MIX2 档位下 4352 更慢、4608 加载即分配失败；19 GB 原版下超过 3840 直接 `Compute error`。

### 2. 把 `token_embd` 挪出显存

token embedding 矩阵在解码阶段只做单行查表，却整块常驻显存。`-ot 'token_embd\.weight=CPU'` 把它挪走几乎零代价，省出约 180 MB，让专家池从 3584 顶到 3840 MB——实测 21.56 → 21.94 tok/s，+1.8%。

### 3. MTP 投机解码

模型自带 multi-token-prediction 草稿头。`--spec-type draft-mtp --spec-draft-n-max 2` 让主模型一次前向产出约 2.5 个被接受的 token。去掉它，每次前向只出一个 token，实测增益直接消失。

---

## 自建混合精度量化

这部分是 llama.cpp 现有教程里没有的。

官方 `llama-quantize` 用一套统一配方。对 Qwen3.6-35B-A3B 来说，这套配方在这张卡上是错的，因为**文件里 88% 是专家权重**：

| 张量 | 官方 Q4_K_M 中的类型 | 大小 |
|---|---|---|
| `ffn_{gate,up,down}_exps`.weight × 40 层 | q4_K | **16.9 GB** |
| attention（`attn_q/k/v/output`）× 40 | q4_K / q8_0 | ~1.7 GB |
| `output.weight` | q8_0 | 0.33 GB |
| `token_embd.weight` | q4_K | 0.18 GB |
| 共享专家张量 | q8_0 | 0.32 GB |

压非专家张量（多数"瘦身"配方做的事）最多省 400 MB。真正有效的是压专家：

```powershell
llama-quantize --allow-requantize --pure `
  --tensor-type 'ffn_.*_exps\.weight=q2_K' `
  --output-tensor-type q4_0 --token-embedding-type q4_0 `
  Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-MIX2.gguf Q4_K_M
```

19.13 GB → 11.21 GB，专家 2.625 bit，其余保持 4 bit 以上。

**两个必须知道的坑**（详见 [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md)）：

- 不加 `--pure`，`Q4_K_M` 的混合规则会把 attention 从 q4_K **升级**到 q6_K，产物涨到 **20.05 GB**，比原文件还大。
- 量化要 3–9 分钟。必须用独立进程跑；父进程被杀会留下 GGUF 头未回填的半成品，加载报 `invalid magic characters`。

---

## 精度与速度的取舍

在这张卡上"越小越快"并不成立——模型越小能塞进 3840 MB 缓存的专家越多，但位宽降低也会拖低投机解码的接受率（实测：MIX2 为 0.737，全部专家在远端时为 0.551）。

| 档位 | 文件 | BPW | PPL | 解码 | 说明 |
|---|---|---|---|---|---|
| Q1_0 | 4.95 GB | 1.23 | — | 17.3 | 能全部装进显存，却比 MIX2 慢 |
| Q2_0 | 9.55 GB | 2.37 | — | — | 本轮未测 |
| **MIX2** | **11.21 GB** | **2.78** | **7.13** | **24.87** | 速度最优，专家 q2_K |
| Q2_K | 12.05 GB | 2.99 | — | — | 统一 q2_K |
| MIX3 | 14.25 GB | 3.53 | 6.58 | 22.94 | 专家 q3_K |
| Q4_K_M | 19.13 GB | 4.74 | 5.96 | 21.94 | 上游原版，却是最慢的 |

两点需要说清楚：

- **质量：测了，但样本很窄。** 同一篇 1,024 token 中文文本上的困惑度：Q4_K_M 5.96、MIX3 6.58、MIX2 7.13，相对原版分别 +10.4% 和 +19.5%。这是单语料上的方向性信号，不是任务评测。注意事项和复现命令见 [docs/RESULTS.md](docs/RESULTS.md)。
- **Q1_0 那一行证明"小就快"是错的。** 4.95 GB 全部装进显存，反而比 11.21 GB 需要换入的 MIX2 慢——瓶颈是每 token 的专家流量和投机接受率，不是权重大小。

---

## 你不需要 64 GB 内存

这台机器有 64 GB，但速度快跟它没关系。**内存容量只决定模型能不能加载，速度由 8 GB 显存池和 PCIe 3.0 带宽决定。**

| 档位 | 权重 | 运行开销 | 实际需要内存 |
|---|---|---|---|
| MIX2 | 11.21 GB | ~2.5 GB | **16 GB 能跑，24 GB 舒适** |
| MIX3 | 14.25 GB | ~2.5 GB | 最低 20 GB，24 GB 舒适 |
| 官方 Q4_K_M | 19.13 GB | ~2.5 GB | 最低 24 GB，32 GB 舒适 |

从 64 GB 降到 32 GB 不会改变 tok/s：专家缓存在显存里，权重是顺序读取的。多出来的内存买到的只是"同时留几个量化版本不重复读盘"和一并发浏览器/IDE 的余量。

这里用 64 GB 只是工作站本来就这样。**一台 16 GB 的机器跑 MIX2 + 3840 MB 缓存，按内存账目推算速度不变**，只要不同时跑别的吃内存的东西。这一条是算出来的，没有在 16 GB 机器上实测。

---

## 快速开始

### 先拿到模型

本仓库不分发权重。你需要一份同布局的 Qwen3.6-35B-A3B GGUF（40 层、256 专家、top-8、张量名为 `ffn_{gate,up,down}_exps`），以及配套的 MTP 草稿头。动手前先用 [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md) 里的清单核对张量名：名字不一样的话方法照样成立，但每个正则都要重新推。同一套做法在 Qwen3-30B-A3B 和 Qwen3-Coder-30B-A3B 上也能用，这两个镜像更多。

```powershell
# 1. 编译带 Vulkan 的 llama.cpp（Polaris 有几个坑，见 docs/BUILD.md）
# 2. 准备基础模型
#    Qwen3.6-35B-A3B-Q4_K_M.gguf   （约 19 GB）
#    mtp-Qwen3.6-35B-A3B-Q4_0.gguf （草稿头，约 1 GB）
# 3. 生成混合档位
.\scripts\quantize_mix.ps1 -InputModel path\to\Q4_K_M.gguf -Preset mix2

# 4. 启动
.\scripts\start_qwen_mix.ps1 -Model path\to\MIX2.gguf -Draft path\to\mtp-Q4_0.gguf
```

服务监听 `127.0.0.1:8098`，提供 OpenAI 兼容接口。

测自己的卡：

```powershell
.\scripts\probe.ps1 -Model path\to\MIX2.gguf -Draft path\to\mtp.gguf -Cache 3840 -Tag baseline
```

---

## 试过但没用的

负面结果占这份记录的一半价值。以下全部是实测，不是推测：

| 尝试 | 结果 |
|---|---|
| `--moe-cache-cpu-share 0.6` | Vulkan 上连接被强断 |
| `--no-kv-offload`（KV 放内存） | 9.34 tok/s，每 token 走 PCIe 读全部 40 层 KV |
| `-ncmoe 99` + 4608 缓存（19 GB 原版，非 MIX2） | 15.70 tok/s，接受率掉到 0.551 |
| `--no-mmap` | 加载失败，19 GB 匿名内存分配 |
| MTP `n=3` | 21.42 tok/s，接受更多但每步更贵 |
| 用 ngram-cache 替代 MTP | 单独 16.57，组合 25.24，仍不如纯 MTP |
| 改 MoE 淘汰策略（`crf_half_life` 128→2048、`n_class` 8→12，重新编译） | 21.73 tok/s，噪声带内，已回滚 |
| `-ncmoe 8` + 4608/5120 缓存 | 加载阶段显存不足 |
| `GGML_VK_NO_BARRIER`、`DISABLE_FUSION`、`DISABLE_ASYNC` | 全部崩溃或更慢 |

细节与日志：[`docs/WHY-NOT-STRATA.md`](docs/WHY-NOT-STRATA.md)。

---

## 剩余时间花在哪

MIX2 的 40.2 ms/token 大致拆成：

| 组成 | 耗时 | 能不能降 |
|---|---|---|
| 专家 PCIe 传输 | ~9.5 ms | 只能靠更大的缓存或更小的专家 |
| attention + output + KV 显存读取 | ~10 ms | 只能降 attention 精度 |
| MTP 草稿模型 | ~6 ms | 它本身是净赚的 |
| 计算与同步 | ~8 ms | Polaris 没有 INT8 点积 |

约 25 ms 与专家缓存无关。这就是为什么继续缩小模型收益迅速衰减，也是为什么这张卡靠软件到不了 30+ tok/s。

---

## 目录结构

```
docs/
  HARDWARE.md          机器完整配置，以及每个部件为什么重要
  RESULTS.md           全部实测矩阵
  QUANT-RECIPE.md      MIX2 / MIX3 的生成方法，含两个坑
  BUILD.md             Windows + Polaris 上编译 llama.cpp Vulkan
  WHY-NOT-STRATA.md    为什么更深的内存分层在这里无效
scripts/
  quantize_mix.ps1     生成混合精度 GGUF
  start_qwen_mix.ps1   调优后的启动器
  probe.ps1            单配置基准测试
patches/
  0001-repack-q2K-enable-avx2.patch
benchmarks/
  README.md            测量协议
```

---

## 局限

- **单机、单模型。** 所有调参数字来自一台 RX 590 GME。方法（专家级卸载 + 专家自定量化 + MTP）应当能迁移到其他 Polaris 卡和其他 MoE 模型，但具体的缓存大小（3840 MB）不能照搬。
- **质量只有一个困惑度数字。** 没跑 MMLU，没跑代码题，也没做人工对比。单篇中文语料的困惑度只能说明 MIX2 离原版比 MIX3 更远，回答不了"它会不会在你的具体任务上出错"。
- **只有 Windows。** 脚本是 PowerShell。llama.cpp 的参数在 Linux 上完全一样，只有启动器需要移植。
- **Qwen3.6-35B-A3B 是特定的社区模型。** 量化配方里的张量名（`ffn_*_exps.weight`）对应它的 GGUF 结构，其他架构需要调整匹配规则。

---

## 许可

MIT，见 [LICENSE](LICENSE)。

基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）。Vulkan 后端用 MSVC 14.44 + Vulkan SDK 从源码编译。
