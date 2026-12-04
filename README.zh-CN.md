# Ember

**Ember（余烬）——让老旧硬件重新焕发计算潜力。在 2018 年的 AMD Polaris 显卡上，用 24.3 tok/s 跑 35B 参数的 MoE 大模型，其中 22.5 tok/s 保持原版权重不变。**

> 2026 年 12 月由 `polaris-8gb-moe` 更名而来。仓库地址保持不变——`https://github.com/hp6590728-beep/polaris-8gb-moe`——以免打断已有链接和搜索索引。下文出现的 "Polaris" 一律指 AMD 那代 GPU（GCN 第四代），不是项目名。

Ember 记录了把 Qwen3.6-35B-A3B 塞进 RX 590 GME（8 GB 显存，256 GB/s）的完整过程：自编译 Vulkan 后端、专家级 CPU 卸载、投机解码，以及**自建混合精度量化**。

**本仓库的三项交付，含全部实测数字，一页看完：[docs/MAIN-RESULTS.md](docs/MAIN-RESULTS.md)** —— Qwen3.6 Q4_K_M（纯文本）、Qwen4 Q4_K_M（纯文本）、Qwen4 Q4_K_M 带视觉投影。

如果你手里是 RX 470 / 480 / 570 / 580 / 590，这份记录是给你的。这些卡在 ROCm v5.x 被彻底移除，几乎所有教程都不再管它们——但它们还能用，只是配置方式和 N 卡完全不同。

```
RX 590 GME 8GB · Xeon E-2174G · 64GB DDR4-2667 · Windows 11 · Vulkan
Qwen3.6-35B-A3B（35B 总参数 / 3B 激活，256 专家，40 层）

Q4_K_M，密集张量重压   → 解码 24.29 tok/s，预填充 121 tok/s，PPL +1.5%
Q4_K_M，原样不动       → 解码 22.50 tok/s，预填充  92 tok/s，权重未改动
MIX2（专家 q2_K）      → 解码 24.87 tok/s，预填充  80 tok/s，PPL +19.5%
```

三行是同一个模型、同一张卡、质量曲线上的三个点。19% 的困惑度涨幅在真实任务里没法接受，所以**本仓库以 Q4 为基准**，下面所有关于引擎行为的结论都是在 Q4 上测的。

"原样不动"指的是没有任何张量被重写，不代表输出逐位相同。KV 缓存是 `q4_0` 量化的，这块 GPU 又没有 fp16 运算，所以 token 概率与 CPU 上 f32 跑会有微小差异。同一份权重，浮点噪声。

> **版本锁定。** 本文数字来自 llama.cpp commit `bf062c60187c94a50aa292ed79fda3e1f0e03ab1`（Vulkan 推理）和 `b12858`（CPU 版 `llama-quantize`）。`--moe-cache-mib`、`--spec-type draft-mtp`、`-cmoe` 这几个参数在不同版本间会变；换 commit 编译前先用 `llama-server --help` 核对。

## 两步跑通

假设 `llama-server.exe` 已在 `PATH`，且已备好 Q4_K_M 模型和 MTP 草稿头。下面三档是同一个模型、同一张卡，区别只在重压了什么。

```powershell
# 第一档——本仓库背书的基准。官方 Q4_K_M 原样，不重写任何张量。
.\scripts\serve-q4.ps1 -Profile lossless

# 第二档——24.3 tok/s。密集张量压到 q5_0/q5_1，120 个专家张量逐字节不动。
# 代价是 1.5% 困惑度（同一语料 6.7609 → 6.8596），以及几分钟 CPU 时间。
python .\scripts\requant_dense.py Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4DENSE5.gguf
.\scripts\serve-q4.ps1 -Profile fast-decode -Model Qwen3.6-35B-A3B-Q4DENSE5.gguf

# 第三档（可选）——专家 q2_K 版本。24.9 tok/s，但 PPL +19.5%，所以它不是基准。
.\scripts\quantize_mix.ps1 -InputModel Qwen3.6-35B-A3B-Q4_K_M.gguf -Preset mix2
.\scripts\start_qwen_mix.ps1 -Model Qwen3.6-35B-A3B-MIX2.gguf -Draft mtp-Qwen3.6-35B-A3B-Q4_0.gguf -Cache 3840
```

前两档都走 `serve-q4.ps1`，它有三档：`lossless`（缓存 4096、ubatch 256）、`fast-decode`（4864 / 512）、`fast-prefill`（4352 / 2048）。路径不同就覆盖 `-Model`、`-Draft`、`-Exe`；`lossless` 在不传 `-Model` 时会自动切到原版文件。

Windows 默认禁止运行未签名脚本，报 `cannot be loaded because running scripts is disabled` 时，先 `Unblock-File .\scripts\*.ps1`，或者用 `powershell -ExecutionPolicy Bypass -File .\scripts\serve-q4.ps1 -Profile lossless` 调用。

## Qwen4：单 token 更慢，但它能看图

Qwen4-35B-A3B 在这张卡上也能跑，同样是未改动的 Q4_K_M 权重，**解码 15.5-16.0 tok/s**，而且视觉塔能用。

| | Qwen3.6（上文基准） | Qwen4 |
|---|---|---|
| 解码，短上下文 | 22.5 tok/s（8k，带 MTP 草稿头） | 15.75-16.03 tok/s（4k，缓存 4992，ub 128） |
| 解码，32k 上下文 | 未测 | 15.54 tok/s（缓存 4096，ub 1024） |
| 预填充 | 92 tok/s，5,283 token 提示词 | 159 tok/s，900 token 提示词（ub 1024）；ub 128 时 78.5 |
| 视觉 | 需要单独的 `mmproj` 文件，本仓库未附 | 可用：视觉塔放 CPU 时解码 14.5-14.6 tok/s；放 GPU 时图像预填充 47 tok/s |
| 每 token 上传量（同条件实测） | 120 MiB，命中率 77.8% | 27.2 MiB，命中率 95.3% |

去掉草稿头、同一个二进制、同一提示词、同样 4608 MiB 缓存、同样 3 线程时，两个模型是 **16.22 和 15.82 tok/s**，差 2.5%。Qwen4 每 token 走的 PCIe 流量只有 Qwen3.6 的 1/4.4，却还略慢——说明瓶颈不是拷贝，是每 token 320 次专家矩阵乘。完整对照见 `docs/Q36-VS-Q4.md`。

预填充随提示词长度下降：92 和 159 来自不同长度的输入，不能直接对比；解码才是可比项。

Qwen4 比 Qwen3.6 多两个前提：一是必须用 llama.cpp master 编译（`qwen4` 预分词器老版本没有）；二是没有 `shaderFloat16` 的卡（所有 Polaris）必须打 `patches/0002-vulkan-fp32-lightning-indexer.patch`——它把 lightning indexer 挪回 GPU。不打这个补丁，40 层里有 10 层每 token 都在 CPU 上算，解码只有 13.6 tok/s。

```powershell
.\scripts\serve-qwen4.ps1                                # 32k 上下文，缓存 4096，ub 1024：解码 15.54 tok/s，预填充 156 tok/s
.\scripts\serve-qwen4.ps1 -Context 4096 -Cache 4992 -UBatch 128   # 解码 15.75-16.03 tok/s，预填充 78.5 tok/s
.\scripts\serve-qwen4.ps1 -Mmproj mmproj-*.gguf -MmprojOnCpu   # 视觉，解码 14.5-14.6 tok/s
```

完整矩阵、显存边界、视觉两种工作点和困惑度校验：[docs/QWEN4-BASELINE.md](docs/QWEN4-BASELINE.md)。

---

## 为什么要有 Ember

Polaris（GCN 第四代）没有 ROCm 支持，也没有 INT8 点积指令。现有教程基本只有两种结论：要么显存装得下整个模型，要么放弃。

| 硬件 | 配置 | 解码速度 |
|---|---|---|
| Radeon Pro 580 8 GB（Polaris） | Q4_K_M，`ncmoe 35`，Metal | 9.83 tok/s |
| RX 480 4 GB | Q4_K_M，`ncmoe 48` | 3.41 tok/s |
| RX 7800 XT 16 GB（RDNA3，576 GB/s） | Q4_K_M，整层卸载 | ~13 tok/s |
| **RX 590 GME 8 GB（本仓库）** | **Q4_K_M + 4096 MB 专家缓存 + MTP** | **22.5 tok/s** |
> 第三方数据来自 [ToshLLM](https://toshllm.com/es/benchmarks/model/qwen3-coder-30b-a3b) 和 [RunLLMLocal](https://runllmlocal.com/model/qwen3-30b-a3b/) 的社区提交，跑的是 Qwen3-Coder-30B-A3B（128 专家），提示与引擎都不同，只能作量级参考，不是受控对比。只有 RX 590 那一行是本机实测。

RX 7800 XT 的显存带宽是 RX 590 的 2.25 倍，速度却只有一半——因为它卸载的是整个 transformer 层，而我们卸载的是单个专家。这是 Ember 唯一的主题：**在小显存卡上，怎么切模型比卡有多快更重要。**

---

## 实测结果

同一台机器、同一提示（5283 token 中文）、`temp 0`、`seed 42`、`n_predict 96`、每次关闭前缀缓存。模型 Qwen3.6-35B-A3B。

| 版本 | 专家精度 | 文件大小 | BPW | 解码 | 预填充 |
|---|---|---|---|---|---|
| 官方 Q4_K_M | q4_K | 19.13 GB | 4.74 | 21.94 | 69.4 |
| MIX3 | q3_K | 14.25 GB | 3.53 | 22.94 | 69.8 |
| **MIX2** | **q2_K** | **11.21 GB** | **2.78** | **24.87** | **80.5** |

调优前的基线是 18.63 tok/s，全套工作净提升 **+33.5%**。

### Q4 那一组是单独测的

换了协议：`eval_zh.txt`（1144 个提示 token，生成 200），`temp 0`，MTP 草稿 q4_0，`-fa on`，`-ctk/-ctv q4_0`，8K 上下文。只有缓存和 ubatch 在变，所以这几行之间可以横比，但**不能**和上面 5283 token 那张表混比。

| 版本 | 缓存 | ubatch | 解码 | 预填充 | PPL |
|---|---|---|---|---|---|
| Q4_K_M 原样 | 4096 | 512 | 22.18 | 164 | 6.7609 ± 0.544 |
| **Q4_K_M 原样** | **4096** | **256** | **22.50 / 22.59** | 92 | 同一个文件 |
| Q4DENSE5（密集 → q5_0/q5_1） | 4864 | 512 | **24.29** | 121 | 6.8596 ± 0.551 |
| Q6DENSE（密集 → q6_K） | 4096 | 512 | 20.36 | — | 未测 |

前两行是同一个文件：**ubatch 512→256 白捡 +1.6%**，代价是预填充变慢。第三行就是那个 +15%，用 1.5% 困惑度换来的。第四行是反例，解释了下面那节的全部内容。

原版模型的缓存 4096 MB 是硬顶：4608 在 `-ub 512`、`-ub 256`、`-c 4096` 三种方式下全部分配失败（失败在 763 MB 那次）。Q4DENSE5 能上 4864，只是因为它小了 0.63 GiB。

---

## 真正起作用的只有三件事

### 1. 专家级卸载，不是整层卸载

`-cmoe` 把所有专家张量留在内存，只把当前激活的专家按需搬进显存，并用固定大小的池（`--moe-cache-mib`）缓存。35B-A3B 每个 token 只碰约 3B 参数，所以 PCIe 流量远小于整层卸载。

上限不是这张卡的属性，它跟着文件走。本机实测：**原版 Q4_K_M 是 4096 MB**（4608 分配失败）、**Q4DENSE5 是 4864 MB**、**MIX2 是 3840 MB**（4352 更慢，4608 显存不足）。早先文章里那个 3840 来自一次早于 ubatch 256 和密集重压的扫描；任何单个数字都只属于"某个文件 + 某个 ubatch"，不属于 Polaris 这个型号。

### 2. 把 `token_embd` 挪出显存

token embedding 矩阵在解码阶段只做单行查表，却整块常驻显存。`-ot 'token_embd\.weight=CPU'` 把它挪走几乎零代价，省出约 180 MB，够多顶一档缓存——发现它的那一轮实测 +1.8%（3584 → 3840 MB；后来的扫描在 ubatch 256 下到了 4096）。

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

## 密集张量为什么必须留在 Q8_0

显存吃紧时最直觉的动作是压那 1.9 GiB 非专家权重：官方 Q4_K_M 在这是 Q8_0，而所有公开配方在这几处用 Q6_K。能省 432 MiB，又是每 token 最大的一笔读取，看着像白捡。

不是。Vulkan 后端每次启动都会打印设备能力：

```
fp16: 0 | bf16: 0 | fp4: 0 | int dot: 0 | matrix cores: none
```

Polaris 在 AMD 专有驱动下**既没有整数点积，也没有 fp16 运算**——没有 DP4A 通路，也没有两倍速的半精度通路。所有量化矩阵乘只能走"fp32 反量化 + fp32 FMA"，于是密集路径是**反量化 ALU 受限，而不是带宽受限**。同协议、同缓存实测：

| 密集格式 | bpw | 体积 | 反量化成本 | 解码 |
|---|---|---|---|---|
| Q8_0（原版） | 8.5 | 1.9 GiB | 每个权重一次乘法，不用拆位 | **22.18** |
| Q5_1 / Q5_0 | 6.0 / 5.5 | 1.27 GiB | 拆半字节 + min | 同命中率下 22.51 |
| Q6_K | 6.56 | 1.47 GiB | 256 权重超块里拆 6 bit | **20.36** |
| Q4_0 | 4.5 | 1.03 GiB | 拆半字节 | PPL 7.375，弃用 |

**Q8_0 是这张卡上最快的密集格式，尽管它体积最大**，因为它的反量化只有一次乘法。Q6_K 省了 432 MiB，慢了 8.2%。

这也解释了 Q4DENSE5 那 +15% 并不来自格式本身：同命中率下它只值 +0.7 ms/token。红利全在它省出的 0.63 GiB 换成了缓存槽位，命中率 81.8% → 84.9%，上传 91 → 76 MiB/token。

想自己造 DENSE5：`scripts/requant_dense.py` 流式重写 GGUF，120 个专家张量逐字节拷贝，只重压密集张量。`scripts/dense-q6k.types.txt` 用官方 `llama-quantize --tensor-type-file` 做同一件事——之所以可行，是因为 `llama-quant.cpp` 里 `bool quantize = cur_type != new_type;`，类型相同就按行拷原样，专家不会被 dequant/requant 往返一遍。Q6_K 那份只作为实测反例留在仓库里。

---

## 精度与速度的取舍

在这张卡上"越小越快"并不成立——模型越小能塞进专家缓存的专家越多，但位宽降低也会拖低投机解码的接受率（实测：MIX2 为 0.737，全部专家在远端时为 0.551）。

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
| **官方 Q4_K_M（基准）** | **19.13 GB** | ~2.5 GB | **最低 24 GB，32 GB 舒适** |
| Q4DENSE5 | 18.5 GB | ~2.5 GB | 最低 24 GB，32 GB 舒适 |
| MIX3 | 14.25 GB | ~2.5 GB | 最低 20 GB，24 GB 舒适 |
| MIX2（可选） | 11.21 GB | ~2.5 GB | 16 GB 能跑，24 GB 舒适 |

从 64 GB 降到 32 GB 不会改变 tok/s：专家缓存在显存里，权重是顺序读取的。多出来的内存买到的只是"同时留几个量化版本不重复读盘"和一并发浏览器/IDE 的余量。

这里用 64 GB 只是工作站本来就这样。**一台 16 GB 的机器跑 MIX2 + 3840 MB 缓存，按内存账目推算速度不变**，只要不同时跑别的吃内存的东西；Q4 基准档要 24 GB，因为文件本身就 19 GB。这一条是算出来的，没有在 16 GB 机器上实测。

---

## 快速开始

### 先拿到模型

本仓库不分发权重。你需要一份同布局的 Qwen3.6-35B-A3B GGUF（40 层、256 专家、top-8、张量名为 `ffn_{gate,up,down}_exps`），以及配套的 MTP 草稿头。动手前先用 [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md) 里的清单核对张量名：名字不一样的话方法照样成立，但每个正则都要重新推。同一套做法在 Qwen3-30B-A3B 和 Qwen3-Coder-30B-A3B 上也能用，这两个镜像更多。

```powershell
# 1. 编译带 Vulkan 的 llama.cpp（Polaris 有几个坑，见 docs/BUILD.md）
# 2. 准备基础模型
#    Qwen3.6-35B-A3B-Q4_K_M.gguf   （约 19 GB）
#    mtp-Qwen3.6-35B-A3B-Q4_0.gguf （草稿头，约 1 GB）
# 3. 原样跑——这就是基准，4096 缓存下 22.5 tok/s
.\scripts\serve-q4.ps1 -Profile lossless

# 4. 可选：只重压密集张量，然后跑 24.3 tok/s 那一档
python .\scripts\requant_dense.py path\to\Q4_K_M.gguf path\to\Q4DENSE5.gguf
.\scripts\serve-q4.ps1 -Profile fast-decode -Model path\to\Q4DENSE5.gguf
```

服务监听 `127.0.0.1:8080`，提供 OpenAI 兼容接口。

测自己的卡：

```powershell
.\scripts\probe.ps1 -Model path\to\Qwen3.6-35B-A3B-Q4_K_M.gguf -Draft path\to\mtp.gguf -Cache 4096 -Tag baseline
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
| 密集张量压到 Q6_K（`--tensor-type-file`，专家字节级拷贝） | 20.36 对 22.18，为 432 MiB 掉 8.2% |
| 密集张量压到 Q4_0 | 18.24 GB，PPL 7.375 对 6.761，质量不可接受 |
| 改 Q4_K shader：把激活值加载提到行循环外 | 24.31 对 24.29，噪声内，编译器本来就做了公共子表达式 |
| 标准量化的行并行度 2 → 4 | `vk::Queue::submit: ErrorDeviceLost`，已回滚 |
| MTP 草稿压到 Q2_K / Q3_K_M | 861 / 1000 MiB 对 1011，体积在 24.8 万词表嵌入上，省下来不值当 |
| Q4 上 `--moe-cache-cpu-share 0.25 / 0.5` | 18.98 / 20.94 对 21.07 |
| 静态热专家 pinning（用真实 trace 离线回放） | 事后最优的静态 top-1811 也只到 80.7%，在线是 75.4%，上限只有 1 个点，不值得重编译 |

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

约 25 ms 与专家缓存无关。这就是为什么继续缩小模型收益迅速衰减。

也正因为如此，这里不给出"30 tok/s 是软件天花板"这种结论。实测到的只是更窄的一件事：本仓库试过的三处引擎级改动——Q4_K matvec 里把激活值加载提到行循环外、调行并行度、去 barrier——要么落在噪声带内，要么直接把驱动打崩。**在这套栈上，显眼的软件杠杆已经用尽；这不等于证明别的路线也走不通。** 一个带整数点积的后端、换一套 attention kernel、或者靠更小的密集占用换来更大的缓存，都可能把这个数字推上去。

---

## 目录结构

```
docs/
  HARDWARE.md          机器完整配置，以及每个部件为什么重要
  RESULTS.md           全部实测矩阵
  QWEN4-BASELINE.md    Qwen4 矩阵、视觉工作点与 indexer 补丁
  MAIN-RESULTS.md      三项交付与对应数字，一页看完
  Q36-VS-Q4.md         同一二进制下 Qwen3.6 与 Qwen4：解码、缓存计数、路由
  QUANT-RECIPE.md      MIX2 / MIX3 的生成方法，含两个坑
  Q4DENSE5-recipe.md   只压密集张量的做法，单独成篇
  BUILD.md             Windows + Polaris 上编译 llama.cpp Vulkan
  WHY-NOT-STRATA.md    为什么更深的内存分层在这里无效
scripts/
  quantize_mix.ps1     生成混合精度 GGUF
  requant_dense.py     只重压密集张量，专家逐字节拷贝
  dense-q6k.types.txt  生成 Q6_K 反例用的 --tensor-type-file
  start_qwen_mix.ps1   调优后的启动器
  serve-q4.ps1         Q4 启动器，三档（fast-decode / fast-prefill / lossless）
  serve-qwen4.ps1      Qwen4 启动器
  bench-qwen4.ps1      Qwen4 基准测试，文本与图像
  probe.ps1            单配置基准测试
  probe_trace.ps1      带缓存 trace 采集与缓存容量映射的基准测试
  gguf_probe.py        读 GGUF 头：专家数、路由张量、各层类型
  moe_trace_compare.py 从缓存 trace 算集中度与 LRU 命中率
patches/
  0001-repack-q2K-enable-avx2.patch
benchmarks/
  README.md            测量协议
  corpus/ppl_mix.txt   Q4 全部困惑度实验用的第二份语料
  traces/*.mct         路由 trace，两模型各 200 token，缓存 4608
```

---

## 换模型时什么能带过去

Qwen3.6-35B-A3B 是 Ember 的起点；Qwen4 已经测完，写在上面的章节里，是本仓库的第二项交付。
新模型从这套测量协议起步、而不是从参数起步，是 Qwen4 只花一个下午的原因。

原样带过去的三条：

- **专家级卸载 + 固定显存缓存。** 命中率决定解码速度，其余都是细节。先把缓存预算定下来，再动别的。
- **先测投机接受率。** 单步耗时和接受长度是相乘关系，一个变好一个变坏时很容易看反。
- **`int dot: 0` / `fp16: 0` 这个约束。** 任何量化选择都必须用 tok/s 验证，不能看体积。这张卡上"更小"经常等于"更慢"，上面密集张量那一节就是证据。

必须重新推导的：预分词器（要新版 llama.cpp）、张量清单和量化配方里的每一条正则、缓存上限（它是文件大小和 KV 形状的函数，不是常数）、每个专家槽位的字节数，以及一处引擎假设——lightning indexer 对 fp16 的硬性要求，`patches/0002` 把它去掉了。

---

## 局限

- **单机、单模型。** 所有调参数字来自一台 RX 590 GME。方法（专家级卸载 + 专家自定量化 + MTP）应当能迁移到其他 Polaris 卡和其他 MoE 模型，但具体的缓存上限（原版 Q4_K_M 4096 MB、密集重压版 4864 MB）不能照搬。
- **质量只有一个困惑度数字。** 没跑 MMLU，没跑代码题，也没做人工对比。单篇中文语料的困惑度只能说明 MIX2 离原版比 MIX3 更远，回答不了"它会不会在你的具体任务上出错"。
- **只有 Windows。** 脚本是 PowerShell。llama.cpp 的参数在 Linux 上完全一样，只有启动器需要移植。
- **Qwen3.6-35B-A3B 是特定的社区模型。** 量化配方里的张量名（`ffn_*_exps.weight`）对应它的 GGUF 结构，其他架构需要调整匹配规则。

---

## 许可

MIT，见 [LICENSE](LICENSE)。

基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）。Vulkan 后端用 MSVC 14.44 + Vulkan SDK 从源码编译。
