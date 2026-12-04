# Q4DENSE5 — 密集张量重压版（对照用）

这是 RX 590 8GB 上跑 Qwen3.6-35B-A3B 时做的"只压密集张量"实验产物，留作对照，
不是推荐发布版：推荐的是原样 Q4_K_M（`serve-q4.ps1 -Profile lossless`）。Q6DENSE 实测更慢，已弃，见文末。

## 做法

专家张量（`ffn_*_exps`，120 个，17,280 MiB）**逐字节原样拷贝**，一个都没重压。
只把 251 个非专家张量从 Q8_0 重压：

| 张量 | 数量 | Q8_0 → | 说明 |
|---|---|---|---|
| `attn_qkv` / `attn_q` / `attn_k` / `attn_v` | 60 | Q5_0 | 5.5 bpw |
| `attn_gate` / `ssm_out` / `ffn_*_shexp` | 130 | Q5_0 | 5.5 bpw |
| `output.weight` / `attn_output` | 11 | Q5_1 | 6.0 bpw |

结果 19,580.6 MiB → **18,942 MiB（18.50 GiB）**，省 0.63 GiB。

工具：`scripts/requant_dense.py`（自写，流式）。之所以没用 `llama-quantize`：
gguf-py 的 numpy 后端没有 K-quant 量化器，只能出 Q5_0/Q5_1 这种非 K-quant 格式。

## 实测（eval_zh 1144 prompt tok，生成 200，temperature 0，MTP draft Q4_0，-fa on，KV q4_0）

| 配置 | tok/s |
|---|---|
| 原版 Q4_K_M，cache 4096 / ub 512 | 22.18 |
| Q4DENSE5，cache 4864 / ub 512 | **24.29 / 24.31 / 24.41** |

命中率 81.8% → 84.9%，每 token 上传 91 → 76 MiB。

## 质量代价

PPL（`ppl_mix.txt`，ctx 512，3 chunks，1,835 tok）：

| 密集张量 | 体积 | PPL |
|---|---|---|
| Q8_0（原版） | 19.13 GB | 6.7609 ± 0.544 |
| Q5_0 / Q5_1 | 18.50 GB | 6.8596 ± 0.551 |
| Q4_0（`Q4DENSE4`，已弃） | 18.24 GB | 7.3750 ± 0.596 |

Q5_0 是 +1.5%（一倍标准误内），Q4_0 是 +9.1%（1.7 倍标准误外，弃用）。

## 复现

```
python scripts/requant_dense.py Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4DENSE5.gguf
```

默认参数即 `--q5 Q5_0 --q6 Q5_0 --lmhead Q5_1`，约 3 分钟，需要
`PYTHONPATH=<llama.cpp>/gguf-py`。

## 更好的替代：没有

试过 `Q6DENSE`（同样只重压密集，给 Q6_K，用官方 `llama-quantize` + 类型表，省 432 MiB），
**实测 20.36 tok/s，比原版 22.18 慢 8.2%**，已弃。

原因是这块卡在 AMD 专有驱动下 `int dot: 0`、`fp16: 0`，所有量化 matvec 都走
"fp32 反量化 + fp32 FMA"，密集路径是**反量化 ALU 受限**而不是带宽受限。Q8_0 的反量化
最便宜（一次乘法，无需拆位），所以它虽然是最大的密集格式，反而是最快的。位宽压得越低、
拆位越贵、越慢。**密集张量在当前硬件上已经没有更优格式了。**

Q4DENSE5 那 +2.1 tok/s 的红利，来自它省出的 0.63 GiB 显存换成了缓存槽位，不是来自格式本身。

