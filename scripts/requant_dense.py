"""Requantize only the dense q8_0 tensors of a GGUF, leaving every other tensor byte-exact.

The MoE experts carry ~17 GiB and are already Q4_K; the dense attention/SSM/output
tensors carry ~1.9 GiB at Q8_0 and are read in full on every decode step, so they
dominate VRAM traffic. Dropping them to Q5_K / Q6_K cuts that traffic almost in half
without touching a single expert weight.

usage: requant_dense.py <in.gguf> <out.gguf> [--q5 Q5_K] [--lmhead Q6_K]
"""
import argparse
import sys
import time

import numpy as np

import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT

# tensors that are always active on every token (dense paths)
DENSE_PATTERNS = (
    "attn_qkv.weight",
    "attn_gate.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ssm_out.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
)


def target_for(name: str, q5: QT, q6: QT, lmhead: QT):
    if name.endswith("output.weight"):
        return lmhead
    for pat in DENSE_PATTERNS:
        if name.endswith(pat):
            # attn_k / attn_v are tiny, keep them at the higher precision
            if name.endswith(("attn_k.weight", "attn_v.weight")):
                return q6
            return q5
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    # gguf-py only ships the legacy 32-block quantizers; Q5_0 (5.5 bpw) is still
    # above the Q4_K (4.5 bpw) that a stock Q4_K_M uses on these tensors
    ap.add_argument("--q5", default="Q5_0")
    ap.add_argument("--q6", default="Q5_0")
    ap.add_argument("--lmhead", default="Q5_1")
    args = ap.parse_args()

    q5 = QT[args.q5]
    q6 = QT[args.q6]
    lmhead = QT[args.lmhead]

    t0 = time.time()
    reader = GGUFReader(args.src)
    print(f"read {len(reader.tensors)} tensors in {time.time()-t0:.1f}s", flush=True)

    arch = reader.fields["general.architecture"].contents()
    writer = GGUFWriter(args.dst, arch, use_temp_file=False, endianess=reader.endianess)

    # copy every metadata key verbatim; reader types are [TYPE] for scalars and [ARRAY, SUBTYPE] for arrays
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        val = field.contents()
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            if len(val) == 0:
                continue
            writer.add_key_value(name, val, gguf.GGUFValueType.ARRAY, sub_type=field.types[1])
        else:
            writer.add_key_value(name, val, field.types[0])

    saved = 0
    converted = 0
    for i, t in enumerate(reader.tensors):
        target = target_for(t.name, q5, q6, lmhead) if t.tensor_type == QT.Q8_0 else None
        if target is None:
            # pass the original bytes through: quantized tensors already carry their byte shape
            if t.tensor_type in (QT.F32, QT.F16, QT.BF16):
                writer.add_tensor(t.name, t.data)
            else:
                writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue

        flat = np.ascontiguousarray(t.data).reshape(-1)
        f32 = gguf.quants.dequantize(flat, t.tensor_type)
        q = gguf.quants.quantize(f32, target)
        # the writer derives the logical shape from a (rows, bytes_per_row) byte array
        rows = int(np.prod(t.shape[1:])) if len(t.shape) > 1 else 1
        q2d = q.reshape(rows, q.nbytes // rows)
        writer.add_tensor(t.name, q2d, raw_dtype=target)
        saved += flat.nbytes - q.nbytes
        converted += 1
        print(f"[{i+1}/{len(reader.tensors)}] {t.name}: {t.tensor_type.name} -> {target.name} "
              f"{(flat.nbytes-q.nbytes)/1024/1024:.1f} MiB saved  ({time.time()-t0:.0f}s)", flush=True)

    print(f"converted {converted} tensors, {saved/1024/1024/1024:.2f} GiB saved; writing ...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"done in {time.time()-t0:.0f}s -> {args.dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
