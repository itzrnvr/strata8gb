#!/usr/bin/env python3
"""Pack the official Qwen4-35B-A3B DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2,
BF16 safetensors) into the Q4-only runtime pack the Qwen4 engine loads.

    python tools/qwen4_dflash2_pack.py model.safetensors config.json out.pack

Format (little endian, DF2P v1, shared with the Inkling drafter pack so the
existing Q4 tiling / selector kernels keep their layouts):
  "DF2P", u32 version (1), u32 index_len, a text index padded with spaces so the
  data starts on a 4096 multiple, then the tensors, each 256-byte aligned at its
  offset (from the end of the index).
  Index lines: "cfg <key> <value>" and "t <name> <dtype> <rows> <cols> <offset>
  <bytes>", terminated by "end".
  A matrix [out][in] is rows x cols; a vector is rows = length, cols = 1; a
  base_kernel is its leading dims folded into rows (Qwen4: [2, 2, 2048] ->
  rows 4, cols 2048), elements in safetensors row-major order.

Q4-only storage (this is the whole point of this converter; there is no q8_0
or bf16 mode):
  * Every matrix - fc, the selector hidden projection, every layer's
    q/k/v/o/gate/up/down and both conv kernel projections - is ggml Q4_0:
    18 bytes per 32 values, rows of the [out][in] weight one after the other,
    scale (fp16) first in each block, value i in the low nibble of byte i,
    value i + 16 in the high nibble. Quantization is ggml's
    quantize_row_q4_0_ref (d = argmax-magnitude value / -8, q = min(15,
    int(x / d + 8.5))).
  * Both selector codebooks are also Q4_0, in plain row order (NOT tiled):
    row_bytes = (rank / 32) * 18 = 144 bytes a row, which is exactly the
    layout the df2_q4at selector kernel reads.
  * Norms and conv base kernels are f32 (exact widening of the BF16 source).

Config gate: only the official RadixArk/Qwen4-35B-A3B-Dflash2 configuration is
supported (hidden 2048, 5 layers, 16 query / 2 KV heads, head_dim 128,
intermediate 6144, window 2048, block 8, conv group 16 / kernel 2, rank 256,
top_k 16, vocab 248320, mask token 248077, taps [19, 23, 27, 31, 35],
rope_theta 1e7, eps 1e-6). Anything else is rejected with a ValueError naming
the field - a pack the forward kernels cannot run must not be produced
silently. The safetensors tensor set and shapes are likewise checked against
the 81-tensor official list derived from that config.

Resource caps: the safetensors file is memory-mapped and tensors are
quantized one at a time (codebooks in 16384-row chunks), so peak extra memory
stays at one matrix plus one chunk, not the whole checkpoint. Input dtypes
BF16 (the official file), F16 and F32 are widened exactly to f32 before
quantizing; every other dtype is rejected.

Header inspected from the real checkpoint (RadixArk/Qwen4-35B-A3B-Dflash2,
revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8, 395,158,784 BF16 params,
81 tensors): fc.weight [2048, 10240], codebooks [248320, 256],
candidate_selector.hidden_projection.weight [256, 2048], per layer
q_proj [2048, 2048], k_proj/v_proj [256, 2048], o_proj [2048, 2048],
gate/up [6144, 2048], down [2048, 6144], conv kernel_projection [512, 2048],
base_kernel [2, 2, 2048], q_norm/k_norm [128], layernorms [2048].
"""
import json
import struct
import sys

import numpy as np

# The one configuration this converter (and the matching Rust loader in
# src/qwen4_dflash2_pack.rs) supports: the official RadixArk file.
EXPECTED_TOP = {
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "intermediate_size": 6144,
    "sliding_window": 2048,
    "vocab_size": 248320,
    "draft_vocab_size": 248320,
    "rms_norm_eps": 1e-6,
}
EXPECTED_DFLASH = {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248077,
    "selector_rank": 256,
    "selector_top_k": 16,
    "target_layer_ids": [19, 23, 27, 31, 35],
}
EXPECTED_ROPE_THETA = 10000000.0
SOURCE = "RadixArk/Qwen4-35B-A3B-Dflash2 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
CODEBOOK_ROWS_PER_CHUNK = 16384
INDEX_ALIGN = 4096
TENSOR_ALIGN = 256


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors
    package: this runs on the person's PC, where neither is installed).
    The format is a little-endian u64 header length, a JSON header
    {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(
            self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,)
        )

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s (expected BF16, F16 or F32)" % (name, dtype))

    def get_float32_rows(self, name, row0, row1):
        """-> float32 ndarray of rows [row0, row1) of a 2-D tensor, without
        materialising the rest (the codebooks are 248320 x 256)."""
        dtype, shape, data = self.raw(name)
        if len(shape) != 2:
            raise ValueError("%s: expected a 2-D tensor, got shape %s" % (name, shape))
        cols = shape[1]
        if dtype == "BF16":
            seg = data[row0 * cols * 2 : row1 * cols * 2]
            return ((np.frombuffer(seg, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)).reshape(row1 - row0, cols)
        if dtype == "F16":
            seg = data[row0 * cols * 2 : row1 * cols * 2]
            return np.frombuffer(seg, dtype=np.float16).astype(np.float32).reshape(row1 - row0, cols)
        if dtype == "F32":
            seg = data[row0 * cols * 4 : row1 * cols * 4]
            return np.frombuffer(seg, dtype=np.float32).reshape(row1 - row0, cols).copy()
        raise ValueError("%s: unsupported dtype %s (expected BF16, F16 or F32)" % (name, dtype))


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 ggml
    Q4_0 blocks (fp16 d, 16 bytes: value i in the low nibble of byte i, value
    i + 16 in the high nibble). ggml's quantize_row_q4_0_ref: d = (the value
    of largest magnitude) / -8, q = min(15, int(x / d + 8.5)); the scale is
    stored as fp16, q uses the float d."""
    if w.ndim != 2:
        raise ValueError("quant_q4_0 expects a 2-D matrix, got shape %s" % (w.shape,))
    rows, cols = w.shape
    if cols % 32 != 0:
        raise ValueError("quant_q4_0: %d columns is not a multiple of 32" % cols)
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def dequant_q4_0(data, rows, cols):
    """Inverse of quant_q4_0 (for verification): bytes -> float32 [rows, cols]
    with x = (q - 8) * d per block, q read low-nibble-first."""
    if cols % 32 != 0:
        raise ValueError("dequant_q4_0: %d columns is not a multiple of 32" % cols)
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(rows, cols // 32, 18)
    d = blocks[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
    q = np.concatenate([blocks[..., 2:] & 15, blocks[..., 2:] >> 4], axis=-1).astype(np.float32) - 8
    return (q * d[..., None]).reshape(rows, cols)


def _check_config(cfg):
    """Reject any config other than the official Qwen4 DFlash2 one, naming the
    first offending field. Returns the pack cfg dict (short keys)."""
    for scope_name, scope, expected in (
        ("config", cfg, EXPECTED_TOP),
        ("dflash_config", cfg.get("dflash_config"), EXPECTED_DFLASH),
    ):
        if not isinstance(scope, dict):
            raise ValueError("%s is missing (expected the official Qwen4 DFlash2 config)" % scope_name)
        for key, want in expected.items():
            if key == "draft_vocab_size" and key not in scope:
                continue
            got = scope.get(key)
            if got != want:
                raise ValueError(
                    "unsupported %s.%s: got %r, expected %r (only the official "
                    "RadixArk/Qwen4-35B-A3B-Dflash2 configuration is supported)" % (scope_name, key, got, want)
                )
    rope = cfg.get("rope_parameters") or {}
    theta = rope.get("rope_theta", cfg.get("rope_theta"))
    if theta is None or float(theta) != EXPECTED_ROPE_THETA:
        raise ValueError(
            "unsupported rope_theta: got %r, expected %r (only the official "
            "RadixArk/Qwen4-35B-A3B-Dflash2 configuration is supported)" % (theta, EXPECTED_ROPE_THETA)
        )
    if "architectures" in cfg and cfg["architectures"] != ["DFlash2DraftModel"]:
        raise ValueError("unsupported architectures: got %r, expected ['DFlash2DraftModel']" % (cfg["architectures"],))
    if cfg.get("model_type") not in (None, "qwen3"):
        raise ValueError("unsupported model_type: got %r, expected 'qwen3'" % (cfg.get("model_type"),))
    dc = cfg["dflash_config"]
    return {
        "target": "qwen4-35b-a3b-dflash2",
        "hidden": cfg["hidden_size"],
        "layers": cfg["num_hidden_layers"],
        "heads": cfg["num_attention_heads"],
        "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "inter": cfg["intermediate_size"],
        "window": cfg["sliding_window"],
        "rope_theta": int(float(theta)) if float(theta).is_integer() else theta,
        "eps": cfg["rms_norm_eps"],
        "block": dc["block_size"],
        "conv_group": dc["conv_group_size"],
        "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"],
        "rank": dc["selector_rank"],
        "top_k": dc["selector_top_k"],
        "taps": ",".join(str(x) for x in dc["target_layer_ids"]),
        "vocab": cfg["vocab_size"],
        "source": SOURCE.replace(" ", "_"),
    }


def expected_tensors(cfg):
    """{name: (kind, shape)} for the 81 official tensors. kind is "q4_0" for
    every matrix including the codebooks, "f32" for norms/base kernels.
    Shapes are derived from the (already validated) config fields, with the
    conv kernel_projection width 2 * conv_kernel * (hidden / conv_group)
    (= 512 for the official config) and base_kernel at [conv_kernel, 2, hidden]."""
    hidden = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    rank = cfg["dflash_config"]["selector_rank"]
    ntaps = len(cfg["dflash_config"]["target_layer_ids"])
    conv_out = 2 * cfg["dflash_config"]["conv_kernel_size"] * (hidden // cfg["dflash_config"]["conv_group_size"])
    t = {
        "fc.weight": ("q4_0", [hidden, ntaps * hidden]),
        "hidden_norm.weight": ("f32", [hidden]),
        "norm.weight": ("f32", [hidden]),
        "candidate_selector.hidden_projection.weight": ("q4_0", [rank, hidden]),
        "candidate_selector.predecessor_codebook": ("q4_0", [vocab, rank]),
        "candidate_selector.successor_codebook": ("q4_0", [vocab, rank]),
    }
    for layer in range(layers):
        p = "layers.%d." % layer
        t[p + "input_layernorm.weight"] = ("f32", [hidden])
        t[p + "post_attention_layernorm.weight"] = ("f32", [hidden])
        t[p + "self_attn.q_norm.weight"] = ("f32", [head_dim])
        t[p + "self_attn.k_norm.weight"] = ("f32", [head_dim])
        t[p + "self_attn.q_proj.weight"] = ("q4_0", [heads * head_dim, hidden])
        t[p + "self_attn.k_proj.weight"] = ("q4_0", [kv_heads * head_dim, hidden])
        t[p + "self_attn.v_proj.weight"] = ("q4_0", [kv_heads * head_dim, hidden])
        t[p + "self_attn.o_proj.weight"] = ("q4_0", [hidden, heads * head_dim])
        t[p + "mlp.gate_proj.weight"] = ("q4_0", [inter, hidden])
        t[p + "mlp.up_proj.weight"] = ("q4_0", [inter, hidden])
        t[p + "mlp.down_proj.weight"] = ("q4_0", [hidden, inter])
        t[p + "attention_conv.kernel_projection.weight"] = ("q4_0", [conv_out, hidden])
        t[p + "mlp_conv.kernel_projection.weight"] = ("q4_0", [conv_out, hidden])
        t[p + "attention_conv.base_kernel"] = ("f32", [cfg["dflash_config"]["conv_kernel_size"], 2, hidden])
        t[p + "mlp_conv.base_kernel"] = ("f32", [cfg["dflash_config"]["conv_kernel_size"], 2, hidden])
    return t


def _check_tensor_set(f, want):
    have = set(f.header)
    missing = sorted(set(want) - have)
    extra = sorted(have - set(want))
    if missing:
        raise ValueError("checkpoint is missing %d expected tensor(s), first: %s" % (len(missing), missing[0]))
    if extra:
        raise ValueError("checkpoint has %d unexpected tensor(s), first: %s (only the official 81-tensor RadixArk file is supported)" % (len(extra), extra[0]))
    for name, (_kind, shape) in want.items():
        got = list(f.header[name]["shape"])
        if got != list(shape):
            raise ValueError("%s: shape %s, expected %s" % (name, got, list(shape)))


def tensor_bytes(kind, shape):
    """Byte count of one stored tensor."""
    n = 1
    for d in shape:
        n *= d
    if kind == "q4_0":
        if shape[-1] % 32 != 0:
            raise ValueError("q4_0 tensor with shape %s has %d columns, not a multiple of 32" % (shape, shape[-1]))
        return n // 32 * 18
    return n * 4


def pack(st_path, cfg_path, out_path, say=print):
    """Write the Q4-only pack for the checkpoint in `st_path` (+ config.json).
    Returns the number of bytes written."""
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    meta = _check_config(cfg)
    want = expected_tensors(cfg)
    f = SafeTensors(st_path)
    _check_tensor_set(f, want)
    return write_pack(f, meta, want, out_path, say)


def write_pack(f, meta, want, out_path, say=print):
    """Write a validated Q4 drafter tensor set in the shared DF2P container."""
    # Offsets first (256-byte aligned from the end of the padded index), so the
    # header is written before any data and tensors stream in one at a time.
    entries = []  # (name, kind, shape, rows, cols, offset, bytes)
    off = 0
    for name, (kind, shape) in want.items():
        size = tensor_bytes(kind, shape)
        off = (off + TENSOR_ALIGN - 1) & ~(TENSOR_ALIGN - 1)
        folded = list(shape) + [1] * (2 - len(shape)) if len(shape) < 2 else list(shape)
        rows = 1
        for d in folded[:-1]:
            rows *= d
        entries.append((name, kind, shape, rows, folded[-1], off, size))
        off += size
    lines = ["cfg %s %s" % (k, str(v).replace(" ", "_")) for k, v in meta.items()]
    for name, kind, _shape, rows, cols, offset, size in entries:
        lines.append("t %s %s %d %d %d %d" % (name, kind, rows, cols, offset, size))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % INDEX_ALIGN)

    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        assert base % INDEX_ALIGN == 0, base
        for name, kind, shape, _rows, _cols, offset, _size in entries:
            o.seek(base + offset)
            if kind == "f32":
                o.write(np.ascontiguousarray(f.get_float32(name), np.float32).tobytes())
            elif "codebook" in name:
                for r0 in range(0, shape[0], CODEBOOK_ROWS_PER_CHUNK):
                    o.write(quant_q4_0(f.get_float32_rows(name, r0, min(r0 + CODEBOOK_ROWS_PER_CHUNK, shape[0]))))
            else:
                o.write(quant_q4_0(f.get_float32(name)))
        o.seek(base + off)
        o.truncate(base + off)
    say("wrote %s: %d tensors (Q4_0 matrices+codebooks, f32 vectors), %.1f MB" % (out_path, len(entries), (base + off) / 1e6))
    return base + off


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    pack(sys.argv[1], sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    main()
