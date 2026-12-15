"""Check the packed DMTP T1 conditioner on a saved or seeded predictive row."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct

import numpy as np

from qwen4_dflash2_pack import dequant_q4_0
from qwen4_dmtp_pack import TARGET, validate_config


def tensors(image):
    magic, version, length = struct.unpack_from("<4sII", image)
    if magic != b"DF2P" or version != 1 or length > len(image) - 12:
        raise ValueError("Invalid DF2P header")
    base = 12 + length
    config = {}
    entries = {}
    for line in image[12:base].decode().strip().splitlines():
        fields = line.split()
        if fields[0] == "cfg":
            config[fields[1]] = fields[2]
        elif fields[0] == "t":
            _, name, dtype, rows, cols, offset, size = fields
            entries[name] = dtype, int(rows), int(cols), base + int(offset), int(size)
    if config["target"] != TARGET:
        raise ValueError("Expected the Qwen4 DMTP checkpoint")
    validate_config(json.loads(config["config_json"]))
    result = []
    for key, kind, shape in [
        ("norm", "f32", (2048, 1)),
        ("down_proj", "q4_0", (256, 2048)),
        ("proj", "q4_0", (2048, 256)),
    ]:
        dtype, rows, cols, start, size = entries[f"mtp_prefix_conditioner.{key}.weight"]
        expected = rows * cols * 4 if kind == "f32" else rows * (cols // 32) * 18
        if (rows, cols) != shape or dtype != kind or size != expected or start + size > len(image):
            raise ValueError(f"Invalid {key} tensor")
        result.append(image[start:start + size])
    return result


def packed_matvec(data, x):
    # Accumulate each block before applying its signed fp16 scale.
    blocks = np.frombuffer(data, np.uint8).reshape(-1, len(x) // 32, 18)
    scales = blocks[:, :, :2].copy().view("<f2").reshape(blocks.shape[:2])
    pairs = blocks[:, :, 2:]
    low = (pairs & 15).astype(np.float32) - 8
    high = (pairs >> 4).astype(np.float32) - 8
    lanes = x.reshape(-1, 32)
    sums = np.einsum("rbi,bi->rb", low, lanes[:, :16])
    sums += np.einsum("rbi,bi->rb", high, lanes[:, 16:])
    return np.sum(sums * scales, axis=1)


def check(pack, fixture, output):
    with pack.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as image:
        digest = hashlib.sha256(image).hexdigest()
        norm, down, proj = tensors(image)
    if fixture and fixture.suffix == ".bin":
        rows = np.fromfile(fixture, dtype="<f4").reshape(9, 2048)
        hidden, embeddings = rows[0], rows[1:]
    elif fixture:
        with np.load(fixture, allow_pickle=False) as data:
            hidden, embeddings = data["hidden"], data["embeddings"]
    else:
        rng = np.random.default_rng(42)
        hidden = rng.standard_normal(2048, dtype=np.float32)
        embeddings = rng.standard_normal((8, 2048), dtype=np.float32)
    if hidden.shape != (2048,) or embeddings.shape != (8, 2048):
        raise ValueError("Expected one H-wide predictive row and eight embedding rows")
    if not np.isfinite(hidden).all() or not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite native state")
    normalized = hidden / np.sqrt(np.mean(hidden**2) + 1e-6) * np.frombuffer(norm, "<f4")
    actual = embeddings.copy()
    actual[1] += packed_matvec(proj, packed_matvec(down, normalized))
    reference = embeddings.copy()
    reference[1] += dequant_q4_0(proj, 2048, 256) @ (dequant_q4_0(down, 256, 2048) @ normalized)
    np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=2e-5)
    np.testing.assert_array_equal(actual[[0, 2, 3, 4, 5, 6, 7]], embeddings[[0, 2, 3, 4, 5, 6, 7]])
    metadata = dict(pack_sha256=digest, input=str(fixture or "synthetic normal seed 42"),
                    max_abs_error=float(np.max(np.abs(actual - reference))),
                    backend="numpy CPU", numpy_version=np.__version__, epsilon=1e-6)
    with output.open("xb") as handle:
        np.savez_compressed(handle, metadata=json.dumps(metadata), hidden=hidden,
                            embeddings=embeddings, conditioned=actual, reference=reference)
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    check(args.pack, args.fixture, args.output)
