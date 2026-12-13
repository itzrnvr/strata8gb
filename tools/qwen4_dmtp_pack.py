#!/usr/bin/env python3
"""Convert the official Piggy12 Qwen4 DMTP checkpoint to a Q4-only DF2P pack."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from qwen4_dflash2_pack import SafeTensors, expected_tensors, write_pack

SOURCE = "Piggy12/Qwen4-35B-A3B-dmtp@dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe"
TARGET = "qwen4-35b-a3b-dmtp"

MODEL_FIELDS = {
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "intermediate_size": 512,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10_000_000,
    "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
}
DRAFT_FIELDS = {
    "block_size": 8,
    "swa_window_size": 2048,
    "full_attention_layer_ids": [4],
    "target_layer_ids": [0, 10, 20, 30, 39],
    "target_hidden_source": "post_next_hc_mix",
    "mask_token_id": 248280,
    "mask_mode": "consecutive",
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "selector_rank": 256,
    "selector_top_k": 16,
    "use_hc": True,
    "hc_count": 4,
    "hc_lowrank": 256,
    "hc_method": "gated_residual_simple",
    "hc_final_method": "gated_residual_simple",
    "hc_per_branch_norm": True,
    "zero_centered_gamma": {
        "block_norms": True,
        "hidden_norm": True,
        "pre_fc_norm": True,
        "hc_norm": True,
    },
    "use_attn_output_gate": True,
    "use_mrope": True,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
    "partial_rotary_factor": 0.25,
    "clip_mlp_output": 1000.0,
    "mtp_prefix": True,
    "mtp_t1_fusion": False,
    "mtp_t1_residual": True,
    "mtp_t1_residual_rank": 256,
    "mtp_t1_residual_eps": 1e-6,
    "mtp_t1_residual_norm_zero_centered_gamma": False,
    "mtp_injection_mode": "frozen_t1_lowrank_rmsnorm",
    "known_prefix_tokens": 2,
    "mtp_t1_input_slot": 1,
    "scored_query_slots": [1, 2, 3, 4, 5, 6],
}


def validate_config(config):
    for scope, values, expected in (
        ("config", config, MODEL_FIELDS),
        ("dflash_config", config.get("dflash_config", {}), DRAFT_FIELDS),
    ):
        for key, want in expected.items():
            if values.get(key) != want:
                raise ValueError(f"{scope}.{key} must be {want!r}, got {values.get(key)!r}")


def tensor_schema(config):
    tensors = expected_tensors(config)
    del tensors["norm.weight"]
    tensors["mtp_prefix_conditioner.down_proj.weight"] = ("q4_0", [256, 2048])
    tensors["mtp_prefix_conditioner.proj.weight"] = ("q4_0", [2048, 256])
    tensors["mtp_prefix_conditioner.norm.weight"] = ("f32", [2048])

    def add_hc(prefix, branches):
        tensors[prefix + ".hc_norm.weight"] = ("f32", [8192])
        tensors[prefix + ".input_mix_weight_down.weight"] = ("q4_0", [256, 8192])
        tensors[prefix + ".input_mix_weight_up.weight"] = ("q4_0", [8192, 256])
        if branches:
            tensors[prefix + ".block_inject_weight.weight"] = ("q4_0", [4, 8192])

    add_hc("hc_mixer", False)
    for layer in range(5):
        prefix = f"layers.{layer}."
        del tensors[prefix + "input_layernorm.weight"]
        del tensors[prefix + "post_attention_layernorm.weight"]
        add_hc(prefix + "attn_hc", True)
        add_hc(prefix + "mlp_hc", True)
        tensors[prefix + "self_attn.output_gate_proj.weight"] = ("q4_0", [4096, 2048])
    return tensors


def pack(weights, config_path, output):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    schema = tensor_schema(config)
    weights = SafeTensors(weights)
    if set(weights.header) != set(schema):
        missing = sorted(set(schema) - set(weights.header))
        extra = sorted(set(weights.header) - set(schema))
        raise ValueError(f"DMTP tensor set mismatch. Missing {missing}; unexpected {extra}")
    for name, (_, shape) in schema.items():
        entry = weights.header[name]
        if entry["dtype"] != "BF16" or entry["shape"] != shape:
            raise ValueError(f"{name} must be BF16 with shape {shape}")
    metadata = {
        "target": TARGET,
        "source": SOURCE,
        "hidden": 2048,
        "layers": 5,
        "heads": 16,
        "kv_heads": 2,
        "head_dim": 256,
        "inter": 512,
        "window": 2048,
        "full_attention_layers": "4",
        "rope_theta": 10_000_000,
        "eps": 1e-6,
        "block": 8,
        "conv_group": 16,
        "conv_kernel": 2,
        "mask_token": 248280,
        "rank": 256,
        "top_k": 16,
        "vocab": 248320,
        "taps": "0,10,20,30,39",
        "config_json": json.dumps(config, sort_keys=True, separators=(",", ":")),
    }
    if output.resolve() in {Path(weights.path).resolve(), config_path.resolve()}:
        raise ValueError("Output must differ from the two inputs")
    with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        size = write_pack(weights, metadata, schema, temporary, say=lambda _: None)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output}: {len(schema)} tensors, {size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.weights, args.config, args.output)
