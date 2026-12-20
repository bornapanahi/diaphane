"""Export a Hugging Face Llama-style model to Diaphane's .bin format.

Usage:
    python tools/export_model.py nickypro/tinyllama-15M models/stories15M.bin

The first argument is a Hugging Face model name or a local folder.
The file layout is described at the top of src/model.cpp.
"""

import argparse
import struct

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def rope_theta(config):
    # Newer transformers versions keep RoPE settings in a dict.
    params = getattr(config, "rope_parameters", None) or {}
    return float(params.get("rope_theta", getattr(config, "rope_theta", 10000.0)))


def write_tensor(f, tensor):
    # float32, row after row: exactly what the C++ code reads.
    f.write(tensor.detach().to(torch.float32).cpu().numpy().astype("<f4").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="Hugging Face model name or folder")
    parser.add_argument("out", help="output .bin file")
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    c = model.config
    if c.model_type != "llama":
        raise SystemExit(f"only Llama-style models are supported, got {c.model_type}")

    n_kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    sd = model.state_dict()
    shared = bool(getattr(c, "tie_word_embeddings", False))

    with open(args.out, "wb") as f:
        f.write(b"DIAP")
        f.write(struct.pack("<i", 1))  # format version
        f.write(struct.pack(
            "<7i", c.hidden_size, c.intermediate_size, c.num_hidden_layers,
            c.num_attention_heads, n_kv_heads, c.vocab_size,
            c.max_position_embeddings))
        f.write(struct.pack("<2f", c.rms_norm_eps, rope_theta(c)))
        f.write(struct.pack("<i", 1 if shared else 0))

        write_tensor(f, sd["model.embed_tokens.weight"])
        for i in range(c.num_hidden_layers):
            p = f"model.layers.{i}."
            for name in ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                         "self_attn.v_proj", "self_attn.o_proj",
                         "post_attention_layernorm", "mlp.gate_proj",
                         "mlp.up_proj", "mlp.down_proj"]:
                write_tensor(f, sd[p + name + ".weight"])
        write_tensor(f, sd["model.norm.weight"])
        if not shared:
            write_tensor(f, sd["lm_head.weight"])

    n_params = sum(t.numel() for t in model.parameters())
    print(f"wrote {args.out}: {n_params / 1e6:.1f}M parameters, "
          f"dim={c.hidden_size}, layers={c.num_hidden_layers}, "
          f"heads={c.num_attention_heads}, vocab={c.vocab_size}")


if __name__ == "__main__":
    main()
