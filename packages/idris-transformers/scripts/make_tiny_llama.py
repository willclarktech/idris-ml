"""Write a tiny random Llama checkpoint in Hugging Face layout.

`config.json` and an F32 `model.safetensors` with the parameter names
`Transformers.Llama.fromPretrained` loads, at a few thousand parameters
instead of 1.2 billion, so the decode runs end to end on a small CPU.
The weights are seeded, so every run writes the same bytes. It needs
only the standard library.

    python3 make_tiny_llama.py <output-directory>
"""

import argparse
import json
import random
import struct
from pathlib import Path

CONFIG: dict[str, object] = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "max_position_embeddings": 512,
    "rope_theta": 500000.0,
    "rms_norm_eps": 1e-5,
    "tie_word_embeddings": True,
}

SEED = 0
INIT_STD = 0.02


def parameter_shapes(config: dict[str, object]) -> dict[str, list[int]]:
    def size(key: str) -> int:
        value = config[key]
        assert isinstance(value, int)
        return value

    hidden = size("hidden_size")
    q_out = size("num_attention_heads") * size("head_dim")
    kv_out = size("num_key_value_heads") * size("head_dim")
    intermediate = size("intermediate_size")
    shapes = {"model.embed_tokens.weight": [size("vocab_size"), hidden]}
    for layer in range(size("num_hidden_layers")):
        prefix = f"model.layers.{layer}"
        shapes |= {
            f"{prefix}.input_layernorm.weight": [hidden],
            f"{prefix}.self_attn.q_proj.weight": [q_out, hidden],
            f"{prefix}.self_attn.k_proj.weight": [kv_out, hidden],
            f"{prefix}.self_attn.v_proj.weight": [kv_out, hidden],
            f"{prefix}.self_attn.o_proj.weight": [hidden, q_out],
            f"{prefix}.post_attention_layernorm.weight": [hidden],
            f"{prefix}.mlp.gate_proj.weight": [intermediate, hidden],
            f"{prefix}.mlp.up_proj.weight": [intermediate, hidden],
            f"{prefix}.mlp.down_proj.weight": [hidden, intermediate],
        }
    shapes["model.norm.weight"] = [hidden]
    return shapes


def element_count(shape: list[int]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def safetensors_bytes(shapes: dict[str, list[int]], seed: int) -> bytes:
    generator = random.Random(seed)
    header: dict[str, object] = {}
    payload = bytearray()
    for name, shape in shapes.items():
        count = element_count(shape)
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            values = [1.0] * count
        else:
            values = [generator.gauss(0.0, INIT_STD) for _ in range(count)]
        start = len(payload)
        payload += struct.pack(f"<{count}f", *values)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}
    header_json = json.dumps(header, separators=(",", ":")).encode()
    header_json += b" " * (-len(header_json) % 8)
    return struct.pack("<Q", len(header_json)) + header_json + bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a tiny random Llama checkpoint.")
    parser.add_argument(
        "output", type=Path, help="directory to write config.json and model.safetensors into"
    )
    args = parser.parse_args()
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.safetensors").write_bytes(safetensors_bytes(parameter_shapes(CONFIG), SEED))
    (output / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")


if __name__ == "__main__":
    main()
