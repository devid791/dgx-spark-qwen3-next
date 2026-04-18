"""
Inspect safetensors index to classify weights as quantized (4 companion tensors)
or unquantized (1 tensor). Useful for diagnosing NVFP4 / FP8 ModelOpt checkpoints.

Usage:
    python3 safetensors-inspect.py <path-to-checkpoint-dir>
    python3 safetensors-inspect.py <path-to-checkpoint-dir> --prefix mtp
"""
import argparse
import glob
import json
import sys
from collections import defaultdict


def inspect(checkpoint_dir, prefix_filter=None):
    idx_files = glob.glob(f"{checkpoint_dir}/**/*.safetensors.index.json", recursive=True)
    if not idx_files:
        print("No safetensors index found. Is this a single-file checkpoint?", file=sys.stderr)
        sys.exit(2)

    with open(idx_files[0]) as f:
        idx = json.load(f)
    wm = idx["weight_map"]

    # Group keys by their "layer prefix" (strip the final .weight / .weight_scale / etc.)
    groups = defaultdict(set)
    for key in wm:
        # Strip trailing quantization companion suffixes.
        for suffix in (".weight_scale_2", ".weight_scale", ".input_scale", ".weight"):
            if key.endswith(suffix):
                layer = key[: -len(suffix)]
                groups[layer].add(suffix)
                break
        else:
            # Unknown suffix — record as-is for visibility.
            groups[key].add("<other>")

    print(f"Total unique layer prefixes: {len(groups)}")
    quantized = []
    unquantized = []
    other = []
    for layer, suffixes in sorted(groups.items()):
        if prefix_filter and not layer.startswith(prefix_filter):
            continue
        n = len(suffixes)
        if suffixes == {".weight"}:
            unquantized.append(layer)
        elif ".weight_scale" in suffixes:
            quantized.append(layer)
        else:
            other.append((layer, sorted(suffixes)))

    print(f"\n=== QUANTIZED (full scale + input_scale): {len(quantized)} ===")
    for l in quantized[:20]:
        print(f"  {l}")
    if len(quantized) > 20:
        print(f"  ... ({len(quantized) - 20} more)")

    print(f"\n=== UNQUANTIZED (single .weight entry): {len(unquantized)} ===")
    for l in unquantized[:40]:
        print(f"  {l}")
    if len(unquantized) > 40:
        print(f"  ... ({len(unquantized) - 40} more)")

    if other:
        print(f"\n=== OTHER ({len(other)}) ===")
        for l, s in other[:10]:
            print(f"  {l}  {s}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint_dir", help="HF cache dir for the model (hub/models--org--name/)")
    p.add_argument("--prefix", default=None, help="Filter to keys starting with this prefix (e.g. mtp)")
    args = p.parse_args()
    inspect(args.checkpoint_dir, args.prefix)
