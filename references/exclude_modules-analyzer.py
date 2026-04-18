"""
Compare the exclude_modules wildcards declared in hf_quant_config.json against
the actual unquantized weights in the checkpoint (detected via single-tensor layers).
Reports unquantized weights that are NOT covered by any exclude wildcard — these
are the candidates for the bug fixed in this repo.

Usage:
    python3 exclude_modules-analyzer.py <path-to-checkpoint-dir>
"""
import argparse
import fnmatch
import glob
import json
import sys
from collections import defaultdict


def main(checkpoint_dir):
    # Load exclude_modules
    qc_files = glob.glob(f"{checkpoint_dir}/**/hf_quant_config.json", recursive=True)
    if not qc_files:
        print("hf_quant_config.json not found", file=sys.stderr)
        sys.exit(2)
    with open(qc_files[0]) as f:
        qc = json.load(f)
    excludes = qc.get("quantization", {}).get("exclude_modules", []) or qc.get("ignore", [])

    # Expand exclude wildcards exactly like ModelOptQuantConfigBase.apply_vllm_mapper does:
    # any entry ending in "*" (not ".*") is split into two patterns.
    expanded = []
    for e in excludes:
        if len(e) >= 2 and e[-1] == "*" and e[-2] != ".":
            expanded.append(e[:-1])
            expanded.append(e[:-1] + ".*")
        else:
            expanded.append(e)

    # Load safetensors keys
    idx_files = glob.glob(f"{checkpoint_dir}/**/*.safetensors.index.json", recursive=True)
    if not idx_files:
        print("safetensors index not found", file=sys.stderr)
        sys.exit(3)
    with open(idx_files[0]) as f:
        idx = json.load(f)
    wm = idx["weight_map"]

    # Group by layer prefix.
    groups = defaultdict(set)
    for key in wm:
        for suffix in (".weight_scale_2", ".weight_scale", ".input_scale", ".weight"):
            if key.endswith(suffix):
                layer = key[: -len(suffix)]
                groups[layer].add(suffix)
                break

    # Find unquantized layers not covered.
    uncovered = []
    for layer, suffixes in groups.items():
        if suffixes != {".weight"}:
            continue  # quantized or unknown
        covered = any(
            layer == patt or fnmatch.fnmatch(layer, patt)
            for patt in expanded
        )
        if not covered:
            uncovered.append(layer)

    print(f"Total exclude wildcards (after expansion): {len(expanded)}")
    print(f"Total unquantized weights in checkpoint: "
          f"{sum(1 for s in groups.values() if s == {'.weight'})}")
    print(f"Uncovered unquantized weights (bug candidates): {len(uncovered)}")
    if uncovered:
        print()
        for layer in sorted(uncovered)[:60]:
            print(f"  MISSING from exclude_modules: {layer}")
        if len(uncovered) > 60:
            print(f"  ... ({len(uncovered) - 60} more)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint_dir")
    args = p.parse_args()
    main(args.checkpoint_dir)
