# Generalization — Applying the Approach to Other NVFP4 MoE Models

The root cause addressed in this repo — incomplete `exclude_modules` in an NVIDIA ModelOpt NVFP4 checkpoint — can affect other models with similar hybrid quantization patterns (some layers quantized, some not). This document sketches how to diagnose and fix the pattern in other models.

## When to suspect the same bug

- vLLM crashes at init with `AssertionError: self.data.shape == loaded_weight.shape`
- The model is an NVFP4 ModelOpt checkpoint
- It has distinct submodules some of which are excluded from quantization (MTP heads, draft models, adapters, LoRA-merged layers)

## Diagnostic workflow

### 1. Inspect the checkpoint's quant config

```bash
find ~/.cache/huggingface -name 'hf_quant_config.json' | head -1 | xargs cat | jq
```

List every entry in `quantization.exclude_modules`.

### 2. Inspect the actual safetensor key layout

```bash
python3 references/safetensors-inspect.py <cache-path-to-model>
```

For every top-level prefix (e.g. `mtp`, `adapter`, `draft`), the tool reports whether weights are:
- **Quantized**: 3-4 entries per layer (`.weight`, `.weight_scale`, `.weight_scale_2`, `.input_scale`)
- **Unquantized**: 1 entry (`.weight` only)

### 3. Identify mismatches

Every `<prefix>.*` in the safetensor with only `.weight` entries that is **not** matched by an `exclude_modules` wildcard is a candidate for the same bug.

### 4. Generalize the patch

For another model family (e.g. `model.draft.*` or `adapter.*`), locate the corresponding `__init__` method in the vLLM model file, and apply the same idea: extend `quant_config.exclude_modules` at runtime before child layers are instantiated.

```python
# Template — adapt prefix to your case
SUBMODULE_PREFIX = "draft"  # or "adapter", "mtp", etc.

if (
    quant_config is not None
    and hasattr(quant_config, "exclude_modules")
):
    extra_patterns = [SUBMODULE_PREFIX, f"{SUBMODULE_PREFIX}.*"]
    for pattern in extra_patterns:
        if pattern not in quant_config.exclude_modules:
            quant_config.exclude_modules.append(pattern)
```

## A better long-term fix

Two upstream fixes would eliminate this class of bug entirely:

1. **NVIDIA ModelOpt**: when generating `hf_quant_config.json`, emit exhaustive wildcards covering every parent of a fully-unquantized subtree. A single `mtp.*` is clearer than fragile `mtp.layers.0*`.

2. **vLLM**: on `AssertionError` in `load_column_parallel_weight`, fall back to inspecting whether the weight is obviously unquantized (single tensor, matching BF16/FP16 dtype) and, if so, re-instantiate the param as `UnquantizedLinearMethod` before asserting. Fail loudly otherwise.

This repo's patch is a targeted fix for the specific Qwen3-Next-Thinking NVFP4 case, not a general solution.
