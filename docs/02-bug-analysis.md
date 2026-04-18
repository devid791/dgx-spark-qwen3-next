# Bug Analysis — mtp.fc shape mismatch with NVFP4 checkpoint

## Symptom

Attempting to serve `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` with `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":N}'` on vLLM `0.19.1rc1.dev374` results in:

```
File ".../vllm/model_executor/models/qwen3_next_mtp.py", line 217, in load_weights
    weight_loader(param, loaded_weight)
File ".../vllm/model_executor/parameter.py", line 153, in load_column_parallel_weight
    assert self.data.shape == loaded_weight.shape
AssertionError
RuntimeError: Engine core initialization failed.
```

The container exits immediately on weight load.

## Checkpoint structure

Inspection of `hf_quant_config.json` inside the NVFP4 checkpoint:

```json
{
  "quantization": {
    "quant_algo": "NVFP4",
    "kv_cache_quant_algo": "FP8",
    "group_size": 16,
    "exclude_modules": [
      "lm_head",
      "model.layers.{i}.linear_attn.conv1d",
      "...",
      "mtp.layers.0*"
    ]
  }
}
```

Total: 242 entries. Only **one** entry matches MTP: `"mtp.layers.0*"`.

## Quantization format on disk

Comparing safetensor keys per layer reveals the quantization status:

| Layer | `.weight_scale` present? | Status |
|---|---|---|
| `model.layers.0.mlp.experts.0.gate_proj` | yes (4 tensors) | QUANTIZED NVFP4 |
| `model.layers.11.self_attn.q_proj` | no (1 tensor) | UNQUANTIZED — in exclude |
| `mtp.fc` | **no (1 tensor)** | **UNQUANTIZED — but NOT in exclude!** |
| `mtp.layers.0.self_attn.q_proj` | no (1 tensor) | UNQUANTIZED — covered by `mtp.layers.0*` |
| `lm_head` | no (1 tensor) | UNQUANTIZED — in exclude |

**`mtp.fc` is stored unquantized in BF16 but is not listed in `exclude_modules`.**

## vLLM's reaction

When `Qwen3NextMultiTokenPredictor.__init__` creates `self.fc = ColumnParallelLinear(..., quant_config=quant_config, prefix="mtp.fc")`, vLLM's `ModelOptNvFp4Config.get_quant_method("mtp.fc")` checks `is_layer_excluded("mtp.fc")`:

- `"mtp.fc"` is compared against every entry in `exclude_modules` (exact match + fnmatch wildcards).
- The only MTP-related entry, `"mtp.layers.0*"`, does not match `"mtp.fc"`.
- Result: returns `ModelOptFp4LinearMethod()` (quantized).

vLLM therefore creates the param with NVFP4 packed layout. When the weight loader later receives the BF16 weight from the checkpoint, shapes don't match and the assert fires.

## Why the checkpoint's exclude_modules is incomplete

The checkpoint was produced by NVIDIA ModelOpt. ModelOpt rightly excludes MTP layers from quantization (the draft head is small and quantization errors degrade acceptance rate). However, the generated `exclude_modules` wildcard `"mtp.layers.0*"` was designed for the MTP decoder layers only and omits the surrounding scaffolding (`mtp.fc`, `mtp.norm`, `mtp.pre_fc_norm_*`), which ModelOpt also left unquantized.

This is reasonably a bug in the checkpoint's metadata, not in vLLM — but patching vLLM is the faster path to a working deployment.

## The fix

Insert at the start of `Qwen3NextMultiTokenPredictor.__init__`, immediately after `quant_config = vllm_config.quant_config`:

```python
if (
    quant_config is not None
    and hasattr(quant_config, "exclude_modules")
    and prefix
):
    extra_patterns = [prefix, f"{prefix}.*"]
    for pattern in extra_patterns:
        if pattern not in quant_config.exclude_modules:
            quant_config.exclude_modules.append(pattern)
```

Effect: every subsequent layer created inside the MTP subtree (e.g. `mtp.fc`, `mtp.layers.0.*`) is matched by the extended `exclude_modules` and receives `UnquantizedLinearMethod` from `get_quant_method`. Param shapes match the BF16 weights on disk.

The patch is idempotent (pattern check before append) and scoped to the MTP subtree (uses `prefix`, which is `"mtp"` in practice). Main model layers were already instantiated before this init runs and are not affected.

## Verification

After patching, vLLM logs show:

```
Loading safetensors using Fastsafetensor loader: 100% Completed | 11/11 [00:09<00:00,  1.15it/s]
INFO Detected MTP model. Sharing target model embedding weights with the draft model.
INFO Model loading took 47.27 GiB memory and 71.4 seconds
```

No AssertionError. MTP active. See [Benchmarks](03-benchmarks.md) for throughput numbers.
