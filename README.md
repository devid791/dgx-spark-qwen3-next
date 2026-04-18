# dgx-spark-qwen3-next

Patch and deployment guide for running `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` with native MTP (Multi-Token Prediction) speculative decoding on **NVIDIA DGX Spark** (GB10 Grace Blackwell).

**Author**: Davide Zenati — [synapseresearch](https://github.com/devid791)
**License**: Apache 2.0
**Status**: Validated April 2026 on vLLM `0.19.1rc1.dev374`

## TL;DR

Running `qwen3_next_mtp` speculative decoding on the NVFP4 variant of Qwen3-Next-Thinking crashes during weight loading with an `AssertionError` at `parameter.py:153`.

**Root cause**: the NVIDIA checkpoint's `hf_quant_config.json` lists only `"mtp.layers.0*"` in `exclude_modules`, but all `mtp.*` weights (including `mtp.fc`, `mtp.norm`, `mtp.pre_fc_norm_*`) are actually stored unquantized in BF16. As a result, vLLM creates `mtp.fc` as `ModelOptFp4LinearMethod` and the param shape doesn't match the BF16 weight.

**Fix**: a 17-line patch in `vllm/model_executor/models/qwen3_next_mtp.py` that extends `exclude_modules` dynamically at MTP model init to cover the entire `mtp.*` subtree.

## What's in this repo

- [**The patch**](patches/qwen3_next_mtp_exclude_modules_fix.patch) — 17 lines, applied at `Qwen3NextMultiTokenPredictor.__init__`
- [**Build script**](docker/build-patched-image.sh) — creates `vllm-node:mtp-fix` from any base vLLM image
- [**Deploy example**](deploy/docker-run-example.sh) — canonical vLLM flags for Qwen3-Next-Thinking on DGX Spark
- [**Benchmarks**](docs/03-benchmarks.md) — **+47% single-stream throughput** measured on DGX Spark
- [**Parser guide**](docs/04-parser-guide.md) — why `hermes` + `deepseek_r1`, not `qwen3_coder` / `qwen3`
- [**Troubleshooting**](docs/05-troubleshooting.md) — zombie CUDA memory, crash-loop prevention
- [**Generalization guide**](docs/06-generalization-any-nvfp4-moe.md) — applying this approach to other NVFP4 MoE models
- [**Diagnostic tools**](references/) — `safetensors-inspect.py`, `exclude_modules-analyzer.py`

## Measured performance (DGX Spark GB10, 128 GB unified)

| Workload | Baseline (no MTP) | Patched + MTP | Δ |
|---|---|---|---|
| Keep-alive 10x back-to-back | 38.74 tok/s avg | **56.81 tok/s** | **+46.6 %** |
| Concurrent 8 streams (aggregate) | 137 tok/s | 119 tok/s | -13 % |
| Concurrent 8 streams (per-stream) | 19-23 tok/s | 22-36 tok/s | +20-60 % |
| Errors (18 req total) | 0 | 0 | = |

Single-stream gain is the headline result: MTP speculative decoding yields ~47% more throughput when the GPU is not saturated — the common case for interactive chat or an agent's main thread.

## Quickstart

See [docs/01-quickstart.md](docs/01-quickstart.md) for a 30-minute guide from zero to running.

## Hardware target

- **Primary**: NVIDIA DGX Spark (GB10 Grace Blackwell, compute capability SM121, 128 GB unified LPDDR5X memory, ARM64)
- **CUDA**: 13.1+
- **Driver**: 590+
- Also applicable to other NVIDIA Blackwell (B200 / B100 / SM120) with sufficient memory

## Upstream status

This patch is **not yet merged in vLLM main**. As of April 2026, the bug affects `vllm/model_executor/models/qwen3_next_mtp.py` on all versions up to at least `0.19.1rc1.dev374`. Related upstream discussions:

- [NVIDIA ModelOpt exclude_modules mapping](https://github.com/vllm-project/vllm/issues/28072)

An issue / PR will be filed upstream. Contributions and comments welcome via this repo.

## Citation

See [CITATION.cff](CITATION.cff).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
