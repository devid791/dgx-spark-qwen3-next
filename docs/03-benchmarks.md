# Benchmarks — Qwen3-Next-Thinking NVFP4 on DGX Spark

Measured April 2026 on a single DGX Spark node (GB10 Grace Blackwell, 128 GB unified memory) with vLLM `0.19.1rc1.dev374`.

## Configuration

- Model: `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4`
- Served name: `qwen3-next-thinking`
- vLLM flags (both variants):
  - `--reasoning-parser deepseek_r1`
  - `--tool-call-parser hermes`
  - `--enable-auto-tool-choice`
  - `--kv-cache-dtype fp8`
  - `--max-model-len 262144`
  - `--max-num-seqs 16`
  - `--gpu-memory-utilization 0.9`
- MTP flag (variant B only): `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'`

## Memory allocation (reported by vLLM)

- Model weights: ~44 GiB
- KV cache pool (fp8): **61.3 GiB → 1,338,928 tokens** at 262k context
- CUDA graph: ~0.14 GiB
- Activations + workspace: ~13 GiB
- **Total**: ~119 / 121 GiB usable unified memory

KV budget roughly supports: 5 concurrent full-context (256k) sequences, 16 at 83k, or 128 at 10k.

## Results

### Test 1 — Tool calling single request

| | Baseline | With MTP |
|---|---|---|
| Elapsed | 6.8 s | 5.8 s |
| Tokens out | 266 | 207 |
| tok/s | 39.3 | 35.7 |
| Tool extracted correctly | yes | yes |
| Reasoning content length | 846 chars | 758 chars |

Small regression (-9 %) because the content is dominated by reasoning chain-of-thought, where MTP acceptance rate is lower.

### Test 2 — Keep-alive 10× back-to-back (single-stream sustained)

Same TCP connection, short prompts ("what's X + Y?"), sequential.

| | Baseline | With MTP |
|---|---|---|
| Total tokens | 970 | 1162 |
| Total time | 25.0 s | 20.5 s |
| **Average tok/s** | **38.74** | **56.81** |
| Errors | 0 | 0 |

**+46.6 %.** This is the headline number: on interactive short-reply traffic, MTP delivers ~47% more throughput.

### Test 3 — Concurrent 8 streams

8 parallel workers, 2500 max_tokens, "write 3 sentences about space exploration".

| | Baseline | With MTP |
|---|---|---|
| Wall time | 32.8 s | 61.9 s |
| Total tokens | 4497 | 7374 |
| **Aggregate tok/s** | **137** | **119** |
| Per-stream range | 19-23 tok/s | 22-36 tok/s |
| Errors | 0 | 0 |

Aggregate drops 13 % under 8-way concurrency: the GPU is saturated, MTP's speculative tokens get rejected more often, and the overhead of generating drafts starts eating the benefit. Per-stream rates rise however, because each stream sees fewer contention slices.

## Interpretation

- **Single / low-concurrency workloads** (the default for interactive chat and single-threaded agent main loops): MTP is a clear win.
- **High-concurrency aggregate throughput**: MTP is a slight loss. If your workload is batch-heavy (many parallel agents, batch inference), consider `--speculative-config` with lower `num_speculative_tokens` (e.g. 1 instead of 2) or disable MTP entirely.
- **Stability**: zero errors across 28 total requests in three workloads post-patch.

## Reproducing

```bash
python3 deploy/load-test.py localhost 8000 qwen3-next-thinking
```

Expect ~±5 % run-to-run variance, especially on the first request after boot (CUDA graph warm-up).
