# Quickstart — Qwen3-Next-Thinking NVFP4 with MTP on DGX Spark

30-minute path from a bare DGX Spark to a running patched endpoint with MTP speculative decoding.

## Prerequisites

- DGX Spark (GB10 Grace Blackwell, 128 GB unified memory)
- CUDA 13.1+, driver 590+
- Docker 29+
- HuggingFace token with access to the gated model (optional but strongly recommended for download speed)
- ~75 GB free disk for model weights
- Internet connection for model download

## 1. Download the model (8-30 min depending on bandwidth)

Install `uvx` if not present:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
```

Download with HF token (recommended):
```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxx
uvx hf download nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4
```

The model is stored at `~/.cache/huggingface/hub/models--nvidia--Qwen3-Next-80B-A3B-Thinking-NVFP4/` (~48 GB).

## 2. Get a vLLM image with cu130 / ARM64

Any base image with vLLM ≥ 0.19.1rc1.dev374 supporting the Qwen3Next architecture works. Two options:

- The upstream nightly: `vllm/vllm-openai:cu130-nightly`
- The [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) prebuilt wheel baked into a container

## 3. Build the patched image

```bash
git clone https://github.com/devid791/dgx-spark-qwen3-next.git
cd dgx-spark-qwen3-next

./docker/build-patched-image.sh vllm/vllm-openai:cu130-nightly vllm-patched:mtp-fix
```

The script starts a temp container, copies in the patched file, preserves the original ENTRYPOINT, and commits as a new image. Takes ~30 seconds.

## 4. Deploy

```bash
./deploy/docker-run-example.sh vllm-patched:mtp-fix qwen3next 8000
```

First load takes ~4 min (weights load + torch.compile + CUDA graph capture). Monitor:

```bash
docker logs -f qwen3next
# When ready:
curl http://localhost:8000/health
# -> 200 OK
```

## 5. Smoke test

```bash
python3 deploy/load-test.py localhost 8000 qwen3-next-thinking
```

Expected: all three tests pass, keep-alive averages ≥ 55 tok/s, 0 errors.

## Next

- [Bug analysis](02-bug-analysis.md) — why the patch is needed
- [Benchmarks](03-benchmarks.md) — measured numbers vs baseline
- [Parser guide](04-parser-guide.md) — why `hermes` and `deepseek_r1`
- [Troubleshooting](05-troubleshooting.md) — common crashes on DGX Spark
