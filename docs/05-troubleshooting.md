# Troubleshooting

## 1. Container crashes at startup with `Free memory on device cuda:0 (X/121.63 GiB) on startup is less than desired GPU memory utilization (0.9, 109.46 GiB)`

**Cause**: on DGX Spark unified memory, the CUDA driver does not release allocations promptly after a container stop. Killing a large vLLM container (75 GB weights + KV cache) and immediately starting another often leaves the new container with only 5-10 GB free.

**Workaround**: reboot the host. This has been the only reliable recovery after observing 4 crashes of this type during iterative deployment.

**Prevention**: never use `--restart unless-stopped` on a vLLM container. If the container crashes at init, Docker will restart it, each attempt compounds the memory leak, and you end up in a 20+ cycle crash loop.

```bash
# NOT recommended
docker run --restart unless-stopped ...

# Recommended
docker run ...  # no restart policy; handle lifecycle manually
```

## 2. `AssertionError` at `vllm/model_executor/parameter.py:153` during weight load

That is the bug this repo fixes. Make sure you are running a patched image built via `docker/build-patched-image.sh`, not the base vLLM image. Verify:

```bash
docker exec <container> grep -q "extra_patterns" \
  /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_next_mtp.py \
  && echo "patched" || echo "NOT patched"
```

## 3. Chat completions hang indefinitely (no response)

If the endpoint returns 200 on `/health` and `/v1/models` but `POST /v1/chat/completions` never returns:

- Verify parsers: `--reasoning-parser deepseek_r1` + `--tool-call-parser hermes`. Wrong parser combos can silently deadlock the OpenAI handler.
- Ensure `max_tokens` is high enough that the model can close its `</think>` block — otherwise the reasoning parser waits forever for an end marker that never comes.

## 4. Tool calls come back as raw XML inside `content`, `tool_calls[]` is empty

Using `qwen3_coder` parser with Qwen3-Next-Thinking. Switch to `hermes` — see [parser guide](04-parser-guide.md).

## 5. `reasoning_content` is always empty

vLLM dev374+ renamed it to `reasoning`. See [parser guide](04-parser-guide.md).

## 6. Model download is very slow (anonymous)

Anonymous HF downloads are rate-limited. Use an HF token:
```bash
export HF_TOKEN=hf_xxxxxx
```
Authenticated downloads hit upstream rate limits roughly an order of magnitude higher.

## 7. Docker commit produced image with wrong entrypoint

If you ran `docker run --entrypoint sleep vllm-node:latest ...` and then `docker commit`, the `sleep` entrypoint is persisted. When you later `docker run` the new image passing `vllm serve ...` as Cmd, it becomes `sleep vllm serve ...` and fails with `sleep: unrecognized option '--served-model-name'`.

Always use `--entrypoint /bin/bash ... -c "sleep 600"` to keep bash as the shell, and re-assert the original entrypoint at commit time:

```bash
ORIG=$(docker inspect <base-image> --format '{{json .Config.Entrypoint}}')
docker commit --change "ENTRYPOINT $ORIG" $TEMP vllm-patched:mtp-fix
```

The `docker/build-patched-image.sh` in this repo handles this automatically.

## 8. Memory reported "almost full" after deployment — am I out of KV cache?

No. vLLM pre-allocates the full KV cache pool at startup, which is counted as "used" memory by `free -g` and nvidia-smi. Check the actual KV utilization in vLLM's periodic logs:

```
Avg generation throughput: 37.2 tokens/s, Running: 1 reqs, GPU KV cache usage: 0.1%
```

`GPU KV cache usage` reflects the real portion of the pool in active use.
