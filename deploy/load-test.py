"""
Load test for Qwen3-Next-Thinking vLLM deployment.

Runs three scenarios:
1. Tool calling (verifies hermes parser)
2. Keep-alive 10x back-to-back (measures sustained single-stream)
3. Concurrent 8 streams (measures aggregate throughput)

Usage:
    python3 load-test.py [HOST] [PORT] [MODEL_NAME]
"""
import http.client
import json
import sys
import threading
import time

HOST = sys.argv[1] if len(sys.argv) > 1 else "localhost"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
MODEL = sys.argv[3] if len(sys.argv) > 3 else "qwen3-next-thinking"

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    }},
]


def send(conn, messages, max_tokens=2000, tools=None):
    body = {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.6, "top_p": 0.95,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    conn.request(
        "POST", "/v1/chat/completions",
        body=json.dumps(body),
        headers={"Content-Type": "application/json", "Connection": "keep-alive"},
    )
    return json.loads(conn.getresponse().read().decode())


def test_tool():
    print("\n=== TEST 1: TOOL CALLING ===", flush=True)
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    t0 = time.time()
    try:
        resp = send(
            conn,
            [{"role": "user", "content": "What's the weather in Rome in celsius?"}],
            max_tokens=3000, tools=TOOLS,
        )
        dt = time.time() - t0
        msg = resp["choices"][0]["message"]
        tc = msg.get("tool_calls") or []
        if tc:
            fn = tc[0].get("function", {})
            print(f"PASS: {dt:.1f}s  tool={fn.get('name')} args={fn.get('arguments')}")
        else:
            print(f"FAIL: no tool_calls extracted; content={msg.get('content','')[:200]!r}")
    finally:
        conn.close()


def test_keep_alive():
    print("\n=== TEST 2: KEEP-ALIVE 10x ===", flush=True)
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    total_tok = 0; total_time = 0.0; errors = 0
    try:
        for i in range(10):
            t0 = time.time()
            try:
                resp = send(
                    conn,
                    [{"role": "user", "content": f"Reply with just the number: what's {i+1}+{i+2}?"}],
                    max_tokens=1500,
                )
                dt = time.time() - t0
                tok = resp.get("usage", {}).get("completion_tokens", 0)
                total_tok += tok; total_time += dt
                print(f"  {i+1:2d}: {dt:4.1f}s tok={tok:4d}")
            except Exception as e:
                errors += 1
                print(f"  {i+1:2d}: ERROR {e}")
    finally:
        conn.close()
    avg = total_tok / total_time if total_time else 0
    print(f"AVG: {avg:.2f} tok/s | total {total_tok} tok / {total_time:.1f}s | errors={errors}")


def test_concurrent(n=8):
    print(f"\n=== TEST 3: CONCURRENT {n} STREAMS ===", flush=True)
    results = []
    lock = threading.Lock()

    def worker(idx):
        conn = http.client.HTTPConnection(HOST, PORT, timeout=300)
        t0 = time.time()
        try:
            resp = send(
                conn,
                [{"role": "user", "content": f"Write 3 sentences about space exploration. Worker {idx}."}],
                max_tokens=2500,
            )
            dt = time.time() - t0
            tok = resp.get("usage", {}).get("completion_tokens", 0)
            with lock:
                results.append((idx, dt, tok, None))
        except Exception as e:
            with lock:
                results.append((idx, time.time() - t0, 0, str(e)))
        finally:
            conn.close()

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads: t.start()
    for t in threads: t.join()
    dt = time.time() - t0

    total_tok = sum(r[2] for r in results)
    errors = sum(1 for r in results if r[3])
    agg = total_tok / dt if dt else 0
    print(f"WALL: {dt:.1f}s  aggregate={agg:.2f} tok/s  errors={errors}")
    for idx, t, tok, err in sorted(results):
        rate = tok / t if t else 0
        status = "OK" if not err else f"ERR {err[:40]}"
        print(f"  worker{idx}: {t:5.1f}s  tok={tok:4d}  ({rate:.1f} tok/s)  {status}")


if __name__ == "__main__":
    test_tool()
    test_keep_alive()
    test_concurrent()
    print("\n=== DONE ===")
