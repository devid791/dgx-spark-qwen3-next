# Parser Guide — Why `hermes` and `deepseek_r1` for Qwen3-Next-Thinking

Choosing the wrong reasoning or tool parser causes silent failures: `reasoning_content` stays empty, `tool_calls[]` is empty but the raw `<tool_call>` XML ends up in `content`, the client has no clean way to act on results.

## Recommendation

For `Qwen/Qwen3-Next-80B-A3B-Thinking*` and its NVFP4 / FP8 / AWQ quants:

```
--reasoning-parser deepseek_r1
--tool-call-parser hermes
--enable-auto-tool-choice
```

Source: [vLLM official recipes for Qwen3-Next](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-Next.html).

## Do NOT use

| Parser | Why it doesn't work |
|---|---|
| `--tool-call-parser qwen3_coder` | Expects `<function=NAME><parameter=KEY>VAL</parameter></function>` XML (the **Qwen3-Coder** family format). Qwen3-Next-Thinking emits `<tool_call>\n{JSON}\n</tool_call>` (Hermes format). Parser short-circuits at `if self.tool_call_prefix not in model_output: return` because `<function=` is absent. |
| `--tool-call-parser qwen3_xml` | Same issue: designed for the Coder XML format with `<function=>` tokens. |
| `--reasoning-parser qwen3` | Works for most Qwen3 models but NOT the recommended canonical for Qwen3-Next-Thinking. Per vLLM recipe, `deepseek_r1` is the canonical because it handles the explicit `</think>` close marker plus ensures thinking is stripped **before** the hermes tool parser sees the stream. |

## Response field name — the quiet breaking change

vLLM `dev374+` renamed the reasoning output field in OpenAI-compatible responses:

| Old | New |
|---|---|
| `message.reasoning_content` | `message.reasoning` |

If your client still reads `reasoning_content`, it will see `null` while the content is actually available under `reasoning`. Defensive code:

```python
reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
```

## Output format produced by Qwen3-Next-Thinking

A normal reply:
```json
{
  "message": {
    "role": "assistant",
    "content": "\n\n<answer text>",
    "reasoning": "<thinking chain>",
    "tool_calls": []
  }
}
```

A tool call:
```json
{
  "message": {
    "role": "assistant",
    "content": "",
    "reasoning": "<thinking explaining tool choice>",
    "tool_calls": [
      {
        "id": "call_...",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\":\"Rome\",\"units\":\"celsius\"}"
        }
      }
    ]
  },
  "finish_reason": "tool_calls"
}
```

The `hermes` parser correctly extracts the `<tool_call>\n{JSON}\n</tool_call>` block from the stream and populates `tool_calls[]`.
