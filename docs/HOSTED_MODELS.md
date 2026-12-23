# Hosted models

Use the generic OpenAI-compatible backend to score hosted models beside your local ones. Hosted runs cost money. Read [cost limits](#cost-limits) before you start one.

## OpenAI

Put this in `config.yaml`:

```yaml
backends:
  generic_openai:
    enabled: true
    name: "Generic OpenAI"
    base_url: "https://api.openai.com/v1"
    auto_discover: true
    api: "responses"
    reasoning_effort: "medium"
    text_verbosity: "low"
    max_output_tokens: 25000

models:
  - "gpt-5.5"

benchmark:
  agent_loop_native_tools: true
```

Set the key as an environment variable, never in `config.yaml`. Use either `LLM_BENCH_GENERIC_OPENAI_API_KEY` or, for `https://api.openai.com/v1`, the standard `OPENAI_API_KEY`. Then run it:

```powershell
$env:OPENAI_API_KEY = "sk-..."
python .\run.py --backend generic_openai --model "gpt-5.5" --category agent_loop --allow-code-exec
```

What the settings do:

- `api: "responses"` sends requests through `client.responses.create`. It is the preferred path for GPT-5.5 reasoning and for multi-turn or tool-style work.
- `agent_loop_native_tools: true` gives the model the benchmark's five repo tools as real function tools, instead of relying only on JSON actions written as text.
- `reasoning_effort` can be set for the whole backend or for one task, to compare low, medium and high with your local models.

Use `--compare` on the saved JSON or JSONL files to set a hosted run against a local one. Both use the same scoring and leaderboard rules.

## OpenRouter

`configs/openrouter-frontier-agent-loop.yaml` is a ready-made profile for hosted coding and agent-loop tests. It runs six models: Claude Opus 4.7, GLM 5.2, Gemini 3.5 Flash, Kimi K2.6, Qwen 3.7 Max and MiniMax M3.

Give it a key in one of two ways:

- Set `$env:OPENROUTER_API_KEY` in your shell.
- Put `OPENROUTER_API_KEY=sk-or-v1-...` in `.secrets/openrouter.env` at the top of the repo. The profile loads that file, and git ignores `.secrets/`.

Then run the two hard tasks:

```powershell
python .\run.py --config .\configs\openrouter-frontier-agent-loop.yaml --backend generic_openai --category agent_loop --task agent_loop_004_csv_import_reconciliation agent_loop_005_ttl_cache_invalidation --allow-code-exec --output results\openrouter_frontier_agent_loop_hard_probe
```

The profile sets:

| Setting | Why |
|---|---|
| `runs_per_task: 1` | Ask each task once, to keep the cost down |
| `resume: true` | Carry on from the saved JSONL file after an interruption |
| `max_api_cost: 5.00` | A conservative cap for newly run tasks |
| `agent_loop_native_tools: true` | Send real function schemas, not only the text-action prompt |

To limit a model's thinking, set `extra_body` on the backend or on one task, for example `reasoning.max_tokens: 512`.

## Cost limits

Set `benchmark.max_api_cost` in the config, or pass `--max-api-cost USD` to override it for one run. The run stops before the next new task or arena matchup once the reported cost reaches the cap. Tasks reused by `--resume` don't count.

The cap adds up the `api_cost` that the provider reports. If a provider reports no cost, the cap never triggers. The arena judge's cost counts too when it is reported.

## What is recorded

- **Tokens and cost:** prompt, output, reasoning and total tokens, and `api_cost` when the provider reports it.
- **Agent-loop progress:** `score` stays pass or fail on the hidden tests. `agent_loop_progress_score`, the passed and total milestone counts and `agent_loop_termination` show how far a failed run got.
