# Changelog

Undated notes on changes to scoring and metrics. Versioned releases are on the [releases page](https://github.com/eric-rolph/llm-benchmark/releases).

## Accuracy improvements (agent review)

| Area | Change |
|---|---|
| **TTFT (reasoning models)** | Previously used the first *content* token; now uses `min(t_first_content, t_first_reasoning)` so models that emit reasoning tokens before content tokens report correct TTFT |
| **TPS accuracy** | Returns `None` instead of a word-count proxy when the API does not report `completion_tokens`; prevents misleading cross-model comparisons |
| **Reasoning token counting** | Reads `completion_tokens_details.reasoning_tokens` from the API response instead of counting stream chunks |
| **Multi-run all-errors** | Metrics are `None` (not `0.0`) when every run in a multi-run task fails |
| **pass@k estimator** | Uses the unbiased Chen et al. (2021) estimator instead of a binary any-pass check; allows n > k sampling for better statistical estimates |
| **Empty code block** | `code_exec` returns score 0.0 with an explicit message when no Python block is found, instead of executing an empty string |
| **LLM judge prompt injection** | Response is wrapped in `<response>` XML delimiters and truncated to 4,000 chars; `reference` answer truncated to 2,000 chars |
| **JSONL `model` field** | Now records `model_id` (the actual model name) rather than the backend name |
| **Composite score categories** | Lookup is now case-insensitive, preventing uncategorised tasks from being silently weighted 1.0 |
| **`line_count` key** | Scorer now accepts both `value` and `count` YAML keys (some tasks used `count`) |

## Bug fixes (live-run validation)

| Area | Change |
|---|---|
| **Accent-insensitive `contains`** | `_score_contains` now normalises both needle and haystack with NFKD Unicode decomposition before comparison, so e.g. `"brasilia"` matches `"Brasília"` |
| **Sentence-based writing tasks** | Tasks that ask for "N sentences" now instruct the model to output one sentence per line, making `line_count` scoring reliable |
| **Accent-insensitive `contains_n` / `ends_with` / `fuzzy_match`** | All remaining string-comparison scorers updated to use NFKD normalisation, consistent with `contains`; e.g. `"cafe"` matches `"café"` in all four scorer types |
| **`pass_at_k` n > k sampling** | `score_pass_at_k` now reads `k` from `task["scoring"]["k"]` (falling back to `len(run_results)`), enabling over-sampling (`n > k`) with the Chen et al. 2021 unbiased estimator |
| **Version-safe resume** | `--resume` now hydrates cached rows into reports and only skips results with matching model id, task id, task version, and task hash |
| **HF auto-config opt-in** | Hugging Face generation-config fetches are disabled by default and recorded in result metadata when enabled |
| **Safer dataset expansion** | `--dry-run` validates dataset task schema without expansion; Hugging Face `trust_remote_code` defaults to false |
| **Robust `json_keys` parsing** | Scoring now scans for valid JSON objects instead of using a greedy brace regex |
