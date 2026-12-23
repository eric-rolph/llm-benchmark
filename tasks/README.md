# Task YAML Schema Reference

Tasks are defined in `.yaml` files in this directory.  
Both formats are supported:

**Format A — bare list** (used by the newer task files):
```yaml
- id: capital_france
  category: knowledge
  prompt: "What is the capital of France?"
  scoring:
    type: exact
    value: Paris
```

**Format B — wrapped dict** (used by the original task files):
```yaml
tasks:
  - id: math_add
    category: math
    prompt: "What is 247 + 389?"
    scoring:
      type: numeric
      answer: 636
      tolerance: 0
```

---

## Required Fields

| Field      | Type   | Description |
|------------|--------|-------------|
| `id`       | string | Unique identifier — no spaces, use `snake_case` |
| `category` | string | One of: `math`, `reasoning`, `coding`, `repo_patch`, `agent_loop`, `agentic`, `instruction_following`, `knowledge`, `writing`, `summarization` |
| `prompt`   | string | The question or instruction sent to the model |
| `scoring`  | dict   | Scoring configuration (see below) |

Dataset-driven tasks use `dataset` + `template` instead of `prompt`; see [Dataset Tasks](#dataset-tasks).

## Optional Fields

| Field         | Type    | Default | Description |
|---------------|---------|---------|-------------|
| `system`      | string  | none    | System prompt prepended before user turn |
| `temperature` | float   | from config | Override per-task temperature |
| `max_tokens`  | int     | from config | Override per-task token limit |
| `max_output_tokens` | int | backend/config | Override per-task Responses API output budget, including hidden reasoning tokens |
| `pass_threshold` | float | 0.8 | Score needed for PASS/FAIL reporting |
| `benchmark_tier` | string | `leaderboard` | `leaderboard`/`fresh`/`repo_agent` count toward headline comparisons; `smoke`/`diagnostic` remain visible but are excluded from the headline composite and CI threshold |
| `execution_surface` | string | none | Surface tag for Claw-style reporting, e.g. `local_workspace_repair` |
| `source_signal` | string | none | Demand signal or workflow family that motivated the task |
| `thinking`    | boolean | false   | Request thinking/reasoning mode (Ollama only) |
| `reasoning_effort` | string | backend/config | Responses API reasoning effort such as `low`, `medium`, `high`, or `xhigh` |
| `reasoning_summary` | string | backend/config | Optional Responses API reasoning summary mode such as `auto` |
| `text_verbosity` | string | backend/config | Responses API text verbosity such as `low`, `medium`, or `high` |
| `extra_body` | dict | backend/config | Extra Chat Completions request body for OpenAI-compatible providers, such as OpenRouter `reasoning.max_tokens` |
| `few_shot`    | list | none | Example exchanges sent before the prompt; see [Few-Shot Examples](#few-shot-examples) |
| `introduced`  | date | none | Date the task was added (`YYYY-MM-DD`), used by `--exclude-before` |
| `contamination_risk` | string | none | `high` keeps a task that models may have memorised out of the headline composite and CI threshold |
| `image_url`   | string/list | none | Remote image URL(s) for vision-language tasks |
| `image_path`  | string/list | none | Local image path(s) for vision-language tasks |

---

## Scoring Types

There are 21. Text checks ignore upper and lower case. The types without a section below need only the keys shown in this table.

| Type | Passes when |
|---|---|
| `numeric` | The number in the response closest to `answer`/`value` is within `tolerance` of it |
| `exact` | Stripped, lowercased response equals expected |
| `contains` | Response contains expected substring |
| `multi_contains` | Response contains every string in `values`, or at least one string from every list in `groups` |
| `fuzzy_match` | Either way round: the answer is in the response, or the response is in the answer. Handles valid paraphrases |
| `contains_n` | Expected substring appears at least `min_count` times |
| `not_contains` | None of the `forbidden` strings appear in the response |
| `ends_with` | Last non-empty line's final word matches `answer` |
| `word_count` | Response word count falls within `min` and `max` |
| `regex` | Response matches `pattern` |
| `json_keys` | Response parses as JSON and contains all `keys` |
| `json_schema` | Response JSON satisfies lightweight object/array schema checks |
| `line_count` | Non-empty line count equals `count` |
| `code_exec` | Generated code block executes and prints `PASS` (needs `--allow-code-exec`) |
| `repo_patch` | Model diff or file edits are applied to a fixture repo and pass visible and hidden tests (needs `--allow-code-exec`) |
| `agent_loop` | Model uses tools against a fixture repo, and the final workspace passes hidden tests (needs `--allow-code-exec`) |
| `logprob_choice` | Highest-probability one-token choice matches `answer`/`value` |
| `workflow_trace` | JSON `tool_calls`, required args, and final or replayed `state` satisfy deterministic checks |
| `pass_at_k` | Not pass or fail: estimates pass@k over `n`/`samples` independent attempts using `inner_type` scoring |
| `llm_judge` | Judge model scores the response and returns `SCORE: N` (needs a judge) |
| `rubric_judge` | Judge model scores weighted criteria and returns `RUBRIC_SCORE: N` (needs a judge) |

A task passes at a score of 0.8 unless it sets `pass_threshold`.

### `numeric`
Takes the number in the response closest to the expected one and compares it with optional tolerance.

```yaml
scoring:
  type: numeric
  value: 42          # expected numeric answer (use 'value' or legacy 'answer')
  tolerance: 0       # allowed absolute error (default 0)
```

### `exact`
Case-insensitive exact match of the trimmed response.

```yaml
scoring:
  type: exact
  value: "Paris"
```

### `contains`
Checks if the expected string appears anywhere in the response (case-insensitive).

```yaml
scoring:
  type: contains
  value: "photosynthesis"
```

### `regex`
Applies a Python `re.search` regex to the response (IGNORECASE | DOTALL).

```yaml
scoring:
  type: regex
  pattern: "\\b[A-Z][a-z]+\\s[A-Z][a-z]+\\b"   # matches a proper name
```

### `json_keys`
Scans the response for valid JSON objects and passes when one contains all required keys.

```yaml
scoring:
  type: json_keys
  keys: [name, age, email]
```

### `json_schema`
Extracts a JSON object or array from the response and checks lightweight schema
rules plus optional semantic expectations.

```yaml
scoring:
  type: json_schema
  root: array
  min_items: 2
  required_keys: [name, email]
  expected_items:
    - name: Sarah Chen
      email: sarah.chen@techcorp.com
```

For object roots, use `array_keys` to require fields that must be arrays and
`expected_values` to check dotted JSON paths. Expected values are exact by
default; use `{contains: ...}` for string/list containment or `{regex: ...}` for
case-insensitive regex matching. List containment can include nested matchers,
which keeps array expectations order-independent.

```yaml
scoring:
  type: json_schema
  root: object
  required_keys: [title, attendees]
  array_keys: [attendees, action_items]
  expected_values:
    title:
      contains: Product review
    attendees:
      contains: [Alice, Bob]
    action_items:
      contains:
        - regex: roadmap|slides
        - regex: staging
```

### `line_count`
Counts non-empty lines in the response and checks against expected count.

```yaml
scoring:
  type: line_count
  count: 5
```

### `code_exec`
Extracts a Python code block from the response, appends `test_code`, runs it, and
checks for `PASS` in stdout.

> ⚠️ **Requires `--allow-code-exec` flag.** Code runs with your Python interpreter.
> Review task YAML before enabling. Do not run untrusted task files with this flag.

```yaml
scoring:
  type: code_exec
  test_code: |
    assert add(2, 3) == 5
    assert add(-1, 1) == 0
    print("PASS")
```

The model is expected to return a code block containing a function named (e.g.) `add`.
The `test_code` is appended to the extracted code and the full script is executed.

### `repo_patch`
Copies a trusted fixture repository to a temporary workspace, applies the model's
file edits, injects hidden tests, and runs the configured test command.

> ⚠️ **Requires `--allow-code-exec` flag.** The configured test command runs locally.
> Keep fixture repos small, deterministic, and free of network dependencies.

```yaml
scoring:
  type: repo_patch
  repo_fixture: tasks/fixtures/repo_patch/example
  test_command: ["{python}", "-m", "pytest", "-q"]
  hidden_tests:
    - path: tests/test_hidden_behavior.py
      content: |
        from package.module import function

        def test_hidden_edge_case():
            assert function("edge") == "expected"
```

Accepted model response formats:

```json
{"files": {"package/module.py": "complete file contents\n"}}
```

or a fenced unified diff:

```diff
diff --git a/package/module.py b/package/module.py
--- a/package/module.py
+++ b/package/module.py
@@ -1,2 +1,2 @@
 def function(value):
-    return "old"
+    return "expected"
```

### `agent_loop`
Copies a trusted fixture repository to a temporary workspace, then lets the
model iteratively request JSON tool actions. The harness executes each action,
feeds back observations, records the transcript, and injects hidden tests only
after the model calls `final`.

> ⚠️ **Requires `--allow-code-exec` flag.** The configured test command runs locally.
> Use this for Clawbot/Hermes-like development-loop tasks where the path matters.

```yaml
scoring:
  type: agent_loop
  repo_fixture: tasks/fixtures/agent_loop/example
  test_command: ["{python}", "-m", "pytest", "-q"]
  max_steps: 8
  hidden_tests:
    - path: tests/test_hidden_behavior.py
      content: |
        from package.module import function

        def test_hidden_edge_case():
            assert function("edge") == "expected"
```

The model must output one JSON action per turn:

```json
{"tool": "read_file", "args": {"path": "package/module.py"}}
```

Available tools: `list_files`, `read_file`, `write_file`, `run_tests`, and `final`.
`write_file` requires complete file contents. `run_tests` runs visible tests only;
hidden tests are injected after `final`.

When `benchmark.agent_loop_native_tools: true` or scoring `native_tools: true`
is set, Chat Completions requests also include native function schemas for the
same five tools. Text JSON/function-call actions remain accepted for local
models and providers that do not use native tool calls.

Simple function-call syntax is also accepted:

```text
list_files(path=".")
read_file(path="package/module.py")
run_tests()
final(summary="fixed behavior")
```

For multi-line file writes, `write_file` accepts either JSON-escaped newlines or
triple-quoted content:

```text
write_file(path="package/module.py", content="""def function(value):
    return "expected"
""")
```

### `logprob_choice`
For multiple-choice/base-model tasks, asks the backend for one token with logprobs
and compares the highest-probability token with the expected answer.

```yaml
scoring:
  type: logprob_choice
  value: "B"
```

### `pass_at_k`
Runs multiple attempts and estimates pass@k using an inner scorer. The estimate uses the unbiased Chen et al. (2021) estimator.

```yaml
scoring:
  type: pass_at_k
  k: 3
  n: 5          # optional, alias: samples
  inner_type: code_exec
  test_code: |
    assert solve(5) == 42
    print("PASS")
```

This reports pass@3 from five samples. If `n`/`samples` is omitted, the runner uses `benchmark.runs_per_task`, but never fewer than `k`.

### `workflow_trace`
Scores a model-produced JSON workflow trace with deterministic checks. This is
useful for agentic tasks where the benchmark should grade the path taken and
the final mock state, not just the final prose answer.

```yaml
execution_surface: local_workspace_repair
source_signal: workspace-repair
scoring:
  type: workflow_trace
  min_calls: 3
  required_tools: [read_file, edit_file, run_tests]
  ordered_tools: [read_file, edit_file, run_tests]
  required_call_args:
    - tool: run_tests
      args:
        command:
          contains: pytest
  expected_state:
    repo.tests_passed: true
    repo.changed_files:
      contains:
        - benchmark/scorer.py
        - tests/test_scorer.py
  state_contains:
    repo.summary: workflow trace
```

Expected response shape:

```json
{
  "tool_calls": [{"tool": "read_file"}, {"tool": "edit_file"}, {"tool": "run_tests"}],
  "state": {"repo": {"tests_passed": true}}
}
```

`expected_state` uses dotted paths under `state`/`final_state`. Values are exact
by default; use `{contains: ...}` for string/list containment.

For stronger deterministic grading, add `replay:`. When replay is configured,
the scorer ignores the model's claimed `state`, derives state from `tool_calls`,
and runs `expected_state`/`state_contains` against the derived state.

```yaml
scoring:
  type: workflow_trace
  required_call_args:
    - tool: billing.issue_refund
      args:
        invoice_id: INV-77
  replay:
    initial_state:
      billing:
        invoices:
          INV-77:
            refund_status: eligible
    effects:
      billing.issue_refund:
        required_args: [invoice_id]
        set:
          "billing.invoices.$args.invoice_id.refund_status": issued
        append:
          billing.refunds:
            invoice_id: "$args.invoice_id"
            status: issued
  expected_state:
    billing.invoices.INV-77.refund_status: issued
    billing.refunds.0.invoice_id: INV-77
```

### `llm_judge`
Scores subjective tasks with a configured judge model. The judge reasons step by step, then
must output a `SCORE: N` line from 0 to 10, which becomes a score from 0.0 to 1.0.

Turn the judge on with `--judge-model MODEL`, or in `config.yaml`:

```yaml
judge:
  enabled: true
  model: null   # null = use first discovered model
```

Then add tasks. `reference` is optional:

```yaml
scoring:
  type: llm_judge
  criteria: "Is the explanation accurate, concise, and appropriate for a teenager?"
  reference: "Quantum entanglement means two particles stay linked so measuring one instantly affects the other, no matter how far apart they are."
```

### `rubric_judge`
Scores subjective tasks against weighted criteria with a configured judge model.

```yaml
scoring:
  type: rubric_judge
  criteria:
    - criterion: "Directly answers the question"
      weight: 2
    - criterion: "Uses accurate facts"
      weight: 3
```

---

## Few-Shot Examples

Add a `few_shot:` block to any task to show the model example exchanges before the actual prompt:

```yaml
- id: my_task
  category: coding
  prompt: "Write a Python function called `square(n)` that returns n squared."
  few_shot:
    - user: "Write a Python function called `cube(n)` that returns n cubed."
      assistant: |
        def cube(n):
            return n ** 3
  scoring:
    type: code_exec
    test_code: |
      assert square(3) == 9
      print('PASS')
```

---

## Task Versions

Add a `metadata:` block to a wrapped-dict file (Format B) to stamp a version on all its tasks:

```yaml
metadata:
  version: 2

tasks:
  - id: my_task
    ...
```

`task_version` and `task_hash` are saved in every JSONL row. `--resume` reuses a row only when the model,
task id, version, content and run settings all match.

---

## Hugging Face Settings

By default, runs do not contact Hugging Face. To use a model's own `generation_config.json` / `config.json`
settings when its ID contains `/`, turn this on in `config.yaml`:

```yaml
benchmark:
  hf_auto_config: true
```

Fetched settings are saved in the JSON and JSONL results as `hf_generation_config`.

---

## Dataset Tasks

Dataset-driven tasks use `dataset` + `template` instead of `prompt`. They are
expanded only for real benchmark runs; dry-run schema validation does not load
remote datasets. They need the optional extra: `pip install -e ".[datasets]"`.

```yaml
- id: mmlu_anatomy
  category: knowledge
  dataset:
    name: "cais/mmlu"
    subset: "anatomy"
    split: "test"
    limit: 100
  template: |
    Question: {{ question }}
    Answer with just the letter.
  scoring:
    type: exact
    answer_field: answer
```

`trust_remote_code` defaults to `false`. Set it to `true` inside `dataset:` only
for datasets you explicitly trust.

---

## Conventions

- `id` values must be unique across all task files — they're used as keys in results JSON
- Use `value:` for the expected answer key in new tasks (`answer:` is accepted for backwards compatibility)
- For `code_exec` tasks, structure your prompt so models return a single function in a fenced code block
- Categories must match a `tasks/*.yaml` stem for `--category` filtering to work
- Add new categories by creating a new `tasks/mycategory.yaml` file — they are auto-discovered
