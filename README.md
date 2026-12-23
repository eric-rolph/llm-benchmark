# LLM Benchmark Suite

Give the AI models you run yourself the same 119 tasks, then see which one does best on your machine.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tasks](https://img.shields.io/badge/tasks-119-green)
![Backends](https://img.shields.io/badge/backends-9-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

`llm-bench` finds the models on your inference server, asks each one the same questions and checks the answers with fixed rules. It covers math, reasoning, knowledge, coding, repairing small code projects, writing, summarizing and following instructions. You get score and speed tables on screen, plus JSON, JSONL and CSV files you can compare later.

It works with LM Studio, Ollama, llama.cpp, vLLM, SGLang, TensorRT-LLM, TGI, KTransformers and any other server that speaks the OpenAI API, [hosted ones](docs/HOSTED_MODELS.md) included.

> [!WARNING]
> `--allow-code-exec` runs Python written by the model on your PC. It is off by default. Each run has a time limit and a temporary folder, but it is not a sandbox. Review the tasks first, and never use it with task files you don't trust.

## Quick start

You need Python 3.11 or later and at least one inference server on your machine, such as LM Studio, Ollama or llama.cpp.

**1. Install it and check the setup.** `--dry-run` checks the task files and looks for your server without asking a model anything.

Windows:

```powershell
git clone https://github.com/eric-rolph/llm-benchmark.git
cd llm-benchmark
.\setup.ps1
.\.venv\Scripts\Activate.ps1
llm-bench --dry-run
```

macOS or Linux:

```bash
git clone https://github.com/eric-rolph/llm-benchmark.git
cd llm-benchmark
chmod +x setup.sh && ./setup.sh
source .venv/bin/activate
llm-bench --dry-run
```

Install from this repo. The `llm-benchmark` package on PyPI is a different project.

**2. Start your server.**

- **LM Studio:** open the app and turn on the local server (Settings → Local Server). It is already enabled in `config.yaml`.
- **Ollama:** run `ollama serve`. It starts by itself on most installs. Set `enabled: true` under `ollama` in `config.yaml`.
- **llama.cpp:** run `./llama-server -m model.gguf --port 8080`. Set `enabled: true` under `llamacpp` in `config.yaml`.

**3. See your models, then try two tasks on one of them.**

```
llm-bench --discover
llm-bench --model "qwen3:8b" --category math --limit 2
```

`--model` picks every model whose ID contains that text. Without it, every model your server lists is tested.

**4. Run everything.**

```
llm-bench
```

Each task is asked three times and the scores are averaged. Change `runs_per_task` in `config.yaml` for a quicker run. Run commands from the repo folder, because that is where `config.yaml` is read from.

## Before you trust a full run

A plain `llm-bench` leaves some tasks at zero until you turn on what they need:

| Tasks | How many | What they need |
|---|---|---|
| Coding, code repair and some agentic tasks | 33 | `--allow-code-exec` |
| Tasks graded by another model | 6 | `--judge-model MODEL`, or `judge.enabled: true` in `config.yaml` |
| Picture tasks | 5 | A model that can see images |

In a terminal, `llm-bench` offers to set up the judge when it starts. One picture task needs the judge too.

The picture tasks download their images from picsum.photos. Apart from that, the tool contacts only the servers and judge you set up. It contacts Hugging Face only if you turn on [its settings or datasets](tasks/README.md#hugging-face-settings).

## Common commands

| I want to | Command |
|---|---|
| Try a few tasks from every category | `llm-bench --limit 2` |
| Test one server | `llm-bench --backend ollama` |
| Test one category | `llm-bench --category math` |
| Run named tasks | `llm-bench --task capital_france math_001` |
| Include the coding tasks | `llm-bench --allow-code-exec` |
| Carry on after an interrupted run | `llm-bench --resume` |
| Compare two saved runs | `llm-bench --compare old.jsonl new.jsonl` |
| Make a web page of the results | `llm-bench --html-report` |
| Pit models against each other | `llm-bench --arena` |
| Fail a CI job when the score drops | `llm-bench --ci-threshold 0.80` |

[All options](#all-commands) are listed further down.

## Results

Lines appear as each task finishes. This shows the layout only. The tasks and numbers are made up:

```
✓ math      arithmetic_addition score=1.0 1823 t/s TTFT 42ms
✗ math      percent_change      score=0.0
    Got 12.5, expected 15.0 ±0
✓ coding    fizzbuzz_function   score=1.0 1651 t/s
✗ reasoning syllogism_barbara   score=0.0
    Missing 'all mortals'
```

`t/s` is tokens per second. TTFT is the time to the first token. The summary tables that follow show:

- **Accuracy** by category, with how many tasks were completed.
- **Leaderboard core**, the average without tasks marked as warm-ups, diagnostics or likely memorized.
- **Composite ★**, the same set weighted so that harder categories count more. It is hidden for incomplete runs, so they are never ranked as complete.
- **Speed and cost**: tokens per second, time to first token, latency spread, graphics memory (NVIDIA cards) and the provider's reported cost.

Everything is saved in `results/`:

```
results/
  results_20250118_143022.json   # full results
  results_20250118_143022.csv    # for spreadsheets
  results_20250118_143022.jsonl  # one line per task, written as it runs
  arena_20250118_143022.json     # arena ranking and match history
```

Temperature is 0 by default. Each saved row records the task's version and a hash of its content, so two runs can be checked for having used the same tasks.

### Resume an interrupted run

`--resume` reads the newest JSONL file in the output folder. It reuses a row only when the model, task version, task content and run settings all match. Set `benchmark.resume: true` in `config.yaml` to make it permanent.

### Compare result files

```bash
llm-bench --compare results/results_20250118_143022.jsonl results/results_20250119_091500.jsonl
```

This works on JSON and JSONL files, finished or not, and needs no server. It shows how each model's score and composite moved, the biggest task changes and how many tasks had no match. A task whose definition changed counts as unmatched. Add `--compare-top 20` to see more task changes.

### Arena

`--arena` needs at least two models. Every pair answers each task, a judge model picks the better answer, and the wins become an ELO ranking. If you haven't set a judge, the first model found is the judge.

## Task categories

| What the model does | Tasks | Weight | Name for `--category` |
|---|---|---|---|
| Reads, edits and tests a small project step by step. Hidden tests decide the score | 6 | 1.8 | `agent_loop` |
| Repairs a small project in one answer. Hidden tests decide the score | 3 | 1.6 | `repo_patch` |
| Writes Python that is run against tests | 18 | 1.5 | `coding` |
| Plans, calls tools or returns structured data | 11 | 1.4 | `agentic` |
| Works out a number | 10 | 1.2 | `math` |
| Reasons its way to an answer. Four tasks use pictures | 15 | 1.2 | `reasoning` |
| Recalls a fact | 18 | 1.0 | `knowledge` |
| Follows exact rules about words, length or format | 15 | 1.0 | `instruction_following` |
| Summarizes a text or picks out its main points | 10 | 0.8 | `summarization` |
| Writes to a brief. One task uses a picture | 13 | 0.8 | `writing` |
| **Total** | **119** | | |

The weight is how much a category counts in the composite score.

In `repo_patch` and `agent_loop`, a model that tries to edit the tests, `conftest.py`, pytest settings, `pyproject.toml` or `sitecustomize.py` has that edit rejected.

There are 21 scoring modes behind these checks. The [task guide](tasks/README.md#scoring-types) explains each one.

## Supported servers

| Server | Name in `config.yaml` | Address in `config.yaml` | Where thinking text is read from |
|---|---|---|---|
| **LM Studio** | `lm_studio` | `http://localhost:1234/v1` | `delta.reasoning_content` |
| **Ollama** | `ollama` | `http://localhost:11434` | `<think>` tags, with `think: true` |
| **llama.cpp** | `llamacpp` | `http://localhost:8080` | `<think>` tags |
| **vLLM** | `vllm` | `http://localhost:8000` | OpenAI-compatible |
| **SGLang** | `sglang` | `http://localhost:30000` | OpenAI-compatible |
| **TensorRT-LLM** | `tensorrt` | `http://localhost:8000` | OpenAI-compatible |
| **TGI** | `tgi` | `http://localhost:8080` | OpenAI-compatible |
| **KTransformers** | `ktransformers` | `http://localhost:8080` | OpenAI-compatible |
| **Anything else** | `generic_openai` | `http://localhost:5000` | Also reads `output_tokens_details.reasoning_tokens` from the Responses API |

Models are listed through `GET /v1/models`, or `GET /api/tags` for Ollama. Chat goes through `POST /v1/chat/completions`. The generic backend can use `POST /v1/responses` instead.

Thinking models such as Qwen3 and DeepSeek-R1 are supported. Their reasoning tokens are recorded, and only the final answer is scored.

> [!NOTE]
> Keep real API keys out of `config.yaml`. The ones there are placeholders for local servers. Use the environment variable `LLM_BENCH_<BACKEND_NAME>_API_KEY` instead.

## Hosted models

The same tasks can score OpenAI, OpenRouter and other hosted models beside your local ones. These runs cost money, so start with `--limit` and set `--max-api-cost 5.00`. The run then stops launching new tasks once the reported cost reaches that many US dollars. The cap counts only the cost the provider reports. If it reports none, the cap never triggers.

[Hosted models](docs/HOSTED_MODELS.md) covers setup, keys and the ready-made OpenRouter profile.

## Adding tasks

Tasks are YAML files in `tasks/`. No Python is needed:

```yaml
- id: capital_germany
  category: knowledge
  prompt: "What is the capital of Germany? Answer with one word."
  scoring:
    type: exact
    answer: berlin
```

The [task guide](tasks/README.md) covers every field and scoring mode, example conversations, versioning, repeated attempts, datasets and judged tasks.

## All commands

`llm-bench --help` prints the same list.

**Choose what runs**

| Option | What it does |
|---|---|
| `--discover` or `--list-models` | List the models found, then stop |
| `--dry-run` | Check the task files and the server, without asking a model anything |
| `--model ID [ID ...]` | Only models whose ID contains this text |
| `--backend NAME` | Only this server type |
| `--category NAME` | Only this category |
| `--task ID [ID ...]` | Only these tasks |
| `--limit N` | Only the first N tasks in each category |
| `--exclude-before DATE` | Only tasks added on or after this date (YYYY-MM-DD), to avoid ones a model may have memorized. Tasks without a date are left out |
| `--config PATH` | Use another settings file |
| `--tasks-dir DIR` | Load tasks from another folder |
| `--no-autoload` | Don't ask LM Studio to load the model |
| `--allow-code-exec` | Run code written by the model. See the warning at the top |

**Control the run**

| Option | What it does |
|---|---|
| `--resume` | Skip tasks already in the newest results file |
| `--max-api-cost USD` | Stop starting new tasks at this reported cost |
| `--ci-threshold RATIO` | Exit with code 1 if the leaderboard core score is below this, such as `0.80` |
| `--judge-model MODEL` | Turn on the judge. Add `--judge-base-url` and `--judge-api-key` for one hosted elsewhere |
| `--arena` | Rank models in pairs |
| `--ab-thinking` | Run each task with thinking on and off (Ollama only) |
| `--audit-contamination` | Give models only the task IDs, and flag tasks whose solution they already know |

`--ab-thinking` and `--audit-contamination` have been checked against a simulated model, but not yet against a live one.

**Save and compare**

| Option | What it does |
|---|---|
| `--output DIR` | Save results somewhere other than `results/` |
| `--html-report [PATH]` | Also write a self-contained web page |
| `--pdf-report` | Also write a PDF. Needs `pip install -e ".[pdf]"` and `playwright install chromium` |
| `--report-from FILE [FILE ...]` | Rebuild the report from saved results |
| `--compare OLD NEW` | Compare two saved runs |
| `--compare-top N` | How many task changes to show. The default is 10 |

## Troubleshooting

**PowerShell says `run.py` exists but isn't recognized.** That is normal. PowerShell doesn't run files from the current folder by name alone. Use `llm-bench`, or `python .\run.py` with the same options (`python run.py` on macOS and Linux).

**`ModuleNotFoundError: No module named 'yaml'`.** Your active `python` isn't the one in this repo, or the package isn't installed. From the repo folder:

```powershell
deactivate  # ignore the error if nothing is active
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pip install -e .
llm-bench --dry-run
```

**You made your own virtual environment.** Skip the setup script and run `pip install -e .` in it.

## Guides

- [Task guide](tasks/README.md): write tasks and choose how they are scored
- [Hosted models](docs/HOSTED_MODELS.md): OpenAI, OpenRouter and cost limits
- [Contributing](CONTRIBUTING.md): add tasks, servers and scoring modes
- [Changelog](CHANGELOG.md): what changed in scoring and metrics
- [Backlog](BACKLOG.md): finished and planned improvements

## License

[MIT](LICENSE)
