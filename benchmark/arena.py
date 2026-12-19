"""
benchmark/arena.py — Subjective ELO Arena (Chatbot Arena-style pairwise comparison).

Pits two models against each other on the same prompt.  An LLM judge
declares a winner for each round, and ELO ratings are updated accordingly.

Usage (from run.py):
    python run.py --arena

How it works:
  1. For each task, send the same prompt to Model A and Model B.
  2. A judge LLM reads both responses (order randomised to reduce position bias).
  3. The judge outputs WINNER: A | B | TIE.
  4. ELO ratings are updated using the standard chess formula.
  5. After all rounds, a leaderboard table is printed.
"""
from __future__ import annotations

from collections import Counter
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich.table import Table
from rich import box

from benchmark.console import make_console
from benchmark.responses_api import usage_metadata
from benchmark.runner import ModelRunner
from benchmark.utils import strip_thinking

console = make_console()

# ── ELO engine ───────────────────────────────────────────────────────────────

_INITIAL_ELO = 1500
_K_FACTOR = 32


@dataclass
class ArenaPlayer:
    model_id: str
    backend_name: str
    elo: float = _INITIAL_ELO
    wins: int = 0
    losses: int = 0
    ties: int = 0
    history: list[dict] = field(default_factory=list)


def _expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))


def _update_elo(player_a: ArenaPlayer, player_b: ArenaPlayer, result: str):
    """
    Update ELO ratings for both players based on a match result.
    result: 'A', 'B', or 'TIE'
    """
    ea = _expected(player_a.elo, player_b.elo)
    eb = _expected(player_b.elo, player_a.elo)

    if result == "A":
        sa, sb = 1.0, 0.0
        player_a.wins += 1
        player_b.losses += 1
    elif result == "B":
        sa, sb = 0.0, 1.0
        player_a.losses += 1
        player_b.wins += 1
    else:  # TIE
        sa, sb = 0.5, 0.5
        player_a.ties += 1
        player_b.ties += 1

    player_a.elo += _K_FACTOR * (sa - ea)
    player_b.elo += _K_FACTOR * (sb - eb)


# ── Judge protocol ───────────────────────────────────────────────────────────

_ARENA_JUDGE_SYSTEM = (
    "You are a fair and impartial judge comparing two AI assistant responses.\n"
    "You will see a question and two responses labeled [A] and [B].\n"
    "Evaluate both on: accuracy, helpfulness, clarity, and depth.\n"
    "Think step by step, then on your LAST LINE output exactly one of:\n"
    "  WINNER: A\n"
    "  WINNER: B\n"
    "  WINNER: TIE\n"
    "Do NOT explain after the WINNER line."
)


def _sanitize_candidate_response(text: str) -> str:
    """Escape response delimiter tags so candidates cannot inject judge context."""
    return re.sub(
        r"<\s*(/?\s*response_[ab]\b[^>]*)(>)?",
        lambda m: f"&lt;{m.group(1)}{'&gt;' if m.group(2) else ''}",
        text,
        flags=re.IGNORECASE,
    )


def _judge_pair(
    prompt: str,
    response_a: str,
    response_b: str,
    judge_client,
    judge_model: str | None,
) -> tuple[str, str, float | None]:
    """
    Ask the judge to compare two responses.
    Returns (result, judge_reasoning, api_cost) where result is 'A', 'B',
    'TIE', or 'ERROR' (on judge API/parse failure), and api_cost is
    provider-reported spend when available.
    The display order is randomised, and the mapping is reversed in the result
    so position bias does not systematically favour one model.
    """
    # Randomise display order to combat position bias
    swap = random.random() < 0.5
    if swap:
        displayed_a, displayed_b = response_b, response_a
    else:
        displayed_a, displayed_b = response_a, response_b

    safe_a = _sanitize_candidate_response(displayed_a[:4000])
    safe_b = _sanitize_candidate_response(displayed_b[:4000])
    user_msg = (
        f"Question:\n<question>\n{prompt}\n</question>\n\n"
        f"Response [A]:\n<response_a>\n{safe_a}\n</response_a>\n\n"
        f"Response [B]:\n<response_b>\n{safe_b}\n</response_b>"
    )

    try:
        resp = judge_client.chat.completions.create(
            model=judge_model or "default",
            messages=[
                {"role": "system", "content": _ARENA_JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=512,
            timeout=90,
        )
        judge_text = resp.choices[0].message.content or ""
        judge_api_cost = usage_metadata(getattr(resp, "usage", None))["api_cost"]
    except Exception as exc:
        return "ERROR", f"Judge error: {exc}", None

    # Strip thinking/reasoning blocks so intermediate deliberations cannot trigger WINNER:
    clean_judge_text = strip_thinking(judge_text)
    lines = [ln.strip() for ln in clean_judge_text.split("\n") if ln.strip()]
    result = "ERROR"
    for ln in reversed(lines):
        m = re.search(r"\bWINNER:\s*(A|B|TIE)\b", ln, re.IGNORECASE)
        if m:
            raw = m.group(1).upper()
            if swap:
                # Un-swap: if judge said A wins but we swapped, real winner is B
                raw = {"A": "B", "B": "A"}.get(raw, raw)
            result = raw
            break

    return result, judge_text, judge_api_cost


def _unpack_judge_result(value) -> tuple[str, str, float | None, bool]:
    result = tuple(value)
    if len(result) == 2:
        winner, reasoning = result
        api_cost, explicit_failed = None, False
    elif len(result) == 3:
        winner, reasoning, api_cost = result
        explicit_failed = False
    else:
        winner, reasoning, api_cost, explicit_failed = result[:4]
    judge_failed = bool(explicit_failed) or winner not in {"A", "B", "TIE"}
    return winner, reasoning, api_cost, judge_failed


# ── Arena runner ─────────────────────────────────────────────────────────────

def run_arena(
    model_pairs: list[tuple],  # list of (ModelInfo, Backend)
    tasks: list[dict],
    bench_config: dict,
    judge_client,
    judge_model: str | None,
    no_autoload: bool = False,
    api_cost_budget=None,
) -> dict[str, ArenaPlayer]:
    """
    Run a round-robin arena: every pair of models competes on every task.
    Returns a dict of player_key -> ArenaPlayer with final ELO ratings.
    """
    if len(model_pairs) < 2:
        console.print("[red]Arena mode requires at least 2 models.[/red]")
        return {}

    id_counts = Counter(model_info.id for model_info, _ in model_pairs)

    # Create players and runners (disambiguate when backends share a model ID)
    players: dict[str, ArenaPlayer] = {}
    runners: dict[str, ModelRunner] = {}
    auto_load: dict[str, bool] = {}
    for model_info, backend in model_pairs:
        mid = model_info.id
        base_key = f"{mid} [{backend.name}]" if id_counts[mid] > 1 else mid
        player_key = base_key
        suffix = 2
        while player_key in players:
            player_key = f"{base_key} #{suffix}"
            suffix += 1

        players[player_key] = ArenaPlayer(model_id=mid, backend_name=backend.name)
        runners[player_key] = ModelRunner(backend, mid, bench_config)
        auto_load[player_key] = backend.config.get("auto_load", False) and not no_autoload

    player_keys = list(players.keys())
    total_matchups = len(tasks) * len(player_keys) * (len(player_keys) - 1) // 2
    completed = 0

    console.print(f"\n[bold]Arena Mode[/bold]  [dim]{len(player_keys)} models × {len(tasks)} tasks = {total_matchups} matchups[/dim]\n")

    for task in tasks:
        if api_cost_budget and api_cost_budget.exhausted:
            console.print(
                f"[yellow]Arena stopped before {task['id']} because API cost budget is exhausted "
                f"(${api_cost_budget.spent:.4f} / ${api_cost_budget.limit:.4f}).[/yellow]"
            )
            break

        # Pre-generate all responses for this task
        responses: dict[str, str] = {}
        for key in player_keys:
            # Ensure the model is loaded (critical for LM Studio auto-load)
            if auto_load[key]:
                runners[key].ensure_model_loaded()
            raw = runners[key].run_task(task)
            if api_cost_budget:
                api_cost_budget.add_result(raw)
            responses[key] = strip_thinking(raw.get("response", ""))

            if api_cost_budget and api_cost_budget.exhausted and len(responses) < len(player_keys):
                console.print(
                    f"[yellow]Arena stopped during {task['id']} because API cost budget is exhausted "
                    f"(${api_cost_budget.spent:.4f} / ${api_cost_budget.limit:.4f}).[/yellow]"
                )
                break

        if len(responses) < len(player_keys):
            break

        # Round-robin pairwise comparison
        stop_for_budget = False
        for i in range(len(player_keys)):
            for j in range(i + 1, len(player_keys)):
                key_a, key_b = player_keys[i], player_keys[j]
                result, reasoning, judge_api_cost, judge_failed = _unpack_judge_result(
                    _judge_pair(
                        prompt=task["prompt"],
                        response_a=responses[key_a],
                        response_b=responses[key_b],
                        judge_client=judge_client,
                        judge_model=judge_model,
                    )
                )
                if api_cost_budget:
                    api_cost_budget.add_result({"api_cost": judge_api_cost})
                    stop_for_budget = api_cost_budget.exhausted

                completed += 1
                if judge_failed:
                    match_record = {
                        "task_id": task["id"],
                        "opponent": key_b,
                        "result": "ERROR",
                        "error": reasoning,
                    }
                    if judge_api_cost is not None:
                        match_record["judge_api_cost"] = judge_api_cost
                    players[key_a].history.append(match_record)
                    players[key_b].history.append({**match_record, "opponent": key_a})
                    console.print(
                        f"  !  [dim]{task['id']:30s}[/dim]  "
                        f"{key_a[:25]:25s} vs {key_b[:25]:25s}  "
                        f"→ [red]JUDGE ERROR (ELO unchanged)[/red]  "
                        f"[dim]({completed}/{total_matchups})[/dim]"
                    )
                else:
                    _update_elo(players[key_a], players[key_b], result)
                    winner_label = key_a if result == "A" else (key_b if result == "B" else "TIE")

                    # Record match history
                    match_record = {
                        "task_id": task["id"],
                        "opponent": key_b,
                        "result": result,
                    }
                    if judge_api_cost is not None:
                        match_record["judge_api_cost"] = judge_api_cost
                    players[key_a].history.append(match_record)
                    players[key_b].history.append({
                        **match_record,
                        "opponent": key_a,
                        "result": {"A": "B", "B": "A"}.get(result, result),
                    })

                    icon = {"A": "🏆", "B": "🏆", "TIE": "🤝"}.get(result, "?")
                    console.print(
                        f"  {icon}  [dim]{task['id']:30s}[/dim]  "
                        f"{key_a[:25]:25s} vs {key_b[:25]:25s}  "
                        f"→ [bold]{winner_label[:30]}[/bold]  "
                        f"[dim]({completed}/{total_matchups})[/dim]"
                    )
                if stop_for_budget:
                    break
            if stop_for_budget:
                break

        if api_cost_budget and api_cost_budget.exhausted:
            console.print(
                f"[yellow]Arena stopped after {task['id']} because API cost budget is exhausted "
                f"(${api_cost_budget.spent:.4f} / ${api_cost_budget.limit:.4f}).[/yellow]"
            )
            break

    return players


def print_arena_leaderboard(players: dict[str, ArenaPlayer]):
    """Print a sorted ELO leaderboard."""
    if not players:
        return

    console.print("\n")
    console.rule("[bold white]ARENA LEADERBOARD[/bold white]")

    t = Table(box=box.ROUNDED, title="ELO Ratings", show_lines=True)
    t.add_column("Rank", style="bold", justify="center", width=6)
    t.add_column("Model", style="cyan", min_width=30)
    t.add_column("Backend", style="dim", min_width=12)
    t.add_column("ELO", style="bold", justify="center", min_width=8)
    t.add_column("W", style="green", justify="center", width=5)
    t.add_column("L", style="red", justify="center", width=5)
    t.add_column("T", style="yellow", justify="center", width=5)
    t.add_column("Win Rate", justify="center", min_width=10)

    sorted_players = sorted(players.values(), key=lambda p: p.elo, reverse=True)
    for rank, p in enumerate(sorted_players, 1):
        total = p.wins + p.losses + p.ties
        win_rate = f"{p.wins / total * 100:.0f}%" if total > 0 else "—"
        t.add_row(
            str(rank),
            p.model_id,
            p.backend_name,
            f"{p.elo:.0f}",
            str(p.wins),
            str(p.losses),
            str(p.ties),
            win_rate,
        )

    console.print(t)


def arena_results_payload(players: dict[str, ArenaPlayer]) -> dict:
    """Convert arena players into a JSON-serialisable payload."""
    sorted_players = sorted(players.values(), key=lambda p: (-p.elo, p.model_id, p.backend_name))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "initial_elo": _INITIAL_ELO,
        "k_factor": _K_FACTOR,
        "leaderboard": [
            {
                "rank": rank,
                "model_id": player.model_id,
                "backend": player.backend_name,
                "elo": round(player.elo, 2),
                "wins": player.wins,
                "losses": player.losses,
                "ties": player.ties,
                "matches": player.wins + player.losses + player.ties,
                "win_rate": (
                    player.wins / (player.wins + player.losses + player.ties)
                    if (player.wins + player.losses + player.ties)
                    else None
                ),
            }
            for rank, player in enumerate(sorted_players, 1)
        ],
        "history": {
            model_id: player.history
            for model_id, player in sorted(players.items())
        },
    }


def save_arena_results(players: dict[str, ArenaPlayer], output_dir: str | Path) -> Path | None:
    """Persist an arena leaderboard and match history as JSON."""
    if not players:
        return None

    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"arena_{ts}.json"
    path.write_text(json.dumps(arena_results_payload(players), indent=2), encoding="utf-8")
    console.print(f"\nArena JSON → [cyan]{path}[/cyan]")
    return path
