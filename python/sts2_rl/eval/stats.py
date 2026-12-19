"""Evaluation statistics, paired McNemar comparison, encounter diagnostics, and report DTOs."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from ..observation import RunOutcome
from ..reward import EncounterRecord, EpisodeSummary
from ..vocab import VocabTable


def wilson_interval(wins: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def _mcnemar_exact_pvalue(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    z = max(0.0, abs(b - c) - 1.0) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2.0))


@dataclass(frozen=True)
class PairedComparisonReport:
    common_seeds: int
    wins_a: int
    wins_b: int
    win_rate_a: float
    win_rate_b: float
    ci_a: tuple[float, float]
    ci_b: tuple[float, float]
    a_won_b_lost: int
    b_won_a_lost: int
    net_delta: float
    p_value: float


@dataclass(frozen=True)
class EncounterDiagnostics:
    encounter_id: int
    encounter_key: str
    encounters_seen: int
    clears: int
    deaths: int
    death_rate: float
    mean_hp_loss: float
    mean_hp_loss_ratio: float
    max_hp_loss: int
    mean_steps: float
    excess_hp_loss_ratio: float


@dataclass(frozen=True)
class EvalReport:
    num_episodes: int
    character: str
    ascension: int
    greedy: bool
    temperature: float
    win_rate: float
    mean_floor: float
    median_floor: float
    max_floor: int
    mean_act: float
    mean_reward: float
    mean_steps: float
    mean_combats_cleared: float
    stalled_episodes: int
    elapsed_sec: float
    episodes: tuple[EpisodeSummary, ...]
    win_rate_ci_low: float = 0.0
    win_rate_ci_high: float = 0.0
    encounter_breakdown: tuple[EncounterDiagnostics, ...] = ()
    death_by_screen: dict[str, int] = field(default_factory=dict)
    stall_by_screen: dict[str, int] = field(default_factory=dict)
    free_rewards_skipped: int = 0

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for ep in d["episodes"]:  # type: ignore[union-attr]
            ep["outcome"] = RunOutcome(ep["outcome"]).name
            ep["last_screen"] = ep["last_screen"].name if hasattr(ep["last_screen"], "name") else str(ep["last_screen"])
        return d


@dataclass(frozen=True)
class AscensionLadderLevel:
    ascension: int
    passed: bool
    report: EvalReport


@dataclass(frozen=True)
class AscensionLadderReport:
    character: str
    start_ascension: int
    max_ascension: int
    advance_threshold: float
    highest_cleared_ascension: int | None
    levels: tuple[AscensionLadderLevel, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "character": self.character,
            "start_ascension": self.start_ascension,
            "max_ascension": self.max_ascension,
            "advance_threshold": self.advance_threshold,
            "highest_cleared_ascension": self.highest_cleared_ascension,
            "levels": [{"ascension": lvl.ascension, "passed": lvl.passed, "report": lvl.report.to_dict()} for lvl in self.levels],
        }


def write_games_jsonl(report: EvalReport, path: Path) -> Path:
    """Write one JSON line per evaluated seed for reproducible paired model comparison."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ep in report.episodes:
            fh.write(json.dumps({
                "seed": ep.seed, "character": ep.character, "ascension": ep.ascension,
                "won": ep.outcome == RunOutcome.VICTORY, "outcome": ep.outcome.name,
                "final_floor": ep.final_floor, "final_act": ep.final_act, "steps": ep.steps,
                "total_reward": round(ep.total_reward, 5), "stalled": ep.stalled,
            }, ensure_ascii=False) + "\n")
    return path


def compare_eval_jsonl(path_a: Path, path_b: Path) -> PairedComparisonReport:
    """Compare two models on identical seeds from their games.jsonl logs."""
    def _load(p: Path) -> dict[int, bool]:
        return {int(row["seed"]): bool(row["won"]) for line in p.read_text(encoding="utf-8").splitlines() if line.strip() for row in (json.loads(line),)}

    a_map, b_map = _load(path_a), _load(path_b)
    common = sorted(set(a_map) & set(b_map))
    if not common:
        raise ValueError("no overlapping seeds between evaluation logs")
    wins_a = sum(1 for s in common if a_map[s])
    wins_b = sum(1 for s in common if b_map[s])
    a_only = sum(1 for s in common if a_map[s] and not b_map[s])
    b_only = sum(1 for s in common if b_map[s] and not a_map[s])
    n = len(common)
    return PairedComparisonReport(
        common_seeds=n, wins_a=wins_a, wins_b=wins_b,
        win_rate_a=wins_a / n, win_rate_b=wins_b / n,
        ci_a=wilson_interval(wins_a, n), ci_b=wilson_interval(wins_b, n),
        a_won_b_lost=a_only, b_won_a_lost=b_only,
        net_delta=(wins_a - wins_b) / n, p_value=_mcnemar_exact_pvalue(a_only, b_only),
    )


def aggregate_encounter_diagnostics(
    episodes: Sequence[EpisodeSummary], vocab: VocabTable | None = None
) -> tuple[EncounterDiagnostics, ...]:
    """Aggregate per-encounter HP loss, death rate, and excess damage vs per-act baseline."""
    by_encounter: dict[int, list[EncounterRecord]] = defaultdict(list)
    act_ratios: dict[int, list[float]] = defaultdict(list)
    for ep in episodes:
        for rec in ep.encounters:
            by_encounter[rec.encounter_id].append(rec)
            act_ratios[rec.act_index].append(rec.hp_loss_ratio)

    act_baseline = {act: statistics.fmean(vals) for act, vals in act_ratios.items() if vals}
    rows: list[EncounterDiagnostics] = []
    for enc_id, recs in by_encounter.items():
        seen = len(recs)
        deaths = sum(1 for r in recs if r.died)
        mean_ratio = statistics.fmean(r.hp_loss_ratio for r in recs)
        baseline = statistics.fmean(act_baseline.get(r.act_index, mean_ratio) for r in recs)
        rows.append(EncounterDiagnostics(
            encounter_id=enc_id,
            encounter_key=vocab.get_key(enc_id) if vocab is not None else f"ENCOUNTER#{enc_id}",
            encounters_seen=seen,
            clears=sum(1 for r in recs if r.cleared),
            deaths=deaths,
            death_rate=deaths / seen,
            mean_hp_loss=statistics.fmean(r.hp_loss for r in recs),
            mean_hp_loss_ratio=mean_ratio,
            max_hp_loss=max(r.hp_loss for r in recs),
            mean_steps=statistics.fmean(r.steps for r in recs),
            excess_hp_loss_ratio=mean_ratio - baseline,
        ))
    rows.sort(key=lambda r: (r.deaths, r.death_rate, r.mean_hp_loss_ratio, r.encounters_seen), reverse=True)
    return tuple(rows)
