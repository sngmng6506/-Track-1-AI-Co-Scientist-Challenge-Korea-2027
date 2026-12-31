"""Generic paired best-of-k evaluation summaries. No evaluator or device model.

The caller supplies the score *after* applying its chosen scoring rule and a
separate feasibility flag. An infeasible candidate contributes zero. The
same seed label is not proof of identical random draws: optionally provide a
verified tape_id (e.g. a digest of the actual common random variates). This
module never generates random draws or computes hidden competition scores.
"""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean, stdev
from typing import Iterable, Mapping, Sequence

MAX_DRAWS_PER_CALL = 2000


def validate_call_draws(draws: int, *, official_size: bool = False) -> int:
    """Validate one call only. Repeating calls does not consume a global quota.

    Set official_size for an evaluation intended to match the published
    2,000-sample protocol. It does not validate the hidden seed or evaluator.
    """
    if isinstance(draws, bool) or not isinstance(draws, int):
        raise ValueError("draws must be an integer")
    if not 1 <= draws <= MAX_DRAWS_PER_CALL:
        raise ValueError("each call must request 1..2000 draws")
    if official_size and draws != MAX_DRAWS_PER_CALL:
        raise ValueError("official-size comparisons require 2000 draws per call")
    return draws


@dataclass(frozen=True)
class Observation:
    arm: str
    seed: int
    candidate: str
    draws: int
    feasible: bool
    score: float | None
    tape_id: str | None = None


def _name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"invalid {name}")
    return value


def _score(obs: Observation) -> float:
    if type(obs.feasible) is not bool:
        raise ValueError("feasible must be a bool; missing evaluations are not failures")
    if obs.score is not None:
        if isinstance(obs.score, bool) or not isinstance(obs.score, (int, float)):
            raise ValueError("score must be numeric")
        if not isfinite(obs.score) or obs.score < 0:
            raise ValueError("score must be finite and nonnegative")
    if obs.feasible and obs.score is None:
        raise ValueError("feasible candidate must have a score")
    return float(obs.score) if obs.feasible else 0.0


def _se(values: Sequence[float]) -> float | None:
    return stdev(values) / sqrt(len(values)) if len(values) > 1 else None


def compare_portfolios(
    observations: Iterable[Observation],
    portfolios: Mapping[str, Sequence[str]],
    *,
    reference: str,
    expected_k: int = 5,
    official_size: bool = True,
    require_tape: bool = False,
    expected_seeds: Sequence[int] | None = None,
) -> dict:
    """Compare fixed candidate sets by matching seeds, never silently dropping rows.

    All arms must contain exactly expected_k candidates (up to five), and
    every arm/candidate must have one completed observation for each seed.
    If require_tape is true, every observation for a seed must carry the same
    nonempty tape_id. This checks metadata consistency, not tape authenticity.

    Means and standard errors refer to repeated seeds for fixed candidates,
    not the official score of a single hidden seed or population uncertainty.
    Supply expected_seeds to catch a seed omitted from *every* arm.
    Seed-level SE requires independent, representative seeds to be meaningful.
    """
    if isinstance(expected_k, bool) or not isinstance(expected_k, int) or not 1 <= expected_k <= 5:
        raise ValueError("expected_k must be 1..5")
    if len(portfolios) < 2 or reference not in portfolios:
        raise ValueError("need at least two arms including reference")
    frozen = {}
    for arm, candidates in portfolios.items():
        _name(arm, "arm")
        if isinstance(candidates, (str, bytes)):
            raise ValueError("candidates must be a sequence of IDs")
        candidates = tuple(_name(c, "candidate") for c in candidates)
        if len(candidates) != expected_k or len(set(candidates)) != expected_k:
            raise ValueError("each arm needs exactly k distinct candidates")
        frozen[arm] = candidates
    rows = {}
    seeds = set()
    tapes = {}
    sizes = set()
    for obs in observations:
        if not isinstance(obs, Observation):
            raise ValueError("expected Observation")
        if obs.arm not in frozen or obs.candidate not in frozen[obs.arm]:
            raise ValueError("unexpected arm or candidate")
        if isinstance(obs.seed, bool) or not isinstance(obs.seed, int) or obs.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        validate_call_draws(obs.draws, official_size=official_size)
        sizes.add(obs.draws)
        if obs.tape_id is not None:
            _name(obs.tape_id, "tape_id")
        if require_tape and obs.tape_id is None:
            raise ValueError("verified tape metadata required")
        if obs.seed in tapes and tapes[obs.seed] != obs.tape_id:
            raise ValueError("inconsistent tape metadata for seed")
        tapes[obs.seed] = obs.tape_id
        key = (obs.arm, obs.seed, obs.candidate)
        if key in rows:
            raise ValueError("duplicate observation")
        rows[key] = (_score(obs), obs.feasible)
        seeds.add(obs.seed)
    if not seeds:
        raise ValueError("no observations")
    if expected_seeds is not None:
        planned = tuple(expected_seeds)
        if not planned or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in planned):
            raise ValueError("invalid expected seed list")
        if len(set(planned)) != len(planned) or set(planned) != seeds:
            raise ValueError("observed seeds differ from the frozen seed plan")
    if len(sizes) != 1:
        raise ValueError("all calls must use the same sample count")
    seeds = sorted(seeds)
    per_seed = {}
    feasible_counts = {}
    for arm, candidates in frozen.items():
        best = []
        count = []
        for seed in seeds:
            try:
                values = [rows[arm, seed, c] for c in candidates]
            except KeyError as exc:
                raise ValueError("incomplete paired seed/candidate grid") from exc
            count.append(sum(ok for _, ok in values))
            best.append(max(v for v, _ in values))
        per_seed[arm] = best
        feasible_counts[arm] = count
    baseline = per_seed[reference]
    summary = {}
    for arm, scores in per_seed.items():
        delta = [a - b for a, b in zip(scores, baseline)]
        summary[arm] = {
            "mean_best": mean(scores),
            "se_best": _se(scores),
            "any_feasible_rate": mean(n > 0 for n in feasible_counts[arm]),
            "mean_feasible_count": mean(feasible_counts[arm]),
            "mean_paired_delta": mean(delta),
            "se_paired_delta": _se(delta),
            "wins": sum(d > 0 for d in delta),
            "ties": sum(d == 0 for d in delta),
            "losses": sum(d < 0 for d in delta),
        }
    return {
        "reference": reference,
        "seed_count": len(seeds),
        "draws_per_call": sizes.pop(),
        "tape_metadata_complete": all(tapes[s] is not None for s in seeds),
        "summary": summary,
        "per_seed_best": {s: {a: per_seed[a][i] for a in frozen} for i, s in enumerate(seeds)},
    }
