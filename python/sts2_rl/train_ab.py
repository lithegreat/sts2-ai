"""Compare training variants from one checkpoint: throughput sweeps and learning A/B runs.

Every variant is a separate ``spire.train`` run that resumes the same checkpoint with the base run's ``config.json``
plus its own dot-path overrides, so nothing but the listed keys differs. The base run is never written to.

    # throughput (a few minutes each)
    python -m sts2_rl.train_ab --base-run artifacts/runs/<run> --tag thr --duration-s 420 --warmup-s 180 \
        --variant base --variant mt8k:learner.micro_tokens=8192

    # learning A/B (hours each), then a blind eval of every result on the fixed panel
    python -m sts2_rl.train_ab --base-run artifacts/runs/<run> --tag ab --duration-s 7200 --eval-games 200 \
        --variant base --variant guided:ppo.shaping_end_scale=0.3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .coop_config import apply_dot_overrides
from .spirenet_common import DEFAULT_LOC_JSON, REPO_ROOT, SPIRENET_PY
from .spirenet_coop_autopilot import EVAL_PANEL_SEED_OFFSET, _normal_episodes, _read_jsonl

TOP_LEVEL_KEYS = ("topology",)


def variant_config(base: dict[str, Any], *, run_root: Path, name: str, duration_s: float,
                   overrides: list[str]) -> dict[str, Any]:
    cfg = {**base, "run_name": name, "run_root": str(run_root), "duration_s": duration_s, "max_updates": None,
           "resume_from": ""}
    nested = []
    for item in overrides:
        key, _, raw = item.partition("=")
        if key in TOP_LEVEL_KEYS:
            cfg[key] = raw
        else:
            nested.append(item)
    # config.json omits options at their defaults; allow overriding those too
    ppo = {
        "seat_distil_dir": "",
        "seat_distil_coef": 0.0,
        "seat_distil_rows": 256,
        "seat_distil_every": 4,
        "shaping_end_scale": 1.0,
        "shaping_fade_updates": 0,
        "ent_coef_seat_scaled": False,
        "recompute_values": False,
        "epochs": 1,
        "lr_schedule": "constant",
        "warmup_updates": 0,
        "total_updates": 0,
        "min_lr_frac": 0.25,
        "role_control_lr_mult": 1.0,
    }
    cfg["ppo"] = {**ppo, **cfg["ppo"]}
    cfg["learner"] = {
        "confident_unbiased_mode": "off",
        "confident_policy_only": False,
        "acting_weights": "ema",
        "pipeline_prepare": False,
        **cfg["learner"],
    }
    if "hard_case" in cfg and isinstance(cfg["hard_case"], dict):
        cfg["hard_case"] = {
            "rare_fork_prob": 0.0,
            "rare_fork_top_frac": 0.0,
            "rare_fork_bank_size": 4,
            "rloo_alpha": 0.0,
            "rloo_sibling_barrier": False,
            **cfg["hard_case"],
        }
    return apply_dot_overrides(cfg, nested)


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def summarize_run(run_dir: Path, *, warmup_s: float) -> dict[str, Any]:
    """Steady-state throughput and sampled win rate after ``warmup_s`` from the learner being ready."""
    rows = _read_jsonl(run_dir / "metrics.jsonl")
    ready = [r["t"] for r in rows if r.get("what") == "learner_ready"]
    if not ready:
        return {"ok": False}
    t0 = ready[0] + warmup_s
    late = [r for r in rows if r.get("t", 0.0) >= t0]
    learner = [r for r in late if r.get("kind") == "learner"]
    train = [r for r in late if r.get("kind") == "train" and r.get("decisions_per_s")]
    gpu = [g for r in rows if r.get("kind") == "gpu" for g in r.get("gpus", [])]
    out: dict[str, Any] = {"ok": len(learner) >= 2, "updates": len(learner)}
    if len(learner) >= 2:
        span = learner[-1]["t"] - learner[0]["t"]
        out["trained_samples_per_s"] = round(sum(r["samples"] for r in learner[1:]) / span, 1)
        out["update_s"] = round(span / (len(learner) - 1), 2)
        for k in ("time_train", "wait_s", "staleness_mean", "approx_kl", "first_minibatch_kl", "explained_variance"):
            vals = [r[k] for r in learner if isinstance(r.get(k), (int, float))]
            if vals:
                out[k] = round(statistics.median(vals), 4)
        kept_vals = [r["kept"] / r["samples"] for r in learner if r.get("samples") and r.get("kept") is not None]
        if kept_vals:
            out["kept_ratio"] = round(statistics.median(kept_vals), 4)
        macro_evs = []
        for r in learner:
            evk = r.get("explained_variance_by_kind")
            if isinstance(evk, dict):
                ms = [float(evk[k]) for k in ("MAP", "CARD_REWARD", "EVENT", "SHOP", "REST") if isinstance(evk.get(k), (int, float))]
                if ms:
                    macro_evs.append(statistics.mean(ms))
        if macro_evs:
            out["ev_macro"] = round(statistics.median(macro_evs), 4)
        rloo_g = [r["rloo_groups"] for r in learner if isinstance(r.get("rloo_groups"), (int, float))]
        if rloo_g:
            out["rloo_groups_mean"] = round(statistics.mean(rloo_g), 2)
        distil = [r["seat_distil"] for r in learner if r.get("seat_distil", {}).get("rows")]
        if distil:
            n = max(1, len(distil) // 5)
            out["distil_kl_first_last"] = [round(statistics.mean(d["kl"] for d in part), 4)
                                           for part in (distil[:n], distil[-n:])]
            out["distil_ms"] = round(statistics.median(d["ms"] for d in distil))
    if train:
        out["decisions_per_s"] = round(statistics.median(r["decisions_per_s"] for r in train), 1)
        out["actor_latency_ms_p50"] = round(statistics.median(r["actor_latency_ms_p50"] for r in train), 1)
    if gpu:
        out["gpu_mem_peak_mb"] = max(g["mem_used_mb"] for g in gpu)
    done = [e for e in _normal_episodes(_read_jsonl(run_dir / "episodes.jsonl"))
            if e.get("t", 0.0) >= t0 and e.get("result") in ("win", "loss") and e.get("ascension") == 10]
    wins = sum(e["result"] == "win" for e in done)
    out["normal_a10"] = {"games": len(done), "wins": wins, "win_rate": round(wins / max(1, len(done)), 4),
                         "ci95": [round(x, 4) for x in wilson(wins, len(done))]}
    return out


def run_variant(base_cfg: dict[str, Any], base_run: Path, checkpoint: Path, *, run_root: Path, tag: str, name: str,
                overrides: list[str], duration_s: float) -> Path:
    run_name = f"{tag}-{name}"
    run_dir = run_root / run_name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; pick another --tag")
    (run_dir / "ckpt").mkdir(parents=True)
    cfg = variant_config(base_cfg, run_root=run_root, name=run_name, duration_s=duration_s, overrides=overrides)
    cfg_path = run_dir / "ab_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shutil.copy2(checkpoint, run_dir / "ckpt" / "latest.pt")
    if (base_run / "sampling.json").exists():
        shutil.copy2(base_run / "sampling.json", run_dir / "sampling.json")
    env = {**os.environ, "PYTHONUTF8": "1", "SPIREHOST_LOCALIZATION": str(DEFAULT_LOC_JSON),
           "PYTHONPATH": os.pathsep.join([str(SPIRENET_PY), str(Path(__file__).resolve().parents[1])])}
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(REPO_ROOT / "artifacts" / "torch_compile_cache"))
    with (run_dir / "stdout.log").open("wb") as fh:
        code = subprocess.call([sys.executable, "-B", "-m", "spire.train", "--config", str(cfg_path), "--resume"],
                               cwd=str(SPIRENET_PY), env=env, stdout=fh, stderr=subprocess.STDOUT)
    if code:
        print(f"{run_name}: spire.train exited with {code}, see {run_dir / 'stdout.log'}", flush=True)
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Throughput sweep / learning A/B of training variants from one checkpoint.")
    ap.add_argument("--base-run", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Default: <base-run>/ckpt/latest.pt")
    ap.add_argument("--run-root", type=Path, default=None, help="Default: <base-run>/../ab")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variant", action="append", required=True, metavar="NAME[:key=value,...]",
                    help="Overrides are separated by ';' or ',' (use ';' when a value contains commas).")
    ap.add_argument("--duration-s", type=float, required=True, help="Training time per variant, host start-up included.")
    ap.add_argument("--warmup-s", type=float, default=600.0, help="Skipped after start: early games are mostly short losses.")
    ap.add_argument("--eval-games", type=int, default=0)
    ap.add_argument("--eval-workers", type=int, default=48)
    ap.add_argument("--party-mode", choices=("mixed", "2p", "4p"), default="2p")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="Keep each variant's ckpt/*.pt (about 1 GB or more per variant) after its results are written.")
    args = ap.parse_args()

    base_run = args.base_run.resolve()
    run_root = (args.run_root or base_run.parent / "ab").resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    checkpoint = (args.checkpoint or base_run / "ckpt" / "latest.pt").resolve()
    base_cfg = json.loads((base_run / "config.json").read_text(encoding="utf-8"))
    report_path = run_root / f"{args.tag}.json"
    report: dict[str, Any] = {"checkpoint": str(checkpoint), "duration_s": args.duration_s, "variants": {}}
    for spec in args.variant:
        name, _, raw = spec.partition(":")
        overrides = [x for x in raw.split(";" if ";" in raw else ",") if x]
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {overrides or 'base config'}", flush=True)
        run_dir = run_variant(base_cfg, base_run, checkpoint, run_root=run_root, tag=args.tag, name=name,
                              overrides=overrides, duration_s=args.duration_s)
        res = {"overrides": overrides, **summarize_run(run_dir, warmup_s=args.warmup_s)}
        if args.eval_games and res["ok"]:
            out = run_dir / "eval.json"
            subprocess.run([sys.executable, "-m", "sts2_rl.spirenet_coop_autopilot", "--eval-only", "--party-mode",
                            args.party_mode, "--eval-device", "cuda", "--checkpoint", str(run_dir / "ckpt" / "latest.pt"),
                            "--eval-games", str(args.eval_games), "--eval-workers", str(args.eval_workers),
                            "--eval-seed-offset", str(EVAL_PANEL_SEED_OFFSET), "--eval-out", str(out)], check=True)
            res["eval"] = {k: v for k, v in json.loads(out.read_text(encoding="utf-8")).items() if k != "details"}
        report["variants"][name] = res
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(res), flush=True)
        if res["ok"] and not args.keep_checkpoints:  # a failed variant keeps its crash checkpoint for debugging
            for path in (run_dir / "ckpt").glob("*.pt"):
                path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
