"""Refit the win / floors-remaining head of a co-op checkpoint on complete multi-seat games.

SpireNet-Universal masked those labels for long episodes, so its head is unusable with several seats. Only
``aux_head`` is trained, on features of the frozen network: actions and values do not change.

``collect`` plays greedy games and stores sampled trunk features with the game's outcome; ``fit`` trains the
head on them and writes a new checkpoint.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from .spirenet_common import (
    ALL_ROLES,
    DEFAULT_LOC_JSON,
    EVAL_SEED_BASE,
    HOST_VOCAB_DIR,
    REPO_ROOT,
    SPIRENET_PY,
    default_real_host_config,
)

DEFAULT_CKPT = REPO_ROOT / "third_party" / "spirenet-universal" / "weights" / "UNIVERSAL-distill-u3734-291M-ema.pt"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "outcome_heads"
OLD_VOCAB_DIR = REPO_ROOT / "third_party" / "spire-advisor" / "vocab"
ASCENSIONS, ASCENSION_WEIGHTS = (10, 5, 0), (70, 15, 15)
SHARD_GAMES = 200


def _load(checkpoint: Path, device: str, out_dir: Path) -> tuple[Any, Any, int, dict[str, Any]]:
    """The network on the simulator's vocabulary; an older-vocabulary checkpoint is migrated into ``out_dir``."""
    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    os.environ["SPIREHOST_LOCALIZATION"] = str(DEFAULT_LOC_JSON)
    import torch
    from spire.evalpanel import load_policy_net
    from spire.vocab import Vocab
    from spire.vocab_migration import migrate_checkpoint_vocab

    host_vocab, host_catalog = HOST_VOCAB_DIR / "vocab.json", HOST_VOCAB_DIR / "catalog.json"
    extra = torch.load(checkpoint, map_location="cpu", weights_only=True)["extra"]
    if extra["vocab_hash"] != Vocab.load(host_vocab).hash:
        migrated = out_dir / f"{checkpoint.stem}-host-vocab.pt"
        if not migrated.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            migrate_checkpoint_vocab(checkpoint, migrated, old_vocab_path=OLD_VOCAB_DIR / "vocab.json",
                                     old_catalog_path=OLD_VOCAB_DIR / "catalog.json",
                                     new_vocab_path=host_vocab, new_catalog_path=host_catalog)
        checkpoint = migrated
    net, tok, version, extra = load_policy_net(checkpoint, device=device, weights="ema",
                                               vocab_path=host_vocab, catalog_path=host_catalog)
    if tok.config.removal_rule:
        # The removal rule's rating table is tied to the upstream vocabulary. The new one only appends entries,
        # so the same ratings stay valid under its hash.
        table = json.loads((SPIRENET_PY / "configs" / tok.config.removal_ratings).read_text(encoding="utf-8"))
        assert table["vocab_hash"] in (extra["vocab_hash"], Vocab.load(OLD_VOCAB_DIR / "vocab.json").hash)
        table["vocab_hash"] = Vocab.load(host_vocab).hash
        out_dir.mkdir(parents=True, exist_ok=True)
        ratings = out_dir / "removal-ratings.json"
        ratings.write_text(json.dumps(table), encoding="utf-8")
        tok.config = dataclasses.replace(tok.config, removal_ratings=str(ratings))
    return net, tok, version, extra


def _jobs(games_per_party: int, rng_seed: int, vocab: Any, parties: tuple[int, ...] = (2, 3, 4),
          ascension: int | None = None, first_id: int = 0) -> list[Any]:
    """A deterministic job list that alternates the party sizes, so partial data stays balanced."""
    import numpy as np
    from spire.actor import EpisodeJob, parse_lineup, random_seed

    rng = random.Random(rng_seed)
    seed_rng = np.random.default_rng(rng_seed)
    jobs = []
    for i in range(games_per_party * len(parties)):
        lineup = "+".join(sorted(rng.choices(ALL_ROLES, k=parties[i % len(parties)])))
        level = rng.choices(ASCENSIONS, ASCENSION_WEIGHTS)[0] if ascension is None else ascension
        jobs.append(EpisodeJob(parse_lineup(lineup, vocab), lineup, level, random_seed(seed_rng), str(first_id + i)))
    return jobs


def _completed_shards(directory: Path) -> list[Path]:
    """Completed shard files in sorted order, excluding partial ``.tmp.npz`` writes."""
    return [p for p in sorted(directory.glob("shard*.npz")) if not p.name.endswith(".tmp.npz")]


def _next_shard_index(directory: Path) -> int:
    """Next unused shard index so resuming never overwrites an existing shard."""
    indices = [int(s) for p in _completed_shards(directory) if (s := p.stem.removeprefix("shard")).isdigit()]
    return max(indices, default=-1) + 1


def _done_game_ids(directory: Path) -> set[str]:
    import numpy as np

    done: set[str] = set()
    for shard in _completed_shards(directory):
        with np.load(shard) as data:
            done.update(str(j) for j in data["game_ids"])
    return done


def _disruption(rng_seed: int, game_id: str) -> tuple[int, int, float, float]:
    """(first floor, floor after the last, share of random actions, team HP to stop at) of one disadvantaged game."""
    rng = random.Random(f"{rng_seed}:{game_id}")
    start = rng.randint(1, 30)
    return start, start + rng.randint(5, 20), rng.uniform(0.3, 1.0), rng.uniform(0.15, 0.6)


def collect(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    net, tok, version, extra = _load(args.checkpoint, "cuda", args.out)
    from spire.actor import Actor, ActorConfig, JobList, TorchPolicy
    from spire.rewards import team_hp_fraction
    from spire.schema import G, Table
    from spire.train import HostSection, make_hosts

    split = f"{args.split}_low" if args.disrupt else args.split
    out_dir: Path = args.out / split
    out_dir.mkdir(parents=True, exist_ok=True)
    done = _done_game_ids(out_dir)
    # Evaluation-domain seeds only for the held-out report, never for fitting. Each extra batch has its own
    # seed stream and game ids.
    rng_seed = (EVAL_SEED_BASE + 77 if args.split == "eval" else 20261226) + args.extra_batch
    jobs = [j for j in _jobs(args.games_per_party, rng_seed, tok.vocab, tuple(args.parties), args.ascension,
                             args.extra_batch * 1_000_000) if j.seed_id not in done]
    if not jobs:
        print("all games are already collected")
        return

    rf = int(extra["actor_reset_flags"])
    workers = max(1, min(args.workers, len(jobs)))
    log_dir = args.out / "host-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hosts = make_hosts(
        HostSection(real=True, real_config=str(default_real_host_config(search=False)), envs_per_actor=workers,
                    start_timeout=360.0, reset_timeout=90.0, step_timeout=90.0, transport="stdio"),
        workers, seed=rng_seed, log_dir=log_dir, name=f"heads-{split}")
    # Every cached CUDA graph keeps its own GPU memory; upstream's 160 nearly filled a 12 GB card.
    policy = TorchPolicy(net, tok, mode="greedy", use_graphs=True, max_graphs=args.max_graphs, compile_model=False,
                         version=version)

    sampler = random.Random(rng_seed)
    disrupt_rng = random.Random(rng_seed + 1)
    hurt: set[tuple[int, int]] = set()  # (env, episode) whose team HP already fell to the target

    def disrupt(env_id: int, frame: Any, sample: Any, scores: Any, banned: Any) -> int | None:
        start, end, share, hp_target = _disruption(rng_seed, actor.envs[env_id].job.seed_id)
        if not start <= frame.gvals[G.TOTAL_FLOOR] < end:
            return None
        # Random combat play only until the team is hurt enough (random until the end just wipes it); random
        # choices outside combat last the whole stretch and leave a weaker deck that resting does not undo.
        if frame.gvals[G.IN_COMBAT]:
            game = (env_id, frame.episode_id)
            if game in hurt or team_hp_fraction(frame.table(Table.SEATS)) <= hp_target:
                hurt.add(game)
                return None
        if disrupt_rng.random() >= share:
            return None
        legal = [a for a in np.flatnonzero(np.isfinite(scores)).tolist() if a not in banned]
        return disrupt_rng.choice(legal) if legal else None
    pending: list[tuple[int, Any, int, int, int]] = []  # (env, sample, floor, chosen action, episode)
    open_games: dict[int, list[tuple[Any, Any, int, int]]] = {}  # env -> (features, original head, floor, episode)
    shard: dict[str, list[Any]] = {k: [] for k in
                                   ("g", "orig", "floor", "win", "final_floor", "party", "asc", "game", "game_ids")}
    stats = {"games": 0, "wins": 0, "dropped": 0, "decisions": 0, "checked": 0, "matched": 0}
    shard_index = _next_shard_index(out_dir)
    captured: list[Any] = []
    actor: Any = None

    def extract() -> None:
        if not pending:
            return
        hook = net.aux_head.register_forward_pre_hook(lambda _m, inputs: captured.append(inputs[0].detach()))
        try:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                batch = tok.collate([p[1] for p in pending])
                out = net({k: v.to("cuda") for k, v in batch.items()})
        finally:
            hook.remove()
        features = captured.pop().float().cpu().numpy().astype(np.float16)
        orig = torch.stack((out["pwin_logit"], out["floors_pred"], out["hp_pred"]), 1).float().cpu().numpy()
        chosen = out["logits"].float().argmax(1).cpu().tolist()
        for i, (env_id, _, floor, action, episode) in enumerate(pending):
            stats["checked"] += 1
            stats["matched"] += chosen[i] == action
            samples = open_games.setdefault(env_id, [])
            # A game lost to a host error may end without a record: do not carry it into the next one.
            if samples and (samples[-1][3] != episode or floor < samples[-1][2]):
                samples.clear()
            samples.append((features[i], orig[i], floor, episode))
        pending.clear()

    def on_decision(env_id: int, frame: Any, action: int) -> None:
        stats["decisions"] += 1
        env = actor.envs[env_id]
        # Disadvantaged games are labelled only after the random play is over: from there the policy plays
        # normally again, so the outcome still means "won when the model plays on from here".
        if args.disrupt and frame.gvals[G.TOTAL_FLOOR] < _disruption(rng_seed, env.job.seed_id)[1]:
            return
        if sampler.random() >= args.sample_rate:
            return
        sample = tok.encode(frame)
        if env.history is not None:  # the same public history the acting forward saw
            sample.history[:] = env.history.fork().observe(frame)
        if env.cycle is not None:  # and the same anti-loop bans
            # fork() is meant for use between decisions; lift that marker while copying.
            observed, env.cycle.observed = env.cycle.observed, None
            tracker = env.cycle.fork()
            env.cycle.observed = observed
            tracker.observe(frame, sample)
        pending.append((env_id, sample, int(frame.gvals[G.TOTAL_FLOOR]), action, frame.episode_id))
        if len(pending) >= args.batch:
            extract()

    def flush() -> None:
        nonlocal shard_index
        if not shard["game_ids"]:
            return
        arrays = {k: (np.concatenate(v) if k in ("g", "orig") else np.asarray(v)) for k, v in shard.items() if v}
        tmp = out_dir / f"shard{shard_index:04d}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(out_dir / f"shard{shard_index:04d}.npz")
        shard_index += 1
        for v in shard.values():
            v.clear()

    t0 = time.monotonic()

    def on_episode(rec: Any) -> None:
        d = rec.as_dict()
        env_id = int(d["env"])
        extract()
        samples = open_games.pop(env_id, [])
        result = d.get("result")
        if result == "shutdown":
            return
        stats["games"] += 1
        stats["wins"] += result == "win"
        party = len(str(d["lineup"]).split("+"))
        game_id = str(d["seed_id"])
        shard["game_ids"].append(game_id)
        if result not in ("win", "loss") or not samples:
            stats["dropped"] += 1
        else:
            n = len(samples)
            shard["g"].append(np.stack([s[0] for s in samples]))
            shard["orig"].append(np.stack([s[1] for s in samples]))
            shard["floor"].extend(s[2] for s in samples)
            for key, value in (("win", float(result == "win")), ("final_floor", int(d["floor"])),
                               ("party", party), ("asc", int(d["ascension"])), ("game", int(game_id))):
                shard[key].extend([value] * n)
        if len(shard["game_ids"]) >= SHARD_GAMES:
            flush()
        if stats["games"] % 50 == 0:
            elapsed = time.monotonic() - t0
            remaining = (len(jobs) - stats["games"]) * elapsed / stats["games"]
            print(f"[{split}] {stats['games']}/{len(jobs)} games, {stats['wins']} wins, {stats['dropped']} dropped, "
                  f"{stats['decisions'] / elapsed:.0f} decisions/s, feature/action match "
                  f"{stats['matched'] / max(1, stats['checked']):.3f}, elapsed {elapsed / 60:.0f} min, "
                  f"eta {remaining / 60:.0f} min", flush=True)

    actor = Actor(hosts, policy, tok, JobList(jobs),
                  ActorConfig(mode="eval", max_batch=max(4, min(64, workers)), min_group=max(1, workers // 4),
                              reset_flags=rf, max_episode_decisions=12000),
                  on_episode=on_episode, on_decision=on_decision, override=disrupt if args.disrupt else None)
    try:
        actor.run()
    finally:
        extract()
        flush()
        for host in hosts:
            try:
                host.close()
            except Exception:
                pass
    print(json.dumps(stats))


def _read(*directories: Path) -> dict[str, Any]:
    import numpy as np

    keys = ("g", "orig", "floor", "win", "final_floor", "party", "asc", "game")
    buckets: dict[str, list[Any]] = {k: [] for k in keys}
    for path in (p for d in directories for p in _completed_shards(d)):
        with np.load(path) as shard:
            for k in keys:
                if k in shard:
                    buckets[k].append(shard[k])
    return {k: np.concatenate(buckets[k]) for k in keys}


def _metrics(logit: Any, floors: Any, data: dict[str, Any], scale: float) -> dict[str, Any]:
    import numpy as np

    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    win = data["win"]
    left = np.maximum(data["final_floor"] - data["floor"], 0)
    report: dict[str, Any] = {}
    for party in (2, 3, 4):
        m = data["party"] == party
        if not m.any():
            continue
        p, y = prob[m], win[m]
        order = np.argsort(p, kind="stable")
        ranks = np.empty(len(p))
        ranks[order] = np.arange(1, len(p) + 1)
        pos = int(y.sum())
        auc = ((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(p) - pos))) if 0 < pos < len(p) else None
        bins = []
        for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
            b = (p >= lo) & (p < lo + 0.2 + (lo == 0.8))
            if b.any():
                bins.append({"predicted": round(float(p[b].mean()), 3), "actual": round(float(y[b].mean()), 3),
                             "samples": int(b.sum()), "games": int(len(np.unique(data["game"][m][b])))})
        first = m & (data["floor"] <= 1)
        report[f"{party}p"] = {
            "games": int(len(np.unique(data["game"][m]))),
            "samples": int(m.sum()),
            "win_rate": round(float(y.mean()), 3),
            "predicted": round(float(p.mean()), 3),
            "floor1_predicted": round(float(prob[first].mean()), 3) if first.any() else None,
            "floor1_actual": round(float(win[first].mean()), 3) if first.any() else None,
            "brier": round(float(np.mean((p - y) ** 2)), 4),
            "brier_constant": round(float(y.mean() * (1 - y.mean())), 4),
            "auc": None if auc is None else round(float(auc), 3),
            "floors_mae": round(float(np.mean(np.abs(floors[m] * scale - left[m]))), 2),
            "calibration": bins,
        }
    return report


def fit(args: argparse.Namespace) -> None:
    import copy

    import numpy as np
    import torch
    import torch.nn.functional as F

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net, _, _, _ = _load(args.checkpoint, "cpu", args.out)
    scale = float(checkpoint.get("config", {}).get("floors_scale", 50.0))
    data = _read(args.out / "train", args.out / "train_low")
    torch.manual_seed(0)
    head = copy.deepcopy(net.aux_head).float().to("cuda").train()

    g = torch.from_numpy(data["g"].astype(np.float32)).to("cuda")
    target = torch.from_numpy(np.stack((
        data["win"],
        np.maximum(data["final_floor"] - data["floor"], 0) / scale,
        data["orig"][:, 2],  # keep the post-combat HP output as it was
    ), 1).astype(np.float32)).to("cuda")
    held_out = torch.from_numpy(data["game"] % 10 == 0).to("cuda")
    train_rows, valid_rows = torch.nonzero(~held_out).squeeze(1), torch.nonzero(held_out).squeeze(1)
    if len(train_rows) == 0 or len(valid_rows) == 0:
        raise ValueError(f"Need both training and validation samples (got train={len(train_rows)}, valid={len(valid_rows)})")

    def loss_of(rows: Any) -> Any:
        out, t = head(g[rows]), target[rows]
        return (F.binary_cross_entropy_with_logits(out[:, 0], t[:, 0]) + 5.0 * F.mse_loss(out[:, 1], t[:, 1])
                + 5.0 * F.mse_loss(out[:, 2], t[:, 2]))

    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.05)
    best, best_state, stale = float("inf"), None, 0
    for epoch in range(args.epochs):
        for rows in train_rows[torch.randperm(len(train_rows), device="cuda")].split(2048):
            optimizer.zero_grad()
            loss_of(rows).backward()
            optimizer.step()
        with torch.inference_mode():
            value = float(loss_of(valid_rows))
        print(f"epoch {epoch}: validation loss {value:.4f}", flush=True)
        if value < best - 1e-4:
            best, best_state, stale = value, copy.deepcopy(head.state_dict()), 0
        else:
            stale += 1
            if stale >= 4:
                break
    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    report: dict[str, Any] = {}
    for split in ("train", "eval", "eval_low"):
        if split != "train" and not _completed_shards(args.out / split):
            continue
        subset = data if split == "train" else _read(args.out / split)
        if split == "train":  # only the games the fit never saw
            mask = subset["game"] % 10 == 0
            subset = {k: v[mask] for k, v in subset.items()}
        with torch.inference_mode():
            out = head(torch.from_numpy(subset["g"].astype(np.float32)).to("cuda")).cpu().numpy()
        name = {"train": "validation", "eval": "eval_seeds", "eval_low": "eval_low"}[split]
        report[name] = {}
        # A10 on its own as well: easy lower ascensions flatter the pooled figures.
        for suffix, mask in (("", np.ones(len(out), bool)), ("_a10", subset["asc"] == 10)):
            part = {k: v[mask] for k, v in subset.items()}
            report[name][f"refit{suffix}"] = _metrics(out[mask, 0], out[mask, 1], part, scale)
            report[name][f"original{suffix}"] = _metrics(part["orig"][:, 0], part["orig"][:, 1], part, scale)

    head_keys = []
    for name, tensor in best_state.items():
        key = f"aux_head.{name}"
        head_keys.append(key)
        for bucket in ("ema", "model"):
            if isinstance(checkpoint.get(bucket), dict) and key in checkpoint[bucket]:
                checkpoint[bucket][key] = tensor.cpu().to(checkpoint[bucket][key].dtype)
    checkpoint.setdefault("extra", {})["multiseat_outcome_heads_refit"] = True
    target_path = args.out / f"{args.checkpoint.stem}-outcome.pt"
    torch.save(checkpoint, target_path)
    # The head alone is what gets committed and applied to the pinned weights at export time.
    torch.save({key: checkpoint["ema"][key] for key in head_keys}, args.out / "outcome_head.pt")
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"wrote {target_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("--split", choices=("train", "eval"), default="train")
    c.add_argument("--games-per-party", type=int, default=2000)
    c.add_argument("--workers", type=int, default=64)
    c.add_argument("--sample-rate", type=float, default=0.04)
    c.add_argument("--batch", type=int, default=256)
    c.add_argument("--max-graphs", type=int, default=64)
    c.add_argument("--parties", type=int, nargs="+", default=[2, 3, 4], choices=(2, 3, 4))
    c.add_argument("--ascension", type=int, help="Play every game at this ascension instead of the mix.")
    c.add_argument("--extra-batch", type=int, default=0, help="Number of a top-up batch: new seeds and game ids.")
    c.add_argument("--disrupt", action="store_true",
                   help="Make positions worse with random actions for a few floors; only label what comes after.")
    f = commands.add_parser("fit")
    f.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args(argv)
    (collect if args.command == "collect" else fit)(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
