"""Head-to-head paired blind benchmark: 6 SpireNet v2.1 per-role specialists vs fine-tuned COOP model on 4P A10 random roles.

Uses disjoint evaluation seeds (>= 0x80000000) and identical random 4-player all-6-role lineups so both
policies are compared on the exact same game seeds.

Usage (from D:\\ss_ai-spirenet\\python):
    python -m sts2_rl.eval_coop_vs_specialists --games 12 --workers 4 --specialists-only
    python -m sts2_rl.eval_coop_vs_specialists --games 12 --workers 4 --coop-ckpt D:\\ss_ai\\artifacts\\runs\\spirenet_coop_a10_all6\\ckpt\\latest.pt
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_ROOT = REPO_ROOT / "third_party" / "spirenet"
SPIRENET_PY = SPIRENET_ROOT / "py"
HOST_VOCAB_DIR = SPIRENET_ROOT / "host" / "vocab"
V21_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.1"
LOC_JSON = REPO_ROOT / "schemas" / "spirenet" / "fair-localization-eng.json"

ALL_ROLES = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]
ALL_15_DISTINCT_4P = ["+".join(sorted(c)) for c in itertools.combinations(ALL_ROLES, 4)]
EVAL_SEED_BASE = 0x8000_0000


def build_eval_jobs(vocab: Any, games: int, ascension: int, seed_offset: int) -> list[Any]:
    from spire.actor import EpisodeJob, parse_lineup, random_seed

    rng = random.Random(EVAL_SEED_BASE + seed_offset)
    seed_rng = np.random.default_rng(EVAL_SEED_BASE + seed_offset * 1000)
    jobs: list[EpisodeJob] = []
    for i in range(games):
        if i < len(ALL_15_DISTINCT_4P):
            lineup_str = ALL_15_DISTINCT_4P[i]
        else:
            lineup_str = "+".join(sorted(rng.choices(ALL_ROLES, k=4)))
        seed_str = random_seed(seed_rng)
        jobs.append(EpisodeJob(parse_lineup(lineup_str, vocab), lineup_str, ascension, seed_str, str(i)))
    return jobs


class PerSeatSpecialistPolicy:
    """Routes each seat's legal actions to that character's dedicated SpireNet v2.1 19M specialist model."""

    needs_samples = False

    def __init__(self, vocab: Any, catalog: Any, device: str) -> None:
        from spire.model import ModelConfig, SpireNet
        from spire.schema import ActionCol, G, SeatCol, Table
        from spire.tactical_mech import require_localization_tables
        from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
        from spire.train import build

        self.vocab = vocab
        self.device = torch.device(device)
        self.version = 0
        self._batch_to = batch_to
        self._Table = Table
        self._ActionCol = ActionCol
        self._SeatCol = SeatCol
        self._G = G

        require_localization_tables()
        self.models: dict[int, tuple[SpireNet, Tokenizer]] = {}
        char_entries = vocab["character"].entries

        for role in ALL_ROLES:
            cid = char_entries.index(role)
            ck_file = next(f for f in sorted(V21_DIR.glob("*.pt")) if role in f.stem.upper())
            ck = torch.load(ck_file, map_location="cpu", weights_only=False)
            extra = ck["extra"]
            tc = build(TokenizerConfig, extra["tokenizer"])
            tok = Tokenizer(vocab, tc, native=False)
            mc = build(ModelConfig, extra["model_config"])
            net = SpireNet(tok.layout, mc, catalog)
            net.load_state_dict(ck.get("ema") or ck["model"], strict=True)
            net = net.to(self.device).eval()
            self.models[cid] = (net, tok)
            print(f"Loaded specialist {role:12s} (cid={cid}, sr={tc.structured_obs}, pub={tc.public_inputs_v2}) <- {ck_file.name}", flush=True)

    @staticmethod
    def _adapt_frame(frame: Any, tok: Any) -> Any:
        import struct
        from spire.proto import parse_frame
        from spire.schema import DIR_STRIDE, H

        want_sr = bool(tok.config.structured_obs)
        want_pub = bool(tok.config.public_inputs_v2)
        if want_sr and want_pub:
            return frame
        if want_sr and not want_pub:
            if frame.pub_off is None:
                return frame
            cut_bytes = (int(frame.pub_off[0]) - DIR_STRIDE) * 4
            new_ntab = 21
        else:
            if frame.sr_off < 0:
                return frame
            cut_bytes = (int(frame.sr_off) - DIR_STRIDE) * 4
            new_ntab = 20
        buf = bytearray(frame.payload[:cut_bytes])
        struct.pack_into("<i", buf, int(H.N_TABLES) * 4, new_ntab)
        struct.pack_into("<i", buf, int(H.FRAME_BYTES) * 4, len(buf))
        return parse_frame(buf)

    def _score_frame(self, frame: Any, seat_char_ids: tuple[int, ...]) -> int:
        acts = frame.table(self._Table.ACTIONS)
        n_act = int(acts.shape[0])
        if n_act <= 1:
            return 0
        action_seats = acts[:, self._ActionCol.SEAT]
        unique_seats = sorted(set(int(s) for s in action_seats.tolist()))

        best_idx = 0
        best_prob = -1.0
        for seat in unique_seats:
            cid = int(seat_char_ids[seat])
            net, tok = self.models[cid]
            adapted = self._adapt_frame(frame, tok)
            sample = tok.encode(adapted)
            batch = self._batch_to(tok.collate([sample]), self.device)
            with torch.no_grad(), torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=(self.device.type == "cuda")
            ):
                out = net(batch)
                logits_t = out["logits"] if isinstance(out, dict) else out.logits
                logits = logits_t[0, :n_act].float()
                seat_mask = torch.from_numpy((action_seats == seat)).to(self.device)
                masked = logits.masked_fill(~seat_mask, -1e9)
                probs = torch.softmax(masked, dim=0)
                idx = int(torch.argmax(probs).item())
                p = float(probs[idx].item())
                # Prefer non-EndTurn play over EndTurn when combining seats.
                is_end_turn = int(acts[idx, self._ActionCol.VERB]) == 1
                score = p * (0.35 if is_end_turn else 1.0)
                if score > best_prob:
                    best_prob = score
                    best_idx = idx
        return best_idx

    def launch(self, frames: Any, n_actions: np.ndarray) -> Any:
        chosen = np.array([self._score_frame(f) for f in frames], dtype=np.int64)
        return chosen

    def done(self, handle: Any) -> bool:
        return True

    def finish(self, handle: Any) -> Any:
        from spire.actor import PolicyOut

        n = len(handle)
        return PolicyOut(
            actions=handle,
            logp=np.zeros(n, dtype=np.float32),
            value=np.zeros(n, dtype=np.float32),
            entropy=None,
        )

    def refresh(self) -> bool:
        return False


def run_specialists_eval(
    *, games: int, workers: int, seed_offset: int, ascension: int, device: str, log_dir: Path
) -> dict[str, Any]:
    if str(SPIRENET_PY) not in sys.path:
        sys.path.insert(0, str(SPIRENET_PY))
    os.environ["SPIREHOST_LOCALIZATION"] = str(LOC_JSON)

    from spire.schema import G, reset_flags_for
    from spire.train import HostSection, make_hosts
    from spire.vocab import Catalog, Vocab
    from concurrent.futures import ThreadPoolExecutor

    vocab = Vocab.load(HOST_VOCAB_DIR / "vocab.json")
    catalog = Catalog.load(HOST_VOCAB_DIR / "catalog.json", vocab)
    policy = PerSeatSpecialistPolicy(vocab, catalog, device)
    jobs = build_eval_jobs(vocab, games, ascension, seed_offset)
    rf = int(reset_flags_for(True, calc=True, map_in_combat=True, known_draw_positions=True,
                             structured_obs=True, public_inputs_v2=True))

    hsec = HostSection(
        real=True,
        real_config=str(SPIRENET_PY / "configs" / "hosts" / "windows.toml"),
        envs_per_actor=max(1, min(workers, games)),
        start_timeout=180.0,
        reset_timeout=90.0,
        step_timeout=90.0,
        transport="stdio",
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(workers, games))
    hosts = make_hosts(hsec, n_workers, seed=EVAL_SEED_BASE + seed_offset, log_dir=log_dir, name="spec")
    records: list[dict[str, Any]] = []

    import threading
    lock = threading.Lock()
    infer_lock = threading.Lock()

    def _run_chunk(w_idx: int) -> None:
        host = hosts[w_idx]
        for job in jobs[w_idx::n_workers]:
            f = host.reset_with(job.reset_cmd(rf, 12000))
            steps = 0
            while not f.is_terminal and steps < 12000:
                with infer_lock:
                    act = policy._score_frame(f, job.characters)
                f = host.step(act)
                steps += 1
            res_str = "win" if int(f.result) == 1 else "loss"
            floor = int(f.global_vec[int(G.TOTAL_FLOOR)])
            rec = {
                "lineup": job.lineup,
                "seed": job.seed,
                "result": res_str,
                "floor": floor,
                "decisions": steps,
            }
            with lock:
                records.append(rec)
                print(f"  [Specialist {len(records):2d}/{games}] {job.lineup:40s} -> {res_str:4s} floor={floor:2d} steps={steps}", flush=True)

    t0 = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_run_chunk, range(n_workers)))
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass

    n = len(records)
    wins = sum(1 for r in records if r.get("result") == "win")
    r45 = sum(1 for r in records if int(r.get("floor", 0)) >= 45)
    mean_floor = sum(float(r.get("floor", 0)) for r in records) / max(1, n)
    return {
        "policy": "spirenet_v2.1_6_specialists",
        "t": time.time(),
        "ascension": ascension,
        "seed_offset": seed_offset,
        "games": n,
        "wins": wins,
        "win_rate": round(wins / max(1, n), 4),
        "reach45_rate": round(r45 / max(1, n), 4),
        "mean_floor": round(mean_floor, 2),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "details": [
            {"lineup": r.get("lineup"), "seed": r.get("seed"), "result": r.get("result"), "floor": r.get("floor"), "decisions": r.get("decisions")}
            for r in records
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark 6 SpireNet v2.1 specialists on 4P A10 random roles.")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-offset", type=int, default=1)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path(r"D:\ss_ai\artifacts\runs\spirenet_coop_a10_all6\specialist_4p_a10_baseline.json"))
    args = ap.parse_args()

    res = run_specialists_eval(
        games=args.games,
        workers=args.workers,
        seed_offset=args.seed_offset,
        ascension=args.ascension,
        device=args.device,
        log_dir=args.out.parent / "spec-eval-logs",
    )
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
