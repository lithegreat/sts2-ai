"""Live TensorBoard bridge for third_party/spirenet runs using identical sts2_rl tags.

Tails a SpireNet run directory's ``metrics.jsonl`` and ``episodes.jsonl`` and emits
TensorBoard scalar events under ``<run_dir>/tb`` with the exact same tag names and
step axis (``decisions`` / ``samples_seen``) used by ``sts2_rl.train``, allowing
direct side-by-side overlay comparisons in the existing TensorBoard instance.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter


class _LightSummaryWriter:
    """Zero-PyTorch TensorBoard scalar writer (~35 MB RSS vs ~500 MB for torch.utils.tensorboard)."""

    def __init__(self, log_dir: str) -> None:
        self._writer = EventFileWriter(log_dir)

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        ev = event_pb2.Event(
            wall_time=time.time(),
            step=int(step),
            summary=summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag=tag, simple_value=float(value))]),
        )
        self._writer.add_event(ev)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.flush()
        self._writer.close()


class SpireNetTbBridge:
    """Incrementally tails SpireNet JSONL logs and writes aligned TensorBoard scalars."""

    def __init__(self, run_dir: Path, tb_dir: Path | None = None, *, rebuild: bool = False) -> None:
        self.run_dir = run_dir
        self.tb_dir = tb_dir or (run_dir / "tb")
        self.metrics_path = run_dir / "metrics.jsonl"
        self.episodes_path = run_dir / "episodes.jsonl"
        self.eval_path = run_dir / "autopilot_eval.jsonl"
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        if rebuild:
            for old in self.tb_dir.glob("events.out.tfevents.*"):
                try:
                    old.unlink()
                except OSError:
                    pass
        self.writer = _LightSummaryWriter(log_dir=str(self.tb_dir))

        self._metrics_offset = 0
        self._episodes_offset = 0
        self._eval_offset = 0
        self._ep_floors_100: deque[int] = deque(maxlen=100)
        self._ep_wins_100: deque[int] = deque(maxlen=100)
        self._a10_4p_floors_100: deque[int] = deque(maxlen=100)
        self._a10_4p_wins_100: deque[int] = deque(maxlen=100)
        self._a10_4p_boss45_100: deque[int] = deque(maxlen=100)
        self._a10_4p_silent_wins_50: deque[int] = deque(maxlen=50)
        self._a10_4p_nosilent_wins_50: deque[int] = deque(maxlen=50)
        self._a0_wins_50: deque[int] = deque(maxlen=50)
        self._a5_wins_50: deque[int] = deque(maxlen=50)
        self._a10_4p_count = 0
        self._ep_cum_steps = 0
        self._ep_count = 0
        self._last_train_step = -1
        self._last_learner_step = -1
        self._best_eval_wr = -1.0

    def _read_new_lines(self, path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
        if not path.exists():
            return [], offset
        size = path.stat().st_size
        if size < offset:
            offset = 0
        if size == offset:
            return [], offset
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(offset)
            while True:
                pos = fh.tell()
                line = fh.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    fh.seek(pos)
                    break
                s = line.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
            new_offset = fh.tell()
        return rows, new_offset

    def _ingest_episodes(self) -> int:
        rows, self._episodes_offset = self._read_new_lines(self.episodes_path, self._episodes_offset)
        written = 0
        for ep in rows:
            floor = int(ep.get("floor", 0))
            is_win = 1 if str(ep.get("result", "")).upper() == "WIN" else 0
            decs = int(ep.get("decisions", 0))
            asc = int(ep.get("ascension", 10))
            lineup = str(ep.get("lineup", ""))
            seats = lineup.split("+") if lineup else []
            self._ep_floors_100.append(floor)
            self._ep_wins_100.append(is_win)
            self._ep_cum_steps += max(0, decs)
            self._ep_count += 1

            if asc == 0:
                self._a0_wins_50.append(is_win)
            elif asc == 5:
                self._a5_wins_50.append(is_win)

            if asc == 10 and len(seats) == 4:
                self._a10_4p_count += 1
                self._a10_4p_floors_100.append(floor)
                self._a10_4p_wins_100.append(is_win)
                self._a10_4p_boss45_100.append(1 if floor >= 45 else 0)
                if "SILENT" in seats:
                    self._a10_4p_silent_wins_50.append(is_win)
                else:
                    self._a10_4p_nosilent_wins_50.append(is_win)
                if self._a10_4p_count % 10 == 0 and self._ep_cum_steps > 0:
                    n4 = len(self._a10_4p_floors_100)
                    self.writer.add_scalar("coop/a10_4p_win_rate_100", sum(self._a10_4p_wins_100) / n4, self._ep_cum_steps)
                    self.writer.add_scalar("coop/a10_4p_mean_floor_100", sum(self._a10_4p_floors_100) / n4, self._ep_cum_steps)
                    self.writer.add_scalar("coop/a10_4p_boss45_rate_100", sum(self._a10_4p_boss45_100) / n4, self._ep_cum_steps)
                    if self._a10_4p_silent_wins_50:
                        self.writer.add_scalar(
                            "coop/silent_4p_a10_win_rate_50",
                            sum(self._a10_4p_silent_wins_50) / len(self._a10_4p_silent_wins_50),
                            self._ep_cum_steps,
                        )
                    if self._a10_4p_nosilent_wins_50:
                        self.writer.add_scalar(
                            "coop/no_silent_4p_a10_win_rate_50",
                            sum(self._a10_4p_nosilent_wins_50) / len(self._a10_4p_nosilent_wins_50),
                            self._ep_cum_steps,
                        )
                    written += 1

            # Log every 25 episodes to keep TensorBoard dense yet lightweight.
            if self._ep_count % 25 == 0 and self._ep_cum_steps > 0:
                n = len(self._ep_floors_100)
                self.writer.add_scalar("rollout/mean_floor_100", sum(self._ep_floors_100) / n, self._ep_cum_steps)
                self.writer.add_scalar("rollout/max_floor_100", float(max(self._ep_floors_100)), self._ep_cum_steps)
                self.writer.add_scalar("rollout/win_rate_100", sum(self._ep_wins_100) / n, self._ep_cum_steps)
                if self._a0_wins_50:
                    self.writer.add_scalar("coop/a0_win_rate_50", sum(self._a0_wins_50) / len(self._a0_wins_50), self._ep_cum_steps)
                if self._a5_wins_50:
                    self.writer.add_scalar("coop/a5_win_rate_50", sum(self._a5_wins_50) / len(self._a5_wins_50), self._ep_cum_steps)
                written += 1
        return written

    def _ingest_evals(self) -> int:
        rows, self._eval_offset = self._read_new_lines(self.eval_path, self._eval_offset)
        written = 0
        for ev in rows:
            step = max(1, int(ev.get("samples_seen", 0)))
            wr = float(ev.get("win_rate", 0.0))
            fl = float(ev.get("mean_floor", 0.0))
            if wr > self._best_eval_wr:
                self._best_eval_wr = wr
            self.writer.add_scalar("eval/coop_4p_a10_win_rate", wr, step)
            self.writer.add_scalar("eval/coop_4p_a10_mean_floor", fl, step)
            self.writer.add_scalar("eval/coop_4p_a10_best_win_rate", self._best_eval_wr, step)
            written += 1
        return written

    def _ingest_metrics(self) -> int:
        rows, self._metrics_offset = self._read_new_lines(self.metrics_path, self._metrics_offset)
        written = 0
        for r in rows:
            kind = r.get("kind")
            if kind == "train":
                step = int(r.get("decisions", 0))
                if step <= self._last_train_step or step <= 0:
                    continue
                self._last_train_step = step
                if "decisions_per_s" in r:
                    self.writer.add_scalar("rollout/steps_per_sec", float(r["decisions_per_s"]), step)
                if "envs_alive" in r:
                    self.writer.add_scalar("system/active_workers", float(r["envs_alive"]), step)
                outcomes = r.get("outcomes") or {}
                if outcomes:
                    total_n = 0
                    total_wins = 0.0
                    floor_sum = 0.0
                    floor_n = 0
                    for oc in outcomes.values():
                        if not isinstance(oc, dict):
                            continue
                        n = int(oc.get("n") or 0)
                        if n <= 0:
                            continue
                        total_n += n
                        if oc.get("wins") is not None:
                            total_wins += float(oc["wins"])
                        elif oc.get("win_rate") is not None:
                            total_wins += float(oc["win_rate"]) * n
                        if oc.get("mean_floor") is not None:
                            floor_sum += float(oc["mean_floor"]) * n
                            floor_n += n
                    if floor_n > 0:
                        self.writer.add_scalar("spirenet/mean_floor_window", floor_sum / floor_n, step)
                    if total_n > 0:
                        self.writer.add_scalar("spirenet/win_rate_window", total_wins / total_n, step)
                written += 1
            elif kind == "learner":
                step = int(r.get("samples_seen", r.get("decisions", 0)))
                if step <= self._last_learner_step or step <= 0:
                    continue
                self._last_learner_step = step
                aux_total = float(r.get("loss_win", 0.0)) + float(r.get("loss_floors", 0.0)) + float(r.get("loss_hp", 0.0))
                scalar_map = {
                    "train/policy_loss": r.get("loss_pi"),
                    "train/value_loss": r.get("loss_v"),
                    "train/aux_loss": aux_total,
                    "train/uniform_kl_loss": r.get("loss_uniform_ce"),
                    "train/entropy": r.get("entropy"),
                    "train/approx_kl": r.get("approx_kl"),
                    "train/clip_fraction": r.get("clipfrac"),
                    "train/grad_norm": r.get("grad_norm"),
                    "train/explained_variance": r.get("explained_variance"),
                    "train/lr": r.get("lr"),
                    "system/vram_allocated_mb": r.get("cuda_mem_mb"),
                    "spirenet/learner_sps": r.get("samples_per_s"),
                }
                for tag, val in scalar_map.items():
                    if val is not None:
                        self.writer.add_scalar(tag, float(val), step)

                ebk = r.get("entropy_by_kind") or {}
                if "COMBAT" in ebk and "entropy" in ebk["COMBAT"]:
                    self.writer.add_scalar("diag/combat_entropy", float(ebk["COMBAT"]["entropy"]), step)
                if "REST" in ebk and "entropy" in ebk["REST"]:
                    self.writer.add_scalar("diag/rest_entropy", float(ebk["REST"]["entropy"]), step)
                if "CARD_REWARD" in ebk and "entropy" in ebk["CARD_REWARD"]:
                    self.writer.add_scalar("diag/reward_entropy", float(ebk["CARD_REWARD"]["entropy"]), step)
                elif "REWARD" in ebk and "entropy" in ebk["REWARD"]:
                    self.writer.add_scalar("diag/reward_entropy", float(ebk["REWARD"]["entropy"]), step)
                strat_vals = [
                    float(ebk[k]["entropy"])
                    for k in ("MAP", "EVENT", "SHOP", "REWARD", "CARD_REWARD", "REST")
                    if k in ebk and "entropy" in ebk[k]
                ]
                if strat_vals:
                    self.writer.add_scalar("diag/strategic_entropy", sum(strat_vals) / len(strat_vals), step)
                written += 1
        return written

    def poll_once(self) -> int:
        n = self._ingest_episodes() + self._ingest_metrics() + self._ingest_evals()
        if n > 0:
            self.writer.flush()
        return n

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live TensorBoard bridge for SpireNet runs.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--tb-dir", type=Path, default=None)
    p.add_argument("--poll-sec", type=float, default=5.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--rebuild", action="store_true", help="Remove stale event files and rebuild cleanly from logs.")
    args = p.parse_args(argv)

    stop = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    bridge = SpireNetTbBridge(args.run_dir, tb_dir=args.tb_dir, rebuild=args.rebuild)
    try:
        n = bridge.poll_once()
        print(f"Synced {n} initial SpireNet records -> {bridge.tb_dir}", flush=True)
        if args.once:
            return 0
        while not stop:
            time.sleep(max(0.5, args.poll_sec))
            bridge.poll_once()
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
