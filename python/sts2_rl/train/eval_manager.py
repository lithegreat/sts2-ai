"""Persistent periodic evaluator (sync or background async) for training runs."""

from __future__ import annotations

import argparse
import copy
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from ..env_client import Sts2WorkerEnv
from ..eval import EvalReport, evaluate_policy
from ..ppo import save_checkpoint
from ..reward import RewardConfig
from ..runtime_isolation import JobObject
from ..seeds import evaluation_seeds
from ..vec_env import Sts2VecEnv
from .setup import TrainState, append_jsonl

logger = logging.getLogger(__name__)


class PeriodicEvaluator:
    """Owns persistent evaluation workers and handles sync/background evaluation + best.pt saving."""

    def __init__(
        self,
        args: argparse.Namespace,
        state: TrainState,
        vec_env: Sts2VecEnv,
        reward_cfg: RewardConfig,
        writer: SummaryWriter,
        ckpt_dir: Path,
        metrics_path: Path,
    ) -> None:
        self.args = args
        self.state = state
        self.vec_env = vec_env
        self.reward_cfg = reward_cfg
        self.writer = writer
        self.ckpt_dir = ckpt_dir
        self.metrics_path = metrics_path

        self._job: JobObject | None = None
        self._workers: list[Sts2WorkerEnv] = []
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-eval-bg")
            if args.async_eval and args.eval_every > 0
            else None
        )
        self._pending: tuple[int, int, int, Future] | None = None

    def _ensure_workers(self) -> list[Sts2WorkerEnv]:
        if self._workers:
            return self._workers
        offset = max(100_000, int(self.args.num_workers) + 1000)
        n_eval = min(max(1, self.args.eval_workers), self.args.eval_episodes)
        self._job = JobObject()
        with ThreadPoolExecutor(max_workers=n_eval, thread_name_prefix="sts2-eval-init") as init_pool:
            futs = [
                init_pool.submit(
                    Sts2WorkerEnv, offset + i,
                    backend=self.args.backend, job=self._job, decode_obs=False, use_stdio=self.args.headless_stdio,
                )
                for i in range(n_eval)
            ]
            self._workers.extend(f.result() for f in futs)
        return self._workers

    def _handle_result(self, ev_update: int, ev_steps: int, ev_asc: int, report: EvalReport) -> None:
        st = self.state
        eval_score = (100.0 * ev_asc if self.args.auto_curriculum else 0.0) + 100.0 * report.win_rate + report.mean_floor
        target_hard = max(self.vec_env.hard_floor_threshold, min(46, int(round(report.mean_floor - 2.0))))
        if target_hard > self.vec_env.hard_floor_threshold:
            self.vec_env.set_hard_floor_threshold(target_hard)
            logger.info("Advanced hard_floor_threshold -> %d (eval mean_floor=%.2f)", target_hard, report.mean_floor)

        st.watchdog.observe_eval(ev_update, eval_win_rate=report.win_rate, eval_mean_floor=report.mean_floor)
        self.writer.add_scalar("eval/win_rate", report.win_rate, ev_steps)
        self.writer.add_scalar("eval/mean_floor", report.mean_floor, ev_steps)
        self.writer.add_scalar("eval/max_floor", report.max_floor, ev_steps)
        self.writer.add_scalar("eval/mean_reward", report.mean_reward, ev_steps)

        top_fatal = [
            {
                "encounter": r.encounter_key, "seen": r.encounters_seen, "deaths": r.deaths,
                "death_rate": round(r.death_rate, 3), "mean_hp_loss_ratio": round(r.mean_hp_loss_ratio, 3),
            }
            for r in report.encounter_breakdown[:5]
        ]
        append_jsonl(self.metrics_path, {
            "event": "eval", "update": ev_update, "env_steps": ev_steps, "ascension": ev_asc,
            "win_rate": report.win_rate, "mean_floor": report.mean_floor, "median_floor": report.median_floor,
            "max_floor": report.max_floor, "mean_reward": report.mean_reward, "stalled": report.stalled_episodes,
            "free_rewards_skipped": report.free_rewards_skipped, "death_by_screen": report.death_by_screen,
            "top_encounters": top_fatal, "elapsed_sec": round(report.elapsed_sec, 2),
        })
        fatal_tag = (
            " | top_deaths=" + ", ".join(f"{r['encounter']}({r['deaths']}/{r['seen']})" for r in top_fatal if r["deaths"] > 0)
            if any(r["deaths"] > 0 for r in top_fatal) else ""
        )
        logger.info(
            "EVAL @ upd %d (A%d): win_rate=%.1f%% mean_floor=%.2f med=%.1f max=%d mean_reward=%.2f free_skip=%d (%.1fs)%s",
            ev_update, ev_asc, 100.0 * report.win_rate, report.mean_floor, report.median_floor,
            report.max_floor, report.mean_reward, report.free_rewards_skipped, report.elapsed_sec, fatal_tag,
        )
        if eval_score > st.best_eval_score:
            st.best_eval_score = eval_score
            save_checkpoint(
                self.ckpt_dir / "best.pt",
                model=st.model, ema=st.ema, optimizer=st.optimizer, ppo_config=st.ppo_cfg,
                update_count=ev_update, total_env_steps=ev_steps, episodes_completed=st.episodes_completed,
                seed_cursor=self.vec_env.seed_cursor, best_eval_score=st.best_eval_score,
                extra={
                    "characters": list(st.characters), "ascension": ev_asc,
                    "eval_win_rate": report.win_rate, "eval_mean_floor": report.mean_floor,
                    "popart_state": st.popart.state_dict() if st.popart is not None else None,
                    "curriculum_state": st.curriculum.state_dict() if self.args.auto_curriculum else None,
                },
            )
            logger.info("New best checkpoint saved (score=%.3f)", st.best_eval_score)

    def poll(self, *, block: bool = False, timeout: float | None = None) -> None:
        if self._pending is None or (not block and not self._pending[3].done()):
            return
        ev_u, ev_s, ev_a, ev_f = self._pending
        self._pending = None
        try:
            self._handle_result(ev_u, ev_s, ev_a, ev_f.result(timeout=timeout))
        except Exception as exc:
            logger.warning("Background eval @ upd %d failed: %s", ev_u, exc)

    def trigger(self, update: int) -> None:
        st = self.state
        eval_seeds = evaluation_seeds(count=self.args.eval_episodes, start=0)
        eval_asc = int(st.curriculum.summary(st.characters[0])["frontier_ascension"]) if self.args.auto_curriculum else self.args.ascension
        offset = max(100_000, int(self.args.num_workers) + 1000)
        reused = self._ensure_workers()

        if self._executor is not None:
            self.poll(block=True)
            snapshot = copy.deepcopy(st.ema.shadow).to(torch.device("cpu"))
            snapshot.eval()
            fut = self._executor.submit(
                evaluate_policy, snapshot,  # type: ignore[arg-type]
                seeds=eval_seeds, character=st.characters[0], ascension=eval_asc,
                num_workers=self.args.eval_workers, worker_id_offset=offset,
                device=torch.device("cpu"), use_bf16=False, backend=self.args.backend,
                use_stdio=self.args.headless_stdio, greedy=True, reward_config=self.reward_cfg, reuse_workers=reused,
            )
            self._pending = (update, st.total_env_steps, eval_asc, fut)
        else:
            report = evaluate_policy(
                st.ema.shadow,  # type: ignore[arg-type]
                seeds=eval_seeds, character=st.characters[0], ascension=eval_asc,
                num_workers=self.args.eval_workers, worker_id_offset=offset,
                device=st.device, use_bf16=st.ppo_cfg.use_bf16, backend=self.args.backend,
                use_stdio=self.args.headless_stdio, greedy=True, reward_config=self.reward_cfg, reuse_workers=reused,
            )
            self._handle_result(update, st.total_env_steps, eval_asc, report)

    def close(self) -> None:
        self.poll(block=True, timeout=120.0)
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
        for w in self._workers:
            try:
                w.close()
            except Exception:
                pass
        self._workers.clear()
        if self._job is not None:
            self._job.close()
            self._job = None
