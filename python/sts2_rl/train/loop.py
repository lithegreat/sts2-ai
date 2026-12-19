"""Main PPO/PPG training loop orchestration."""

from __future__ import annotations

import copy
import logging
import signal
import statistics
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from ..actor_pool import AsyncActorPool
from ..observation import RunOutcome, ScreenKind
from ..ppo import (
    BucketedInferenceGraph,
    BucketedTrainStepGraph,
    EpisodeGatedRolloutBuffer,
    PopArtNormalizer,
    PpgReplayBuffer,
    RolloutBuffer,
    VariableRolloutBuffer,
    adapt_learning_rate,
    check_vram_budget,
    cosine_schedule,
    ppg_auxiliary_update,
    ppo_update,
    save_checkpoint,
    select_actions,
)
from ..reward import EpisodeSummary, RewardConfig
from ..seeds import SeedDomain
from ..steam_presence import SteamPresenceThread
from ..vec_env import Sts2VecEnv, VecEnvConfig
from ..watchdog import compute_rollout_diversity
from .cli import parse_train_args
from .eval_manager import PeriodicEvaluator
from .setup import TrainState, append_jsonl, init_train_state, seed_everything, set_optimizer_lr

logger = logging.getLogger(__name__)


def _apply_watchdog(
    st: TrainState,
    vec_env: Sts2VecEnv,
    ppg_replay: PpgReplayBuffer | None,
    update: int,
    metrics,
    diversity,
    mean_floor: float,
    win_rate: float,
    current_lr: float,
    adaptive_lr: float,
    watchdog_lr_scale: float,
    metrics_path: Path,
) -> tuple[float, float]:
    wd_action = st.watchdog.observe(
        update,
        mean_floor=mean_floor, win_rate=win_rate, explained_variance=metrics.explained_variance,
        combat_entropy=metrics.combat_entropy, strategic_entropy=metrics.strategic_entropy,
        reward_entropy=metrics.reward_entropy, rest_entropy=metrics.rest_entropy, diversity=diversity,
        cur_card_ban_prob=vec_env.card_ban_prob, cur_strategic_temp=st.ppo_cfg.strategic_temperature,
        cur_strategic_ent_mult=st.ppo_cfg.strategic_ent_mult,
        cur_hard_floor_threshold=vec_env.hard_floor_threshold, cur_strategic_epsilon=st.ppo_cfg.strategic_epsilon,
    )
    if wd_action is None:
        return adaptive_lr, watchdog_lr_scale

    changes: list[str] = []
    if wd_action.new_card_ban_prob is not None:
        vec_env.set_card_ban_prob(wd_action.new_card_ban_prob)
        changes.append(f"card_ban={wd_action.new_card_ban_prob:.2f}")
    if wd_action.new_hard_floor_threshold is not None:
        vec_env.set_hard_floor_threshold(wd_action.new_hard_floor_threshold)
        changes.append(f"hard_floor={wd_action.new_hard_floor_threshold}")
    if any(x is not None for x in (wd_action.new_strategic_temperature, wd_action.new_strategic_ent_mult, wd_action.new_strategic_epsilon)):
        new_ent_by_screen = st.ppo_cfg.ent_coef_by_screen
        if wd_action.new_strategic_ent_mult is not None and st.ppo_cfg.ent_coef_by_screen:
            ratio = wd_action.new_strategic_ent_mult / max(st.ppo_cfg.strategic_ent_mult, 1e-6)
            hi = st.watchdog.config.strategic_ent_mult_bounds[1]
            lo = st.watchdog.config.strategic_ent_mult_bounds[0]
            new_ent_by_screen = tuple(
                (sid, val if sid == int(ScreenKind.COMBAT) else max(lo, min(hi, round(val * ratio, 3))))
                for sid, val in st.ppo_cfg.ent_coef_by_screen
            )
        st.ppo_cfg = replace(
            st.ppo_cfg,
            strategic_temperature=wd_action.new_strategic_temperature if wd_action.new_strategic_temperature is not None else st.ppo_cfg.strategic_temperature,
            strategic_ent_mult=wd_action.new_strategic_ent_mult if wd_action.new_strategic_ent_mult is not None else st.ppo_cfg.strategic_ent_mult,
            strategic_epsilon=wd_action.new_strategic_epsilon if wd_action.new_strategic_epsilon is not None else st.ppo_cfg.strategic_epsilon,
            ent_coef_by_screen=new_ent_by_screen,
        )
        if wd_action.new_strategic_temperature is not None:
            changes.append(f"strat_temp={st.ppo_cfg.strategic_temperature:.2f}")
        if wd_action.new_strategic_ent_mult is not None:
            changes.append(f"strat_ent_mult={st.ppo_cfg.strategic_ent_mult:.1f}")
        if wd_action.new_strategic_epsilon is not None:
            changes.append(f"strat_eps={st.ppo_cfg.strategic_epsilon:.2f}")
    if wd_action.lr_multiplier is not None:
        if st.ppo_cfg.kl_lr_target is not None:
            adaptive_lr = max(st.ppo_cfg.min_learning_rate, min(st.ppo_cfg.learning_rate, current_lr * wd_action.lr_multiplier))
            changes.append(f"lr={adaptive_lr:.2e}")
        else:
            watchdog_lr_scale = max(0.25, min(1.5, watchdog_lr_scale * wd_action.lr_multiplier))
            changes.append(f"lr_scale={watchdog_lr_scale:.2f}")
    if wd_action.trigger_extra_ppg and ppg_replay is not None and len(ppg_replay) > 0:
        set_optimizer_lr(st.optimizer, current_lr * 0.5)
        extra_ppg = ppg_auxiliary_update(st.model, st.optimizer, ppg_replay, st.ppo_cfg, device=st.device, ema=st.ema, popart=st.popart)
        set_optimizer_lr(st.optimizer, current_lr)
        changes.append(f"extra_PPG(v={extra_ppg.aux_value_loss:.4f})")

    logger.warning("[WATCHDOG #%d @ upd %d] %s: %s | applied: %s", st.watchdog.interventions, update, wd_action.diagnosis, wd_action.reason, ", ".join(changes) or "none")
    append_jsonl(metrics_path, {
        "event": "watchdog", "update": update, "env_steps": st.total_env_steps,
        "diagnosis": wd_action.diagnosis, "reason": wd_action.reason, "applied": changes,
    })
    return adaptive_lr, watchdog_lr_scale


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_train_args(argv)
    characters = tuple(c.strip().upper() for c in args.characters.split(",") if c.strip())
    if not characters:
        raise ValueError("--characters must specify at least one character")

    run_dir: Path = args.run_dir
    ckpt_dir, tb_dir, metrics_path = run_dir / "checkpoints", run_dir / "tb", run_dir / "metrics.jsonl"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vram_init = check_vram_budget(device, max_fraction=args.max_vram_fraction, enforce=True)
    if vram_init is not None:
        logger.info("GPU: %s | total=%.0f MiB | free=%.0f MiB | budget=%.0f MiB", vram_init.device_name, vram_init.total_bytes / 1048576, vram_init.free_bytes / 1048576, vram_init.budget_bytes / 1048576)

    seed_everything(args.torch_seed)
    st = init_train_state(args, characters, device)
    logger.info(
        "Model params: %s | workers=%d | rollout=%d (%d samples/upd) | bf16=%s | chars=%s A%d",
        f"{st.model.parameter_count():,}", args.num_workers, st.ppo_cfg.rollout_steps,
        args.num_workers * st.ppo_cfg.rollout_steps, st.ppo_cfg.use_bf16 and device.type == "cuda",
        ",".join(characters), args.ascension,
    )

    stop_requested = False

    def _handle_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.warning("Received signal %d; finishing current update and saving checkpoint...", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    reward_cfg = (
        RewardConfig.unbiased(gamma=st.ppo_cfg.gamma, max_steps_per_episode=args.max_steps_per_episode)
        if args.reward_preset == "unbiased"
        else RewardConfig(max_steps_per_episode=args.max_steps_per_episode)
    )
    if st.spirenet_teacher is not None and args.backend != "headless-host":
        raise ValueError("--spirenet-teacher requires --backend headless-host (dual-view SpireHost.Obs is only emitted by Sts2Rl.HeadlessHost)")

    vec_cfg = VecEnvConfig(
        num_workers=args.num_workers, seed_domain=SeedDomain.TRAINING, seed_start=st.seed_cursor,
        characters=characters, ascension=args.ascension, coop_players=args.coop_players,
        coop_base_port=args.coop_base_port, hard_seed_prob=args.hard_seed_prob,
        hard_floor_threshold=args.hard_floor_threshold, rare_seed_prob=args.rare_seed_prob,
        card_ban_prob=args.card_ban_prob, card_ban_episode_prob=args.card_ban_episode_prob,
        plans_file=args.plans_file, plan_free_prob=args.plan_free_prob,
        backend=args.backend, headless_stdio=args.headless_stdio, auto_workers=args.auto_workers,
        unbounded_workers=bool(getattr(args, "unbounded_workers", False)),
        min_workers=args.min_workers, min_free_ram_gb=args.min_free_ram_gb,
        max_training_ram_gb=args.max_training_ram_gb, reward=reward_cfg,
        spire_obs_flags=st.spirenet_teacher.reset_flags if st.spirenet_teacher is not None else 0,
        spire_obs_flags_by_char=(
            tuple(sorted(st.spirenet_teacher.reset_flags_by_character.items()))
            if (st.spirenet_teacher is not None and hasattr(st.spirenet_teacher, "reset_flags_by_character"))
            else ()
        ),
        spire_vocab_dir=st.spirenet_teacher.config.vocab_dir if st.spirenet_teacher is not None else None,
    )

    writer = SummaryWriter(log_dir=str(tb_dir))
    steam_rp = SteamPresenceThread(run_dir=run_dir, character=characters[0], ascension=args.ascension, coop_players=args.coop_players) if args.steam_presence else None
    if steam_rp is not None:
        steam_rp.start()

    recent_episodes: deque[EpisodeSummary] = deque(maxlen=100)
    use_async = not args.sync_rollout
    has_spire_teacher = st.spirenet_teacher is not None
    has_spire_phase0 = st.spirenet_teacher is not None and st.spirenet_teacher.config.phase == 0
    # Phase 0 runs 19M teacher inside rollout; Phase 1 runs student CUDA-graph in background and teacher on main thread,
    # so --double-buffer safely overlaps student rollout with post-rollout batch=256 teacher labeling + PPO!
    use_double_buffer = use_async and args.double_buffer and (not args.no_double_buffer) and (not has_spire_phase0)
    target_rollout_steps = args.num_workers * st.ppo_cfg.rollout_steps
    ppg_replay = PpgReplayBuffer(max_rollouts=st.ppo_cfg.ppg_replay_rollouts) if st.ppo_cfg.ppg_every > 0 else None

    actor_model = None
    actor_popart: PopArtNormalizer | None = None
    actor_stream = None
    use_ema_acting = getattr(args, "acting_weights", "online") == "ema" and st.ema is not None

    def _raw_model(net: Any) -> Any:
        return getattr(net, "_orig_mod", net)

    def _acting_source() -> Any:
        return _raw_model(st.ema.shadow if (use_ema_acting and st.ema is not None) else st.model)

    if use_double_buffer:
        actor_model = copy.deepcopy(_acting_source()).to(device)
        actor_model.eval()
        for p in actor_model.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            actor_stream = torch.cuda.Stream(device=device)

    if args.actor_procs > 0 and not has_spire_teacher:
        return _run_multiprocess_actor_learner(
            args=args, st=st, characters=characters, device=device, run_dir=run_dir,
            ckpt_dir=ckpt_dir, metrics_path=metrics_path, vec_cfg=vec_cfg, reward_cfg=reward_cfg,
            writer=writer, steam_rp=steam_rp, stop_flag=lambda: stop_requested,
        )

    use_episode_gated = use_async and st.ppo_cfg.episode_gated_rollout
    ep_gated_buffer = (
        EpisodeGatedRolloutBuffer(
            args.num_workers,
            segment_len=st.ppo_cfg.rollout_steps,
            max_pending_steps=st.ppo_cfg.max_pending_steps,
            stitch_segments=st.ppo_cfg.stitch_segments,
        )
        if use_episode_gated
        else None
    )
    buf_slots = [VariableRolloutBuffer(args.num_workers), VariableRolloutBuffer(args.num_workers)]
    sync_buffer = RolloutBuffer(st.ppo_cfg.rollout_steps, args.num_workers)
    pipe_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sts2-pipe") if use_double_buffer else None
    actor_graph = BucketedInferenceGraph(actor_model or _acting_source(), device=device, use_bf16=st.ppo_cfg.use_bf16) if (args.cuda_graphs and device.type == "cuda") else None
    train_graph = BucketedTrainStepGraph(st.model, st.ppo_cfg, device=device) if (getattr(args, "learner_cuda_graphs", False) and device.type == "cuda") else None

    def _sync_actor() -> None:
        nonlocal actor_popart
        if actor_model is None:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        actor_model.load_state_dict(_acting_source().state_dict())
        actor_model.eval()
        actor_popart = PopArtNormalizer.from_state_dict(st.popart.state_dict()) if st.popart is not None else None

    def _infer_actor(
        f: list,
        m: list,
        ban_arr: np.ndarray | None = None,
        plan_arr: np.ndarray | None = None,
        spire_frames: list[bytes] | None = None,
        spire_maps: list[tuple[tuple[int, int], ...]] | None = None,
        slot_chars: list[str] | None = None,
    ) -> tuple[np.ndarray, ...]:
        if st.spirenet_teacher is not None and spire_frames is not None and spire_maps is not None:
            if st.spirenet_teacher.config.phase == 0:
                return st.spirenet_teacher.select_actions_phase0(
                    spire_frames, spire_maps, m, characters=slot_chars
                )
            # Phase 1 DAgger fast path: student runs at full CUDA-graph speed during rollout;
            # raw spire frames are queued in the buffer and labeled in huge batch=256 chunks once per update!
            net, pa, gr = (actor_model or _acting_source()), (actor_popart if actor_model is not None else st.popart), actor_graph
            p1_kwargs = dict(
                device=device, use_bf16=st.ppo_cfg.use_bf16, greedy=False,
                combat_temperature=st.ppo_cfg.combat_temperature, strategic_temperature=st.ppo_cfg.strategic_temperature,
                strategic_epsilon=st.ppo_cfg.strategic_epsilon, exploration_by_screen=st.ppo_cfg.exploration_by_screen,
                potion_exploration_eps=st.ppo_cfg.potion_exploration_eps, choice_uniform=st.ppo_cfg.use_choice_uniform,
                popart=pa, return_max_probs=True, banned_card_ids=ban_arr, plan_id=plan_arr, cuda_graph_runner=gr,
            )
            if actor_stream is not None:
                with torch.cuda.stream(actor_stream):
                    return select_actions(net, f, m, **p1_kwargs)
            return select_actions(net, f, m, **p1_kwargs)

        if st.kickstart_teacher is not None and st.kickstart_teacher.config.phase == 0:
            net, pa, gr = st.kickstart_teacher.model, None, None
        else:
            net, pa, gr = (actor_model or _acting_source()), (actor_popart if actor_model is not None else st.popart), actor_graph
        kwargs = dict(
            device=device, use_bf16=st.ppo_cfg.use_bf16, greedy=False,
            combat_temperature=st.ppo_cfg.combat_temperature, strategic_temperature=st.ppo_cfg.strategic_temperature,
            strategic_epsilon=st.ppo_cfg.strategic_epsilon, exploration_by_screen=st.ppo_cfg.exploration_by_screen,
            potion_exploration_eps=st.ppo_cfg.potion_exploration_eps, choice_uniform=st.ppo_cfg.use_choice_uniform,
            popart=pa, return_max_probs=True, banned_card_ids=ban_arr, plan_id=plan_arr, cuda_graph_runner=gr,
        )
        if actor_stream is not None:
            with torch.cuda.stream(actor_stream):
                return select_actions(net, f, m, **kwargs)
        return select_actions(net, f, m, **kwargs)

    with Sts2VecEnv(vec_cfg, curriculum=st.curriculum if args.auto_curriculum else None) as vec_env:
        if ep_gated_buffer is not None:
            vec_env.set_on_slots_closed_callback(ep_gated_buffer.drop_pending_slots)
        obs_feats, obs_masks, _ = vec_env.reset()
        update = st.start_update
        evaluator = PeriodicEvaluator(args, st, vec_env, reward_cfg, writer, ckpt_dir, metrics_path)

        def _collect_async_into(buf: VariableRolloutBuffer | EpisodeGatedRolloutBuffer) -> tuple[np.ndarray, list[EpisodeSummary], int, float]:
            if not isinstance(buf, EpisodeGatedRolloutBuffer):
                buf.reset()
            cur_target = (
                max(target_rollout_steps, vec_env.active_workers * st.ppo_cfg.rollout_steps)
                if vec_cfg.unbounded_workers
                else target_rollout_steps
            )
            t0 = time.perf_counter()
            last_vals, eps, steps = vec_env.collect_async_rollout(
                cur_target, buf, _infer_actor,
                batch_wait_ms=2.0 if has_spire_phase0 else 1.0,
                pass_conditioning=True, pass_teacher_obs=has_spire_teacher,
            )
            return last_vals, eps, steps, time.perf_counter() - t0

        pending_rollout: Future | None = None
        cur_slot = 0
        if use_double_buffer and pipe_executor is not None and update < args.total_updates:
            _sync_actor()
            first_buf = ep_gated_buffer if ep_gated_buffer is not None else buf_slots[cur_slot]
            pending_rollout = pipe_executor.submit(_collect_async_into, first_buf)

        try:
            adaptive_lr = st.ppo_cfg.learning_rate
            watchdog_lr_scale = 1.0
            while update < args.total_updates and not stop_requested:
                update += 1
                t_update_start = time.perf_counter()
                evaluator.poll()

                progress = (update - 1) / max(args.total_updates - 1, 1)
                base_lr = st.ppo_cfg.learning_rate if st.ppo_cfg.lr_schedule == "constant" else cosine_schedule(st.ppo_cfg.learning_rate, st.ppo_cfg.min_learning_rate, progress)
                current_lr = max(st.ppo_cfg.min_learning_rate, min(st.ppo_cfg.learning_rate, base_lr * watchdog_lr_scale))
                current_ent = cosine_schedule(st.ppo_cfg.ent_coef, st.ppo_cfg.ent_coef_final, progress)
                current_shaping = cosine_schedule(1.0, args.shaping_min_scale, progress)
                vec_env.set_shaping_scale(current_shaping)
                set_optimizer_lr(st.optimizer, current_lr)

                will_eval = args.eval_every > 0 and (update % args.eval_every == 0) and not stop_requested
                will_ppg = ppg_replay is not None and st.ppo_cfg.ppg_every > 0 and (update % st.ppo_cfg.ppg_every == 0) and not stop_requested
                update_episodes: list[EpisodeSummary] = []

                active_buffer: RolloutBuffer | VariableRolloutBuffer | EpisodeGatedRolloutBuffer
                if use_double_buffer and pipe_executor is not None:
                    if pending_rollout is None:
                        _sync_actor()
                        pending_rollout = pipe_executor.submit(
                            _collect_async_into, ep_gated_buffer if ep_gated_buffer is not None else buf_slots[cur_slot]
                        )
                    last_values, update_episodes, steps_collected, rollout_sec = pending_rollout.result()
                    pending_rollout = None
                    active_buffer = ep_gated_buffer if ep_gated_buffer is not None else buf_slots[cur_slot]
                    st.total_env_steps += steps_collected
                    if args.auto_workers and (update % 2 == 0):
                        vec_env.auto_tune_workers()
                elif use_async:
                    if args.auto_workers and (update % 2 == 0):
                        vec_env.auto_tune_workers()
                    active_buffer = ep_gated_buffer if ep_gated_buffer is not None else buf_slots[0]
                    last_values, update_episodes, steps_collected, rollout_sec = _collect_async_into(active_buffer)
                    st.total_env_steps += steps_collected
                else:
                    sync_buffer.reset()
                    active_buffer = sync_buffer
                    t0 = time.perf_counter()
                    for _ in range(st.ppo_cfg.rollout_steps):
                        sync_bans, sync_plans = vec_env.get_slot_conditioning() if vec_env.has_active_conditioning else (None, None)
                        actions, log_probs, values, max_probs = _infer_actor(obs_feats, obs_masks, sync_bans, sync_plans)
                        step_res = vec_env.step(actions.tolist())
                        sync_buffer.add(
                            features=obs_feats, action_masks=obs_masks, actions=actions, log_probs=log_probs, values=values,
                            rewards=step_res.rewards, terminated=step_res.terminated, truncated=step_res.truncated,
                            floors=[m.floor for m in step_res.aux_meta] if step_res.aux_meta else None,
                            in_combat=[m.in_combat for m in step_res.aux_meta] if step_res.aux_meta else None,
                            combat_cleared=[m.combat_cleared for m in step_res.aux_meta] if step_res.aux_meta else None,
                            post_hp_ratios=[m.post_hp_ratio for m in step_res.aux_meta] if step_res.aux_meta else None,
                            victory=[m.victory for m in step_res.aux_meta] if step_res.aux_meta else None,
                            final_floors=[m.final_floor for m in step_res.aux_meta] if step_res.aux_meta else None,
                            max_probs=max_probs,
                            banned_cards=[tuple(int(x) for x in row if x > 0) for row in sync_bans] if sync_bans is not None else None,
                            plan_ids=sync_plans.tolist() if sync_plans is not None else None,
                        )
                        obs_feats, obs_masks = step_res.features, step_res.action_masks
                        st.total_env_steps += args.num_workers
                        update_episodes.extend(step_res.completed_episodes)
                    last_bans, last_plans = vec_env.get_slot_conditioning() if vec_env.has_active_conditioning else (None, None)
                    _, _, last_values = select_actions(
                        st.model, obs_feats, obs_masks, device=device, use_bf16=st.ppo_cfg.use_bf16,
                        greedy=False, popart=st.popart, banned_card_ids=last_bans, plan_id=last_plans,
                    )
                    rollout_sec = time.perf_counter() - t0
                    steps_collected = args.num_workers * st.ppo_cfg.rollout_steps

                if update_episodes:
                    recent_episodes.extend(update_episodes)
                    st.episodes_completed += len(update_episodes)

                if isinstance(active_buffer, EpisodeGatedRolloutBuffer):
                    # Drain all sealed episodes each update so unbounded --num-workers auto growth
                    # never accumulates a stale FIFO backlog or leaks RAM in _ready.
                    active_buffer.compute_gae(
                        last_values, gamma=st.ppo_cfg.effective_gae_gamma, gae_lambda=st.ppo_cfg.gae_lambda,
                        macro_micro=st.ppo_cfg.macro_micro_gae, macro_gae_lambda=st.ppo_cfg.macro_gae_lambda,
                        max_batch_steps=None,
                    )
                else:
                    active_buffer.compute_gae(
                        last_values, gamma=st.ppo_cfg.effective_gae_gamma, gae_lambda=st.ppo_cfg.gae_lambda,
                        macro_micro=st.ppo_cfg.macro_micro_gae, macro_gae_lambda=st.ppo_cfg.macro_gae_lambda,
                    )
                if use_double_buffer and pipe_executor is not None:
                    next_slot = 1 - cur_slot
                    if update < args.total_updates and not stop_requested and not will_eval and not will_ppg:
                        _sync_actor()
                        next_buf = ep_gated_buffer if ep_gated_buffer is not None else buf_slots[next_slot]
                        pending_rollout = pipe_executor.submit(_collect_async_into, next_buf)
                    cur_slot = next_slot
                flat_f, flat_m, flat_act, _, _, _, flat_ret = active_buffer.flatten()
                if ppg_replay is not None:
                    ppg_replay.add_rollout(flat_f, flat_m, flat_ret)
                diversity = compute_rollout_diversity(flat_f, flat_act, vocab=st.diag_vocab)

                vram_pre = check_vram_budget(device, max_fraction=st.ppo_cfg.max_vram_fraction, enforce=True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                t_train = time.perf_counter()
                if st.spirenet_teacher is not None:
                    kick_scale = st.spirenet_teacher.current_scale(update, run_dir=run_dir)
                    kick_phase = st.spirenet_teacher.config.phase
                    if kick_scale > 0.0 and kick_phase == 1 and hasattr(active_buffer, "populate_teacher_targets"):
                        active_buffer.populate_teacher_targets(st.spirenet_teacher, batch_size=256)
                elif st.kickstart_teacher is not None:
                    kick_scale = st.kickstart_teacher.current_scale(update, run_dir=run_dir)
                    kick_phase = st.kickstart_teacher.config.phase
                else:
                    kick_scale = 0.0
                    kick_phase = 1
                metrics = ppo_update(
                    st.model, st.optimizer, active_buffer, st.ppo_cfg, device=device, ent_coef=current_ent,
                    ema=st.ema, popart=st.popart, kickstart_teacher=st.kickstart_teacher,
                    spirenet_teacher=st.spirenet_teacher, kickstart_scale=kick_scale, kickstart_phase=kick_phase,
                    removal_priority_table=st.removal_priority_table,
                    removal_coef=st.removal_cfg.current_coef(max(0, update - st.start_update)),
                    train_graph=train_graph,
                )

                ppg_metrics = None
                if will_ppg and ppg_replay is not None and len(ppg_replay) > 0:
                    set_optimizer_lr(st.optimizer, current_lr * 0.5)
                    ppg_metrics = ppg_auxiliary_update(st.model, st.optimizer, ppg_replay, st.ppo_cfg, device=device, ema=st.ema, popart=st.popart)
                    set_optimizer_lr(st.optimizer, current_lr)
                    writer.add_scalar("ppg/aux_value_loss", ppg_metrics.aux_value_loss, st.total_env_steps)
                    writer.add_scalar("ppg/clone_kl", ppg_metrics.clone_kl, st.total_env_steps)

                train_sec = time.perf_counter() - t_train
                update_sec = time.perf_counter() - t_update_start
                sps = steps_collected / max(update_sec, 1e-6)

                ep_src = list(recent_episodes) if recent_episodes else update_episodes
                mean_ep_reward = statistics.fmean(e.total_reward for e in ep_src) if ep_src else 0.0
                mean_floor = statistics.fmean(e.final_floor for e in ep_src) if ep_src else 0.0
                max_floor = max((e.final_floor for e in ep_src), default=0)
                win_rate = sum(1 for e in ep_src if e.outcome == RunOutcome.VICTORY) / len(ep_src) if ep_src else 0.0
                vram_mb = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else (vram_pre.allocated_bytes if vram_pre else 0)) / 1048576.0
                low_hp_tot = diversity.low_hp_rest_heals + diversity.low_hp_rest_smiths + diversity.low_hp_rest_other
                low_hp_heal_rate = diversity.low_hp_rest_heals / float(low_hp_tot) if low_hp_tot > 0 else None

                record: dict[str, object] = {
                    "update": update, "env_steps": st.total_env_steps, "episodes_completed": st.episodes_completed,
                    "seed_cursor": vec_env.seed_cursor, "lr": current_lr, "ent_coef": current_ent,
                    "rollout_sec": round(rollout_sec, 3), "train_sec": round(train_sec, 3),
                    "update_sec": round(update_sec, 3), "steps_per_sec": round(sps, 2),
                    "policy_loss": round(metrics.policy_loss, 5), "value_loss": round(metrics.value_loss, 5),
                    "aux_loss": round(metrics.aux_loss, 5), "uniform_kl_loss": round(metrics.uniform_kl_loss, 5),
                    "kept_fraction": round(metrics.kept_fraction, 4),
                    "shaping_scale": round(current_shaping, 4), "entropy": round(metrics.entropy, 5),
                    "combat_entropy": round(metrics.combat_entropy, 5), "strategic_entropy": round(metrics.strategic_entropy, 5),
                    "reward_entropy": round(metrics.reward_entropy, 5), "rest_entropy": round(metrics.rest_entropy, 5),
                    "card_pick_unique": diversity.unique_cards_picked, "card_pick_top5_share": round(diversity.top5_card_share, 4),
                    "low_hp_rest_heals": diversity.low_hp_rest_heals, "low_hp_rest_smiths": diversity.low_hp_rest_smiths,
                    "low_hp_heal_rate": round(low_hp_heal_rate, 4) if low_hp_heal_rate is not None else None,
                    "card_ban_prob": round(vec_env.card_ban_prob, 3), "strategic_temperature": round(st.ppo_cfg.strategic_temperature, 3),
                    "strategic_ent_mult": round(st.ppo_cfg.strategic_ent_mult, 2), "strategic_epsilon": round(st.ppo_cfg.strategic_epsilon, 3),
                    "approx_kl": round(metrics.approx_kl, 6), "clip_fraction": round(metrics.clip_fraction, 4),
                    "grad_norm": round(metrics.grad_norm, 4), "explained_variance": round(metrics.explained_variance, 4),
                    "epochs_run": metrics.epochs_run, "mean_ep_reward_100": round(mean_ep_reward, 3),
                    "mean_floor_100": round(mean_floor, 2), "max_floor_100": max_floor, "win_rate_100": round(win_rate, 4),
                    "stalled_in_update": sum(1 for e in update_episodes if e.stalled),
                    "active_workers": vec_env.active_workers, "vram_allocated_mb": round(vram_mb, 1),
                    "ppg_aux_value_loss": round(ppg_metrics.aux_value_loss, 5) if ppg_metrics is not None else None,
                    "ppg_clone_kl": round(ppg_metrics.clone_kl, 6) if ppg_metrics is not None else None,
                }
                if args.auto_curriculum:
                    cs = st.curriculum.summary(characters[0])
                    record.update({
                        "curriculum_a_star": cs["a_star"], "curriculum_frontier_asc": cs["frontier_ascension"],
                        "curriculum_frontier_wr": round(float(cs["frontier_win_rate"]), 4), "curriculum_frontier_eps": cs["frontier_episodes"],
                    })
                    writer.add_scalar("curriculum/a_star", float(cs["a_star"]), st.total_env_steps)
                    writer.add_scalar("curriculum/frontier_win_rate", float(cs["frontier_win_rate"]), st.total_env_steps)
                    writer.add_scalar("curriculum/frontier_episodes", float(cs["frontier_episodes"]), st.total_env_steps)
                append_jsonl(metrics_path, record)

                for tag, val in (
                    ("train/policy_loss", metrics.policy_loss), ("train/value_loss", metrics.value_loss),
                    ("train/aux_loss", metrics.aux_loss), ("train/kept_fraction", metrics.kept_fraction),
                    ("train/shaping_scale", current_shaping), ("train/entropy", metrics.entropy),
                    ("train/approx_kl", metrics.approx_kl), ("train/clip_fraction", metrics.clip_fraction),
                    ("train/grad_norm", metrics.grad_norm), ("train/explained_variance", metrics.explained_variance),
                    ("train/lr", current_lr), ("rollout/steps_per_sec", sps),
                    ("rollout/mean_ep_reward_100", mean_ep_reward), ("rollout/mean_floor_100", mean_floor),
                    ("rollout/max_floor_100", max_floor), ("rollout/win_rate_100", win_rate),
                    ("system/vram_allocated_mb", vram_mb), ("system/active_workers", vec_env.active_workers),
                    ("diag/combat_entropy", metrics.combat_entropy), ("diag/strategic_entropy", metrics.strategic_entropy),
                    ("diag/reward_entropy", metrics.reward_entropy), ("diag/rest_entropy", metrics.rest_entropy),
                    ("diag/card_pick_unique", diversity.unique_cards_picked), ("diag/card_pick_top5_share", diversity.top5_card_share),
                    ("watchdog/card_ban_prob", vec_env.card_ban_prob), ("watchdog/strategic_temp", st.ppo_cfg.strategic_temperature),
                    ("watchdog/strategic_ent_mult", st.ppo_cfg.strategic_ent_mult), ("watchdog/strategic_epsilon", st.ppo_cfg.strategic_epsilon),
                ):
                    writer.add_scalar(tag, val, st.total_env_steps)
                if low_hp_heal_rate is not None:
                    writer.add_scalar("diag/low_hp_heal_rate", low_hp_heal_rate, st.total_env_steps)
                if kick_scale > 0.0:
                    writer.add_scalar("kickstart/scale", kick_scale, st.total_env_steps)
                    writer.add_scalar("kickstart/pi_kl", metrics.kickstart_pi_kl, st.total_env_steps)
                    writer.add_scalar("kickstart/v_loss", metrics.kickstart_v_loss, st.total_env_steps)

                adaptive_lr, watchdog_lr_scale = _apply_watchdog(
                    st, vec_env, ppg_replay, update, metrics, diversity, mean_floor, win_rate,
                    current_lr, adaptive_lr, watchdog_lr_scale, metrics_path,
                )

                ppg_tag = f" | PPG(n={ppg_metrics.samples_used} v={ppg_metrics.aux_value_loss:.4f} kl={ppg_metrics.clone_kl:.4f})" if ppg_metrics else ""
                kick_tag = f" | KICK(s={kick_scale:.2f} pi={metrics.kickstart_pi_kl:.4f} v={metrics.kickstart_v_loss:.4f})" if kick_scale > 0.0 else ""
                logger.info(
                    "Upd %d/%d | steps=%d (%.1f sps, roll=%.1fs tr=%.2fs) | eps=%d fl=%.2f(max=%d) wr=%.1f%% rew=%.2f | pg=%.4f vf=%.4f ent=%.3f kl=%.4f ev=%.3f%s%s",
                    update, args.total_updates, st.total_env_steps, sps, rollout_sec, train_sec, st.episodes_completed,
                    mean_floor, max_floor, 100.0 * win_rate, mean_ep_reward, metrics.policy_loss, metrics.value_loss,
                    metrics.entropy, metrics.approx_kl, metrics.explained_variance, ppg_tag, kick_tag,
                )

                if update % args.save_every == 0 or update == args.total_updates or stop_requested:
                    ckpt_extra = {
                        "characters": list(characters), "ascension": args.ascension,
                        "ema_updates": st.ema.updates,
                        "popart_state": st.popart.state_dict() if st.popart is not None else None,
                        "watchdog_state": st.watchdog.state_dict(),
                        "curriculum_state": st.curriculum.state_dict() if args.auto_curriculum else None,
                    }
                    save_checkpoint(
                        ckpt_dir / "latest.pt", model=st.model, ema=st.ema, optimizer=st.optimizer, ppo_config=st.ppo_cfg,
                        update_count=update, total_env_steps=st.total_env_steps, episodes_completed=st.episodes_completed,
                        seed_cursor=vec_env.seed_cursor, best_eval_score=st.best_eval_score, extra=ckpt_extra,
                    )
                    if update % (args.save_every * 5) == 0:
                        save_checkpoint(
                            ckpt_dir / f"update_{update:06d}.pt", model=st.model, ema=st.ema, optimizer=st.optimizer,
                            ppo_config=st.ppo_cfg, update_count=update, total_env_steps=st.total_env_steps,
                            episodes_completed=st.episodes_completed, seed_cursor=vec_env.seed_cursor,
                            best_eval_score=st.best_eval_score, extra=ckpt_extra,
                        )

                if will_eval:
                    evaluator.trigger(update)
        finally:
            if pending_rollout is not None:
                try:
                    pending_rollout.result(timeout=60.0)
                except Exception:
                    pass
            evaluator.close()
            if pipe_executor is not None:
                pipe_executor.shutdown(wait=True, cancel_futures=True)
            if steam_rp is not None:
                steam_rp.stop()
            writer.flush()
            writer.close()

    return 0


def _run_multiprocess_actor_learner(
    *,
    args: Any,
    st: TrainState,
    characters: tuple[str, ...],
    device: torch.device,
    run_dir: Path,
    ckpt_dir: Path,
    metrics_path: Path,
    vec_cfg: VecEnvConfig,
    reward_cfg: RewardConfig,
    writer: SummaryWriter,
    steam_rp: SteamPresenceThread | None,
    stop_flag: Any,
) -> int:
    """Decoupled multi-process Actor-Learner loop breaking the single-process Python GIL."""
    target_rollout_steps = args.num_workers * st.ppo_cfg.rollout_steps
    actor_dev = args.actor_device.strip() if getattr(args, "actor_device", "") else str(device)
    recent_episodes: deque[EpisodeSummary] = deque(maxlen=100)
    ppg_replay = PpgReplayBuffer(max_rollouts=st.ppo_cfg.ppg_replay_rollouts) if st.ppo_cfg.ppg_every > 0 else None

    pool = AsyncActorPool(
        num_actors=args.actor_procs,
        base_vec_cfg=vec_cfg,
        model_cfg=st.model_cfg,
        ppo_cfg=st.ppo_cfg,
        run_dir=run_dir,
        actor_device=actor_dev,
        use_cuda_graphs=args.cuda_graphs,
        max_staleness=getattr(args, "max_staleness", 8),
    )
    evaluator = PeriodicEvaluator(args, st, pool, reward_cfg, writer, ckpt_dir, metrics_path)  # type: ignore[arg-type]
    train_graph = BucketedTrainStepGraph(st.model, st.ppo_cfg, device=device) if (getattr(args, "learner_cuda_graphs", False) and device.type == "cuda") else None
    use_ema_acting = getattr(args, "acting_weights", "online") == "ema" and st.ema is not None

    def _mp_acting_model() -> Any:
        net = st.ema.shadow if (use_ema_acting and st.ema is not None) else st.model
        return getattr(net, "_orig_mod", net)

    with pool:
        pool.start(_mp_acting_model(), popart=st.popart, initial_version=st.start_update)
        update = st.start_update
        adaptive_lr = st.ppo_cfg.learning_rate
        watchdog_lr_scale = 1.0
        try:
            while update < args.total_updates and not stop_flag():
                update += 1
                t_update_start = time.perf_counter()
                evaluator.poll()

                progress = (update - 1) / max(args.total_updates - 1, 1)
                base_lr = st.ppo_cfg.learning_rate if st.ppo_cfg.lr_schedule == "constant" else cosine_schedule(st.ppo_cfg.learning_rate, st.ppo_cfg.min_learning_rate, progress)
                current_lr = max(st.ppo_cfg.min_learning_rate, min(st.ppo_cfg.learning_rate, base_lr * watchdog_lr_scale))
                current_ent = cosine_schedule(st.ppo_cfg.ent_coef, st.ppo_cfg.ent_coef_final, progress)
                current_shaping = cosine_schedule(1.0, args.shaping_min_scale, progress)
                pool.set_shaping_scale(current_shaping)
                set_optimizer_lr(st.optimizer, current_lr)

                t_roll = time.perf_counter()
                packed_batch, update_episodes, steps_collected, dropped_stale = pool.collect_batch(
                    target_rollout_steps, current_version=update - 1
                )
                rollout_sec = time.perf_counter() - t_roll
                st.total_env_steps += steps_collected
                if update_episodes:
                    recent_episodes.extend(update_episodes)
                    st.episodes_completed += len(update_episodes)

                flat_f, flat_m, flat_act, _, _, _, flat_ret = packed_batch.flatten()
                if ppg_replay is not None:
                    ppg_replay.add_rollout(flat_f, flat_m, flat_ret)
                diversity = compute_rollout_diversity(flat_f, flat_act, vocab=st.diag_vocab)

                vram_pre = check_vram_budget(device, max_fraction=st.ppo_cfg.max_vram_fraction, enforce=True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                t_train = time.perf_counter()
                kick_scale = st.kickstart_teacher.current_scale(update, run_dir=run_dir) if st.kickstart_teacher is not None else 0.0
                metrics = ppo_update(
                    st.model, st.optimizer, packed_batch, st.ppo_cfg, device=device, ent_coef=current_ent,  # type: ignore[arg-type]
                    ema=st.ema, popart=st.popart, kickstart_teacher=st.kickstart_teacher, kickstart_scale=kick_scale,
                    kickstart_phase=st.kickstart_teacher.config.phase if st.kickstart_teacher is not None else 1,
                    removal_priority_table=st.removal_priority_table,
                    removal_coef=st.removal_cfg.current_coef(max(0, update - st.start_update)),
                    train_graph=train_graph,
                )
                pool.publish_weights(_mp_acting_model(), version=update, popart=st.popart)

                train_sec = time.perf_counter() - t_train
                update_sec = time.perf_counter() - t_update_start
                sps = steps_collected / max(update_sec, 1e-6)

                ep_src = list(recent_episodes) if recent_episodes else update_episodes
                mean_ep_reward = statistics.fmean(e.total_reward for e in ep_src) if ep_src else 0.0
                mean_floor = statistics.fmean(e.final_floor for e in ep_src) if ep_src else 0.0
                max_floor = max((e.final_floor for e in ep_src), default=0)
                win_rate = sum(1 for e in ep_src if e.outcome == RunOutcome.VICTORY) / len(ep_src) if ep_src else 0.0
                vram_mb = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else (vram_pre.allocated_bytes if vram_pre else 0)) / 1048576.0
                low_hp_tot = diversity.low_hp_rest_heals + diversity.low_hp_rest_smiths + diversity.low_hp_rest_other
                low_hp_heal_rate = diversity.low_hp_rest_heals / float(low_hp_tot) if low_hp_tot > 0 else None

                record: dict[str, object] = {
                    "update": update, "env_steps": st.total_env_steps, "episodes_completed": st.episodes_completed,
                    "seed_cursor": pool.seed_cursor, "lr": current_lr, "ent_coef": current_ent,
                    "rollout_sec": round(rollout_sec, 3), "train_sec": round(train_sec, 3),
                    "update_sec": round(update_sec, 3), "steps_per_sec": round(sps, 2),
                    "policy_loss": round(metrics.policy_loss, 5), "value_loss": round(metrics.value_loss, 5),
                    "aux_loss": round(metrics.aux_loss, 5), "uniform_kl_loss": round(metrics.uniform_kl_loss, 5),
                    "kept_fraction": round(metrics.kept_fraction, 4), "dropped_stale": dropped_stale,
                    "shaping_scale": round(current_shaping, 4), "entropy": round(metrics.entropy, 5),
                    "combat_entropy": round(metrics.combat_entropy, 5), "strategic_entropy": round(metrics.strategic_entropy, 5),
                    "reward_entropy": round(metrics.reward_entropy, 5), "rest_entropy": round(metrics.rest_entropy, 5),
                    "card_pick_unique": diversity.unique_cards_picked, "card_pick_top5_share": round(diversity.top5_card_share, 4),
                    "low_hp_rest_heals": diversity.low_hp_rest_heals, "low_hp_rest_smiths": diversity.low_hp_rest_smiths,
                    "low_hp_heal_rate": round(low_hp_heal_rate, 4) if low_hp_heal_rate is not None else None,
                    "approx_kl": round(metrics.approx_kl, 6), "clip_fraction": round(metrics.clip_fraction, 4),
                    "grad_norm": round(metrics.grad_norm, 4), "explained_variance": round(metrics.explained_variance, 4),
                    "epochs_run": metrics.epochs_run, "mean_ep_reward_100": round(mean_ep_reward, 3),
                    "mean_floor_100": round(mean_floor, 2), "max_floor_100": max_floor, "win_rate_100": round(win_rate, 4),
                    "stalled_in_update": sum(1 for e in update_episodes if e.stalled),
                    "active_workers": pool.active_workers, "vram_allocated_mb": round(vram_mb, 1),
                }
                append_jsonl(metrics_path, record)

                for tag, val in (
                    ("train/policy_loss", metrics.policy_loss), ("train/value_loss", metrics.value_loss),
                    ("train/aux_loss", metrics.aux_loss), ("train/uniform_kl_loss", metrics.uniform_kl_loss),
                    ("train/entropy", metrics.entropy), ("train/approx_kl", metrics.approx_kl),
                    ("train/clip_fraction", metrics.clip_fraction), ("train/grad_norm", metrics.grad_norm),
                    ("train/explained_variance", metrics.explained_variance), ("train/lr", current_lr),
                    ("rollout/steps_per_sec", sps), ("rollout/mean_ep_reward_100", mean_ep_reward),
                    ("rollout/mean_floor_100", mean_floor), ("rollout/win_rate_100", win_rate),
                    ("diag/combat_entropy", metrics.combat_entropy), ("diag/strategic_entropy", metrics.strategic_entropy),
                    ("diag/reward_entropy", metrics.reward_entropy), ("diag/rest_entropy", metrics.rest_entropy),
                    ("system/vram_allocated_mb", vram_mb), ("system/active_workers", pool.active_workers),
                ):
                    writer.add_scalar(tag, val, st.total_env_steps)
                if low_hp_heal_rate is not None:
                    writer.add_scalar("diag/low_hp_heal_rate", low_hp_heal_rate, st.total_env_steps)

                logger.info(
                    "Upd %d/%d [MP×%d] | steps=%d (%.1f sps, wait=%.1fs tr=%.2fs) | eps=%d fl=%.2f(max=%d) wr=%.1f%% rew=%.2f | pg=%.4f vf=%.4f ent=%.3f kl=%.4f ev=%.3f",
                    update, args.total_updates, args.actor_procs, st.total_env_steps, sps, rollout_sec, train_sec,
                    st.episodes_completed, mean_floor, max_floor, 100.0 * win_rate, mean_ep_reward,
                    metrics.policy_loss, metrics.value_loss, metrics.entropy, metrics.approx_kl, metrics.explained_variance,
                )

                if update % args.save_every == 0 or update == args.total_updates or stop_flag():
                    ckpt_extra = {
                        "characters": list(characters), "ascension": args.ascension,
                        "ema_updates": st.ema.updates,
                        "popart_state": st.popart.state_dict() if st.popart is not None else None,
                        "watchdog_state": st.watchdog.state_dict(),
                        "curriculum_state": st.curriculum.state_dict() if args.auto_curriculum else None,
                    }
                    save_checkpoint(
                        ckpt_dir / "latest.pt", model=st.model, ema=st.ema, optimizer=st.optimizer, ppo_config=st.ppo_cfg,
                        update_count=update, total_env_steps=st.total_env_steps, episodes_completed=st.episodes_completed,
                        seed_cursor=pool.seed_cursor, best_eval_score=st.best_eval_score, extra=ckpt_extra,
                    )
                    if update % (args.save_every * 5) == 0:
                        save_checkpoint(
                            ckpt_dir / f"update_{update:06d}.pt", model=st.model, ema=st.ema, optimizer=st.optimizer,
                            ppo_config=st.ppo_cfg, update_count=update, total_env_steps=st.total_env_steps,
                            episodes_completed=st.episodes_completed, seed_cursor=pool.seed_cursor,
                            best_eval_score=st.best_eval_score, extra=ckpt_extra,
                        )

                if args.eval_every > 0 and (update % args.eval_every == 0) and not stop_flag():
                    evaluator.trigger(update)
        finally:
            evaluator.close()
            if steam_rp is not None:
                steam_rp.stop()
            writer.flush()
            writer.close()
    return 0
