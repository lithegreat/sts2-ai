"""Co-op outcome-head refit: accuracy figures and what the monitor makes of them."""
from __future__ import annotations

import numpy as np

from sts2_rl.coop_outcome_heads import _metrics
from sts2_rl.coop_outcome_monitor import parse_log, verdict


def _games(n: int = 200) -> dict[str, np.ndarray]:
    """One 2P position per game; half of the games are won."""
    win = np.arange(n) % 2
    return {"party": np.full(n, 2), "win": win.astype(float), "game": np.arange(n),
            "floor": np.ones(n, int), "final_floor": np.where(win == 1, 48, 20)}


def test_informative_predictions_pass_and_a_stuck_head_fails() -> None:
    data = _games()
    floors = (data["final_floor"] - data["floor"]) / 50.0
    good = _metrics(np.where(data["win"] == 1, 4.0, -4.0), floors, data, 50.0)["2p"]
    assert good["auc"] == 1.0 and good["floors_mae"] == 0.0
    assert all(verdict(good).values())

    stuck = _metrics(np.full(200, -5.0), floors, data, 50.0)["2p"]  # "you lose" everywhere
    assert verdict(stuck) == {"mean": False, "bins": False, "brier": False, "auc": False}


def test_bins_with_too_few_games_are_not_judged() -> None:
    data = _games(20)
    metrics = _metrics(np.zeros(20), np.zeros(20), data, 50.0)["2p"]
    assert verdict(metrics)["bins"] is None


def test_log_parsing() -> None:
    log = parse_log(
        "[train] 50/6000 games, 42 wins, 1 dropped, 1044 decisions/s, feature/action match 0.992, "
        "elapsed 3 min, eta 386 min\n"
        "epoch 0: validation loss 0.5123\n"
        "HEADS_PIPELINE_EXIT=0\n")
    assert log["progress"]["train"][0]["done"] == 50 and log["progress"]["train"][0]["eta_min"] == 386
    assert log["losses"] == [0.5123] and log["exit_code"] == 0
