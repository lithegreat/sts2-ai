"""Self-contained zero-dependency HTML + inline SVG training dashboard (SpireNet dashboard.py style).

Usage:
    python -m sts2_rl.dashboard --run <run_dir> [--out <run_dir>/dashboard.html]
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .eval import wilson_interval

MAX_POINTS = 500


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _downsample(xs: list[float], ys: list[float], limit: int = MAX_POINTS) -> tuple[list[float], list[float]]:
    n = len(xs)
    if n <= limit:
        return xs, ys
    step = n / float(limit)
    out_x: list[float] = []
    out_y: list[float] = []
    for i in range(limit):
        idx = min(n - 1, int(i * step))
        out_x.append(xs[idx])
        out_y.append(ys[idx])
    if out_x[-1] != xs[-1]:
        out_x.append(xs[-1])
        out_y.append(ys[-1])
    return out_x, out_y


def _svg_line_chart(
    title: str,
    series: Sequence[tuple[str, str, list[float], list[float]]],
    *,
    y_suffix: str = "",
    y_min: float | None = None,
    y_max: float | None = None,
    width: int = 560,
    height: int = 210,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 16, 28, 30
    all_x = [x for _, _, xs, _ in series for x in xs if math.isfinite(x)]
    all_y = [y for _, _, _, ys in series for y in ys if math.isfinite(y)]
    if not all_x or not all_y:
        return (
            f'<div class="card"><h3>{html.escape(title)}</h3>'
            f'<div class="empty">暂无数据</div></div>'
        )

    xmin, xmax = min(all_x), max(all_x)
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin = min(all_y) if y_min is None else y_min
    ymax = max(all_y) if y_max is None else y_max
    if ymax <= ymin:
        ymax = ymin + 1.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sx(v: float) -> float:
        return pad_l + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (v - ymin) / (ymax - ymin) * ph

    grid_lines: list[str] = []
    for k in range(5):
        frac = k / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#30363d" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="#8b949e" font-size="10">{yv:.3g}{html.escape(y_suffix)}</text>'
        )

    paths: list[str] = []
    legend: list[str] = []
    for name, color, xs, ys in series:
        dxs, dys = _downsample(xs, ys)
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(dxs, dys) if math.isfinite(x) and math.isfinite(y))
        if pts:
            paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
            last_v = dys[-1]
            legend.append(
                f'<span class="leg"><i style="background:{color}"></i>{html.escape(name)}: <b>{last_v:.3g}{html.escape(y_suffix)}</b></span>'
            )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart">'
        + "".join(grid_lines)
        + "".join(paths)
        + f'<text x="{pad_l}" y="{height - 6}" fill="#8b949e" font-size="10">upd {int(xmin)}</text>'
        + f'<text x="{width - pad_r}" y="{height - 6}" text-anchor="end" fill="#8b949e" font-size="10">upd {int(xmax)}</text>'
        + "</svg>"
    )
    return (
        f'<div class="card"><h3>{html.escape(title)}</h3>'
        f'<div class="legend">{"".join(legend)}</div>{svg}</div>'
    )


def generate_dashboard_html(run_dir: Path, *, output_path: Path | None = None) -> Path:
    """Build a self-contained HTML dashboard from run_dir/metrics.jsonl and config.json."""
    metrics_path = run_dir / "metrics.jsonl"
    rows = _read_jsonl(metrics_path)
    train_rows = [r for r in rows if "policy_loss" in r]
    eval_rows = [r for r in rows if r.get("event") == "eval" or ("eval_win_rate" in r and "policy_loss" not in r)]

    cfg: dict[str, Any] = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cfg = {}

    last = train_rows[-1] if train_rows else {}
    last_eval = eval_rows[-1] if eval_rows else {}
    best_eval_wr = max((float(r.get("eval_win_rate", 0.0)) for r in eval_rows), default=0.0)

    ev_eps = int(last_eval.get("eval_episodes", 0) or cfg.get("eval_episodes", 0) or 0)
    ev_wr = float(last_eval.get("eval_win_rate", 0.0))
    ci_lo, ci_hi = wilson_interval(int(round(ev_wr * ev_eps)), ev_eps) if ev_eps > 0 else (0.0, 0.0)

    def _series(src: list[dict[str, Any]], key: str, scale: float = 1.0) -> tuple[list[float], list[float]]:
        xs: list[float] = []
        ys: list[float] = []
        for r in src:
            if key in r and "update" in r:
                xs.append(float(r["update"]))
                ys.append(float(r[key]) * scale)
        return xs, ys

    c_win = _svg_line_chart(
        "胜率趋势（Train / Eval %）",
        [
            ("Train Win%", "#58a6ff", *_series(train_rows, "win_rate", 100.0)),
            ("Eval Win%", "#3fb950", *_series(eval_rows, "eval_win_rate", 100.0)),
        ],
        y_suffix="%",
        y_min=0.0,
        y_max=100.0,
    )
    c_floor = _svg_line_chart(
        "平均 / 最高楼层",
        [
            ("Train Mean", "#58a6ff", *_series(train_rows, "mean_floor")),
            ("Train Max", "#d29922", *_series(train_rows, "max_floor")),
            ("Eval Mean", "#3fb950", *_series(eval_rows, "eval_mean_floor")),
        ],
        y_min=0.0,
    )
    c_speed = _svg_line_chart(
        "吞吐与耗时（SPS / s）",
        [
            ("Steps/sec", "#a371f7", *_series(train_rows, "steps_per_sec")),
            ("Rollout s", "#58a6ff", *_series(train_rows, "rollout_sec")),
            ("Train s", "#f78166", *_series(train_rows, "train_sec")),
        ],
        y_min=0.0,
    )
    c_ent = _svg_line_chart(
        "分屏幕策略熵",
        [
            ("Combat", "#58a6ff", *_series(train_rows, "combat_entropy")),
            ("Strategic", "#3fb950", *_series(train_rows, "strategic_entropy")),
            ("Reward", "#d29922", *_series(train_rows, "reward_entropy")),
            ("Rest", "#f78166", *_series(train_rows, "rest_entropy")),
        ],
        y_min=0.0,
    )
    c_opt = _svg_line_chart(
        "优化诊断（KL / Explained Variance / Value Loss）",
        [
            ("Approx KL x100", "#f78166", *_series(train_rows, "approx_kl", 100.0)),
            ("Explained Var", "#3fb950", *_series(train_rows, "explained_variance")),
            ("Value Loss", "#d29922", *_series(train_rows, "value_loss")),
        ],
    )

    fatal_rows_html = ""
    top_fatal = last_eval.get("top_fatal_encounters", [])
    if isinstance(top_fatal, list) and top_fatal:
        trs = "".join(
            f"<tr><td>{html.escape(str(r.get('encounter', '')))}</td>"
            f"<td>{int(r.get('seen', 0))}</td>"
            f"<td>{int(r.get('deaths', 0))}</td>"
            f"<td>{100.0 * float(r.get('death_rate', 0.0)):.1f}%</td>"
            f"<td>{100.0 * float(r.get('mean_hp_loss_ratio', 0.0)):.1f}%</td></tr>"
            for r in top_fatal
        )
        fatal_rows_html = (
            '<div class="card full"><h3>最近评测头号致死遭遇战</h3>'
            "<table><thead><tr><th>遭遇战</th><th>出现次数</th><th>死亡数</th><th>致死率</th><th>场均掉血</th></tr></thead>"
            f"<tbody>{trs}</tbody></table></div>"
        )

    title_str = f"STS2 RL 看板 — {run_dir.name}"
    ci_str = f"[{100.0 * ci_lo:.1f}%, {100.0 * ci_hi:.1f}%]" if ev_eps > 0 else "—"
    kpis = [
        ("当前 Update", str(last.get("update", 0))),
        ("累计样本步数", f"{int(last.get('env_steps', 0)):,}"),
        ("完成对局数", f"{int(last.get('episodes_completed', 0)):,}"),
        ("当前吞吐", f"{float(last.get('steps_per_sec', 0.0)):.1f} sps"),
        ("最近训练均层", f"{float(last.get('mean_floor', 0.0)):.2f}"),
        ("最新评测胜率", f"{100.0 * ev_wr:.1f}% {ci_str}"),
        ("历史最佳评测胜率", f"{100.0 * best_eval_wr:.1f}%"),
        ("解释方差 (EV)", f"{float(last.get('explained_variance', 0.0)):.3f}"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-l">{html.escape(k)}</div><div class="kpi-v">{html.escape(v)}</div></div>'
        for k, v in kpis
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title_str)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0d1117; color:#c9d1d9; margin:0; padding:20px; }}
  h1 {{ margin:0 0 14px 0; font-size:22px; color:#f0f6fc; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px; }}
  .kpi-l {{ font-size:12px; color:#8b949e; }}
  .kpi-v {{ font-size:18px; font-weight:600; margin-top:4px; color:#f0f6fc; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:14px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:14px; }}
  .card.full {{ grid-column:1 / -1; }}
  .card h3 {{ margin:0 0 8px 0; font-size:14px; color:#f0f6fc; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:12px; font-size:12px; margin-bottom:6px; color:#8b949e; }}
  .leg i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:middle; }}
  .chart {{ width:100%; height:auto; display:block; }}
  .empty {{ padding:32px 0; text-align:center; color:#8b949e; font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid #30363d; padding:6px 8px; text-align:left; }}
  th {{ color:#8b949e; }}
</style>
</head>
<body>
  <h1>{html.escape(title_str)}</h1>
  <div class="kpis">{kpi_html}</div>
  <div class="grid">{c_win}{c_floor}{c_speed}{c_ent}{c_opt}{fatal_rows_html}</div>
</body>
</html>
"""
    out = output_path if output_path is not None else (run_dir / "dashboard.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate self-contained HTML training dashboard.")
    p.add_argument("--run", type=Path, required=True, help="Run directory containing metrics.jsonl.")
    p.add_argument("--out", type=Path, default=None, help="Output HTML file path (default: <run>/dashboard.html).")
    args = p.parse_args(argv)
    out = generate_dashboard_html(args.run, output_path=args.out)
    print(f"Dashboard written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
