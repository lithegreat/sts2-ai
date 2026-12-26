"""Live web monitor for the co-op outcome-head refit (:mod:`sts2_rl.coop_outcome_heads`).

    PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_outcome_monitor --port 8766

Zero third-party dependencies beyond NumPy, which reads the collected shards.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .coop_outcome_heads import DEFAULT_OUT

PROGRESS = re.compile(r"^\[(train_low|eval_low|train|eval)\] (\d+)/(\d+) games, (\d+) wins, (\d+) dropped, (\d+) decisions/s, "
                      r"feature/action match ([\d.]+), elapsed (\d+) min, eta (\d+) min")
EPOCH = re.compile(r"^epoch (\d+): validation loss ([\d.]+)")
FINISHED = re.compile(r"^HEADS_PIPELINE_EXIT=(\d+)")
SPLITS = ("train", "eval", "train_low", "eval_low")

# Pass marks, fixed before the results were in.
MAX_MEAN_ERROR, MAX_BIN_ERROR, MIN_BIN_GAMES, MIN_AUC = 0.05, 0.10, 30, 0.70
MIN_LOW_BIN_GAMES = 100

_shard_cache: dict[Path, tuple[float, dict[str, Any]]] = {}


def parse_log(text: str) -> dict[str, Any]:
    progress: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    losses: list[float] = []
    exit_code: int | None = None
    notes: list[str] = []
    for line in text.splitlines():
        if m := PROGRESS.match(line):
            keys = ("done", "total", "wins", "dropped", "speed", "match", "elapsed_min", "eta_min")
            values = [float(v) for v in m.groups()[1:]]
            progress[m.group(1)].append(dict(zip(keys, values)))
        elif m := EPOCH.match(line):
            losses.append(float(m.group(2)))
        elif m := FINISHED.match(line):
            exit_code = int(m.group(1))
        if line and not line.startswith((" ", "}", "{")):
            notes.append(line)
    return {"progress": progress, "losses": losses, "exit_code": exit_code, "tail": notes[-12:]}


def verdict(metrics: dict[str, Any]) -> dict[str, bool | None]:
    """Each pass mark for one party size; None when there is not enough data to judge."""
    bins = [b for b in metrics["calibration"] if b["games"] >= MIN_BIN_GAMES]
    return {
        "mean": abs(metrics["predicted"] - metrics["win_rate"]) <= MAX_MEAN_ERROR,
        "bins": all(abs(b["predicted"] - b["actual"]) <= MAX_BIN_ERROR for b in bins) if bins else None,
        "brier": metrics["brier"] < metrics["brier_constant"],
        "auc": None if metrics["auc"] is None else metrics["auc"] >= MIN_AUC,
    }


def low_verdict(metrics: dict[str, Any]) -> dict[str, bool | None]:
    """Disadvantaged games are judged on the bins below 60% only, each needing enough games."""
    bins = [b for b in metrics["calibration"] if b["predicted"] < 0.6]
    judged = len(bins) == 3 and all(b["games"] >= MIN_LOW_BIN_GAMES for b in bins)
    return {"mean": None, "brier": None, "auc": None,
            "bins": all(abs(b["predicted"] - b["actual"]) <= MAX_BIN_ERROR for b in bins) if judged else None}


def _shard_games(path: Path) -> dict[str, Any]:
    """Per finished game of one shard: party size, ascension, won, sampled positions."""
    import numpy as np

    mtime = path.stat().st_mtime
    cached = _shard_cache.get(path)
    if cached is None or cached[0] != mtime:
        with np.load(path) as shard:
            games: dict[str, Any] = {"saved": len(shard["game_ids"]), "rows": []}
            if "game" in shard:
                _, first, counts = np.unique(shard["game"], return_index=True, return_counts=True)
                games["rows"] = [(int(p), int(a), float(w), int(n)) for p, a, w, n in zip(
                    shard["party"][first], shard["asc"][first], shard["win"][first], counts)]
        cached = _shard_cache[path] = (mtime, games)
    return cached[1]


def collection_summary(directory: Path) -> dict[str, Any]:
    saved, rows = 0, []
    for path in sorted(directory.glob("shard*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        games = _shard_games(path)
        saved += games["saved"]
        rows.extend(games["rows"])

    def group(column: int, keys: tuple[int, ...]) -> list[dict[str, Any]]:
        out = []
        for key in keys:
            picked = [r for r in rows if r[column] == key]
            if picked:
                out.append({"key": key, "games": len(picked), "wins": int(sum(r[2] for r in picked)),
                            "samples": sum(r[3] for r in picked)})
        return out

    return {"saved": saved, "samples": sum(r[3] for r in rows), "by_party": group(0, (2, 3, 4)),
            "by_ascension": group(1, (10, 5, 0))}


def _processes() -> dict[str, str | None]:
    """What the pipeline is doing right now, and whether co-op training is back."""
    step, training = None, None
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if "sts2_rl.coop_outcome_heads" in argv:
            step = "fit" if "fit" in argv else "eval" if "eval" in argv else "train"
            if "--disrupt" in argv:
                step += "_low"
        if "sts2_rl.spirenet_coop_autopilot" in argv:
            training = "running"
    return {"step": step, "training": training}


def _system() -> dict[str, Any]:
    info: dict[str, Any] = {}
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        out = subprocess.run([smi, "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             check=True).stdout.splitlines()[0]
        info["gpu_util"], info["gpu_used_mb"], info["gpu_total_mb"] = (float(v) for v in out.split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        pass
    try:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        info["ram_total_gb"] = int(mem["MemTotal"].split()[0]) / 1048576
        info["ram_used_gb"] = info["ram_total_gb"] - int(mem["MemAvailable"].split()[0]) / 1048576
    except (OSError, KeyError, ValueError):
        pass
    return info


def snapshot(out_dir: Path) -> dict[str, Any]:
    log_path = out_dir / "pipeline.log"
    log = parse_log(log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else "")
    procs = _processes()
    if log["exit_code"] is not None:
        phase = "done" if log["exit_code"] == 0 else "failed"
    else:
        phase = procs["step"] or "stopped"

    report = None
    report_path = out_dir / "report.json"
    # A report older than this run's log is left over from an earlier one.
    if phase == "done" and report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for name, split in report.items():
            for variant in split.values():
                for metrics in variant.values():
                    metrics["pass"] = (low_verdict if name == "eval_low" else verdict)(metrics)
    return {"now": time.time(), "phase": phase, "training": procs["training"], **log, "report": report,
            "splits": {s: collection_summary(out_dir / s) for s in SPLITS}, "system": _system()}


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>联机胜率输出头训练监控</title>
<style>
:root{--bg:#0b1020;--panel:#121a2e;--border:#243356;--text:#e6edf7;--muted:#8fa2c9;--accent:#56b4ff;--ok:#34d399;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}body{margin:0;font:13px/1.45 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text)}
header{padding:12px 18px;border-bottom:1px solid var(--border);display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-weight:700;font-size:15px}
.badge{padding:3px 10px;border-radius:999px;font-size:12px;border:1px solid var(--border)}
main{max-width:1400px;margin:0 auto;padding:14px 18px 40px;display:flex;flex-direction:column;gap:14px}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:13px 15px;overflow-x:auto}
.card h3{margin:0 0 10px;font-size:13px;color:var(--muted)}
.kpi{font-size:26px;font-weight:800}.muted{color:var(--muted);font-size:12px}
.track{height:14px;background:#0c1326;border:1px solid var(--border);border-radius:999px;overflow:hidden;margin:8px 0}
.fill{height:100%;background:linear-gradient(90deg,#3b82f6,#34d399)}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:5px 6px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
pre{margin:0;font-size:11px;color:var(--muted);white-space:pre-wrap}svg{width:100%;display:block}
</style></head><body>
<header>🎯 联机胜率输出头训练监控 <span id="phase" class="badge">加载中</span><span id="sub" class="muted"></span></header>
<main>
<div class="grid" id="kpis"></div>
<div class="grid"><div class="card"><h3>采集速度（决策步/秒）</h3><div id="speed"></div></div>
<div class="card"><h3>训练输出头：验证损失</h3><div id="loss"></div></div></div>
<div class="grid"><div class="card"><h3>劣势局训练集</h3><div id="train_low"></div></div>
<div class="card"><h3>劣势局评估集（不参与训练）</h3><div id="eval_low"></div></div></div>
<div class="grid"><div class="card"><h3>训练集（已保存的对局）</h3><div id="train"></div></div>
<div class="card"><h3>评估集（不参与训练）</h3><div id="eval"></div></div></div>
<div id="results"></div>
<div class="card"><h3>最近日志</h3><pre id="tail"></pre></div>
</main>
<script>
const $=id=>document.getElementById(id);
const EVAL_GAMES=1000;
const PHASE={train:['采集训练集','var(--accent)'],eval:['采集评估集','var(--accent)'],train_low:['采集劣势局训练集','var(--accent)'],
  eval_low:['采集劣势局评估集','var(--accent)'],fit:['训练输出头','var(--warn)'],
  done:['已完成','var(--ok)'],failed:['失败','var(--bad)'],stopped:['进程已停止','var(--muted)']};
const pct=v=>v==null?'-':(v*100).toFixed(1)+'%';
const hm=min=>min==null?'-':min>=60?`${Math.floor(min/60)} 小时 ${Math.round(min%60)} 分`:`${Math.round(min)} 分钟`;
const card=(t,v,s,frac)=>`<div class="card"><h3>${t}</h3><div class="kpi">${v}</div>${frac==null?'':`<div class="track"><div class="fill" style="width:${Math.min(100,frac*100)}%"></div></div>`}<div class="muted">${s}</div></div>`;
const last=a=>a.length?a[a.length-1]:null;
function chart(values,color){
  if(values.length<2)return '<div class="muted">数据不足</div>';
  const lo=Math.min(...values),hi=Math.max(...values),span=hi-lo||1;
  const pts=values.map((v,i)=>`${40+i*(550/(values.length-1))},${130-(v-lo)/span*110}`).join(' ');
  return `<svg viewBox="0 0 600 150"><polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>
  <text x="0" y="24" fill="#8fa2c9" font-size="11">${+hi.toFixed(3)}</text><text x="0" y="134" fill="#8fa2c9" font-size="11">${+lo.toFixed(3)}</text></svg>`;
}
function games(s){
  if(!s.saved)return '<div class="muted">还没有保存的分片（每 200 局保存一次）</div>';
  const rows=(list,label)=>list.map(r=>`<tr><td>${label(r.key)}</td><td>${r.games}</td><td>${pct(r.wins/r.games)}</td><td>${r.games-r.wins}</td><td>${r.samples}</td></tr>`).join('');
  return `<table><tr><th>分组</th><th>局数</th><th>实际胜率</th><th>输的局</th><th>样本</th></tr>${rows(s.by_party,k=>k+' 人')}${rows(s.by_ascension,k=>'A'+k)}</table>
  <div class="muted">共 ${s.saved} 局、${s.samples} 个样本</div>`;
}
const mark=v=>v==null?'<span class="muted">—</span>':v?'<span class="ok">✓</span>':'<span class="bad">✗</span>';
function results(report){
  if(!report)return '<div class="card"><h3>准确度结果</h3><div class="muted">全部完成后显示。达标线：平均预测与实际相差 ≤5 个百分点；局数 ≥30 的档位相差 ≤10 个百分点；Brier 低于恒定猜测；AUC ≥0.70。劣势局评估集：预测低于 60% 的三档各 ≥100 局且相差 ≤10 个百分点。</div></div>';
  const names={eval_low:'劣势局评估集（低胜率档的依据）',eval_seeds:'评估集（正常对局）',validation:'验证集（略偏乐观）'};
  return Object.entries(names).filter(([k])=>report[k]).map(([key,title])=>{
    let rows='';
    for(const [suffix,level] of [['','全部难度'],['_a10','仅 A10']])
      for(const [variant,label] of [['refit','新'],['original','旧']])
        for(const [party,m] of Object.entries(report[key][variant+suffix]||{})){
          const p=m.pass;
          rows+=`<tr><td>${level} ${party} ${label}</td><td>${m.games}</td><td>${pct(m.win_rate)}</td><td>${pct(m.predicted)} ${mark(p.mean)}</td>
          <td>${pct(m.floor1_predicted)} / ${pct(m.floor1_actual)}</td><td>${mark(p.bins)}</td><td>${m.brier} / ${m.brier_constant} ${mark(p.brier)}</td>
          <td>${m.auc??'-'} ${mark(p.auc)}</td><td>${m.floors_mae}</td></tr>`;
        }
    return `<div class="card" style="margin-bottom:14px"><h3>${title}</h3><table><tr><th>难度 / 人数 / 输出头</th><th>局数</th><th>实际胜率</th><th>平均预测</th>
    <th>第 1 层 预测 / 实际</th><th>分档</th><th>Brier / 恒定</th><th>AUC</th><th>层数误差</th></tr>${rows}</table>${calibration(report[key].refit)}</div>`;
  }).join('');
}
function calibration(parties){
  const color={'2p':'#56b4ff','3p':'#a78bfa','4p':'#34d399'};
  let dots='',legend='';
  for(const [party,m] of Object.entries(parties)){
    legend+=`<span style="color:${color[party]}">● ${party}</span> `;
    for(const b of m.calibration)dots+=`<circle cx="${40+b.predicted*260}" cy="${270-b.actual*260}" r="${b.games>=30?5:2.5}" fill="${color[party]}"><title>预测 ${pct(b.predicted)}，实际 ${pct(b.actual)}，${b.games} 局</title></circle>`;
  }
  return `<div style="max-width:340px;margin-top:10px"><svg viewBox="0 0 310 295"><line x1="40" y1="270" x2="300" y2="10" stroke="#8fa2c9" stroke-dasharray="4"/>
  <line x1="40" y1="270" x2="300" y2="270" stroke="#243356"/><line x1="40" y1="270" x2="40" y2="10" stroke="#243356"/>${dots}
  <text x="150" y="290" fill="#8fa2c9" font-size="11">预测胜率</text><text x="0" y="14" fill="#8fa2c9" font-size="11">实际</text></svg>
  <div class="muted">新输出头的分档校准（越贴近虚线越准；小点不足 30 局）${legend}</div></div>`;
}
async function refresh(){
  let d;
  try{d=await (await fetch('/api/status',{cache:'no-store'})).json();}catch(e){$('sub').textContent='监控服务无响应';return;}
  const [name,color]=PHASE[d.phase]||[d.phase,'var(--muted)'];
  $('phase').textContent=name;$('phase').style.color=color;
  $('sub').textContent=`联机训练：${d.training?'运行中':'已暂停'} · 更新于 ${new Date(d.now*1000).toLocaleTimeString()}`;
  const low=d.progress.train_low.length>0||d.progress.eval_low.length>0||d.phase.endsWith('_low');
  const keys=low?['train_low','eval_low']:['train','eval'],totals=low?[3000,1000]:[6000,EVAL_GAMES];
  const [t,e]=keys.map(k=>last(d.progress[k])),cur=d.phase===keys[1]?e:t;
  let left=null;
  if(d.phase===keys[0]&&t)left=t.eta_min+(t.done?totals[1]*t.elapsed_min/t.done:0)+5;
  if(d.phase===keys[1]&&e)left=e.eta_min+5;
  const prog=(p,split,total,title)=>{const live=d.phase===split&&p,saved=d.splits[split].saved;
    // Outside its own phase a split shows what is on disk: collection may have been stopped early or topped up.
    const done=live?p.done:saved,all=live?p.total:saved||total;
    return card(title,`${done} / ${all}`,live?`胜 ${p.wins} · 中断 ${p.dropped} · 本阶段剩余 ${hm(p.eta_min)}`:saved?'已保存':'尚未开始',done/all);};
  const s=d.system;
  $('kpis').innerHTML=prog(t,keys[0],totals[0],low?'劣势局训练集进度':'训练集进度')+prog(e,keys[1],totals[1],low?'劣势局评估集进度':'评估集进度')
    +card('预计全部完成',left==null?'-':new Date((d.now+left*60)*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}),left==null?'':'还需约 '+hm(left))
    +card('特征复现动作比例',cur?pct(cur.match):'-','采到的特征与模型打牌时一致的程度')
    +card('系统',s.gpu_util==null?'-':`GPU ${s.gpu_util}%`,`显存 ${(s.gpu_used_mb/1024||0).toFixed(1)} / ${(s.gpu_total_mb/1024||0).toFixed(1)} GB · 内存 ${(s.ram_used_gb||0).toFixed(1)} / ${(s.ram_total_gb||0).toFixed(1)} GB`);
  $('speed').innerHTML=chart(['train','eval','train_low','eval_low'].flatMap(k=>d.progress[k]).map(p=>p.speed),'#56b4ff');
  $('loss').innerHTML=d.losses.length?chart(d.losses,'#fbbf24')+`<div class="muted">第 ${d.losses.length} 轮，最低 ${Math.min(...d.losses)}</div>`:'<div class="muted">采集完成后开始</div>';
  $('train').innerHTML=games(d.splits.train);$('eval').innerHTML=games(d.splits.eval);
  $('train_low').innerHTML=games(d.splits.train_low);$('eval_low').innerHTML=games(d.splits.eval_low);
  $('results').innerHTML=results(d.report);
  $('tail').textContent=d.tail.join('\n');
}
refresh();setInterval(refresh,5000);
</script></body></html>
"""


def make_handler(out_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/":
                body, kind = DASHBOARD_HTML.encode("utf-8"), "text/html"
            elif self.path == "/api/status":
                body, kind = json.dumps(snapshot(out_dir)).encode("utf-8"), "application/json"
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Web monitor for the co-op outcome-head refit.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.out.resolve()))
    print(f"Outcome-head monitor listening at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
