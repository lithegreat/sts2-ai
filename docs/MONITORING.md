# 实时训练监控指南

本项目提供三种互补的训练监控方式，覆盖从“3 秒一眼看懂训练全局”到“研究员级标量曲线”和“Steam 好友状态播报”的全场景需求。

---

## 一、实时中文 Web 作战大屏（`coop_monitor.py`，推荐）

零第三方依赖（仅使用 Python 标准库 `http.server`），纯只读尾部解析运行日志，对训练零干扰，页面每 **5 秒**自动静默刷新，同时兼容 **2P / 3P / 4P 与混合人数**训练。

### 启动方式

在仓库根目录运行：

```bash
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765
```

然后在浏览器访问 **`http://127.0.0.1:8765/`**（WSL2 下 Windows 浏览器访问 `http://localhost:8765/` 同样可用）。

常用参数：
- `--run-root <dir>`：运行目录根路径（默认 `artifacts/runs`）
- `--run-name <name>`：初始默认打开的运行名称（默认优先选中正在运行的最新训练）
- `--host <ip>` / `--port <port>`：监听地址与端口（默认 `127.0.0.1:8765`）

### 核心视图

1. **顶部控制台**
   - 自动发现 `artifacts/runs/` 下所有合作运行（绿点标示活跃运行、灰点标示历史归档），切换运行自动同步 URL `?run=` 并每分钟刷新运行列表；
   - 支持按人数筛选（`全部` / `1P` / `2P` / `3P` / `4P`）与滚动近窗切换（`近 400 / 1200 / 3000 局`），全页图表联动更新。
2. **全局进度与红绿灯健康体检**
   - 最佳盲测胜率进度条（含 95% 置信区间、分人数盲测成绩、3P/4P 不退化红线、`SpireNet-Universal` / 6 专精基线标记与目标线）；
   - 当前阶段状态灯（`全速训练中` / `冷编译预热中` / `盲测评估中` / `已达标` / `未运行`）、距下次盲测倒计时与 GPU 反传/等采样耗时占比条；
   - GPU 显存与利用率、吞吐（步/秒）、有效反传速率、学习率/热身进度、Host P99 延迟、策略 KL、价值拟合 EV、单人教师蒸馏、策略陈旧度、RLOO 兄弟命中率与系统可用内存以 🟢/🟡/🔴 直观呈现。
3. **Learner 诊断与六教师单人蒸馏面板**
   - **策略 KL（`approx_kl`）与价值解释方差（`EV`）双曲线图**，实时判断 PPO 更新是否稳定、Critic 拟合是否健康；
   - **六教师单人蒸馏 & Random-Ban 泛化面板**：展示 `solo-only` 策略 KL、价值蒸馏 MSE、首选动作一致率、`lr_scale`、6 角色各自离 v2.2 专精教师的 KL 柱状条，以及禁卡局 vs 正常局胜率对比。
4. **1P / 2P / 3P / 4P 自适应阵容分析**
   - 分人数段统计卡片（并排展示 `1P / 2P / 3P / 4P` 各自胜率、均层、目标采样权重 vs 实际占比与 3P/4P 红线；点击卡片即可快速筛选）；
   - **2P 6×6 角色双人热力图**（15%–85% 宽色阶，含局数、均层、采样权重与 A8 桥梁标记 🌉）；
   - **全人数通用 6 角色综合胜率柱状图** + **最弱 / 最强阵容 Top 10 排行榜**。
5. **生存漏斗、头号杀手与实时战报**
   - 从 1 层到三幕最终双 Boss 通关的 **8 阶生存漏斗**，一眼看出掉人最严重的幕数与 Boss 节点；
   - **头号杀手 Boss / 敌人 Top 10**（按败局击杀数排序）；
   - 盲测里程碑趋势折线图（混合模式叠加综合 / 2P / 3P / 4P 四条曲线）、自适应 0–100% 纵轴的近窗采样胜率与均层走势，以及最近 25 局实况滚动战报。

---

## 二、TensorBoard 桥接（`spirenet_tb_bridge.py`）

用于需要平滑滑块、多运行叠加对比或深入排查 PPO 底层标量（损失函数、各屏幕熵、Explained Variance 等）的场景：

```bash
# 在 python/ 目录下持续增量同步日志到 <run_dir>/tb
python -m sts2_rl.spirenet_tb_bridge --run-dir ../artifacts/runs/spirenet_coop_2p_v22_a10_all6

# 清理旧事件并干净重建
python -m sts2_rl.spirenet_tb_bridge --run-dir ../artifacts/runs/spirenet_coop_2p_v22_a10_all6 --rebuild --once

# 启动 TensorBoard 查看（浏览器打开 http://localhost:6006）
tensorboard --logdir ../artifacts/runs/spirenet_coop_2p_v22_a10_all6/tb --port 6006
```

---

## 三、Steam 好友状态展示（`steam_presence.py`）

训练期间可将当前胜率、均层与更新步数以紧凑单行展示在 Steam 好友列表中（自动过滤仅统计普通对局，统一使用 46 层标准分母）。

---

## 四、上游内置静态报表（`dashboard.html`）

`spire.train` 每 2 分钟会在运行目录自动生成单文件 `<run_dir>/dashboard.html`，可直接在浏览器离线打开或用 `python3 -m http.server` 预览。

---

- 返回文档总索引：[docs/README.md](./README.md)
- 多人训练与调优详解：[docs/SPIRENET_COOP.md](./SPIRENET_COOP.md)
