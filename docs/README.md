# 文档索引（Documentation Index）

按使用角色和主题整理的完整文档导航，快速找到你需要的内容：

---

## 1. 玩家上手（Player）

| 文档 | 内容简介 |
|---|---|
| [在线玩家教程（GitHub Pages）](https://lithegreat.github.io/sts2-ai/) | 基于 **MkDocs Material** 的双语 Markdown 文档站点（源文档位于 [site/docs/](../site/docs/)，配置见 [mkdocs.yml](../mkdocs.yml)，由 [.github/workflows/pages.yml](../.github/workflows/pages.yml) 在正式版发布后自动构建部署）。 |
| [上手指南（GUIDE.md）](./GUIDE.md) | 开发者与训练快速入口（环境准备、测试、多人合作训练与打包速览）；面向玩家的安装/按键/面板/联机说明统一见上方 GitHub Pages（`site/docs/`）。 |

---

## 2. 架构与工程（Architecture）

| 文档 | 内容简介 |
|---|---|
| [架构与目录总览（ARCHITECTURE.md）](./ARCHITECTURE.md) | 仓库目录结构、公平观测原则（严格 POMDP）、纯 .NET 9 本地推理引擎与玩家端护栏、训练/评估种子域隔离及测试验证命令。 |
| [跨 Mod 兼容性架构与校验指南（CROSS_MOD_COMPAT.md）](../third_party/sts2-ai-core/docs/CROSS_MOD_COMPAT.md) | `Sts2AiAutoPlay` × `Sts2AiTeammate` × `sts2-ai-core` 三仓共享契约（`SharedModContract` / `CoreApiVersion` / `SharedSnmModelCache` / 同局共享 `DrawKnowledge`）、ABI 演进规则与三仓对称 CI 门禁。 |
| [Sidecar 控制模块自动化方案（SIDECAR_AUTOMATION.md）](./SIDECAR_AUTOMATION.md) | 面向未来 SpireNet `v2.3` / `v3.x` 新增特色控制模块的纯托管自动导出设计（手写稳定主干 + `torch.export` Sidecar IR / AOT 代码生成与分阶段落地路线）。 |
| [AI 编程代理指引（AGENTS.md）](../AGENTS.md) | 面向贡献者与 AI 代理的核心不变量、任务路由表与按需深读指引。 |

---

## 3. 多人合作训练与监控（Co-op Training & Monitoring）

| 文档 | 内容简介 |
|---|---|
| [多人合作微调与评估（SPIRENET_COOP.md）](./SPIRENET_COOP.md) | SpireNet 19M 2P / 3P / 4P A10 微调、WSL2 76 环境 Linux `epoll` 与零磁盘内存权重同步、全 6 角色 12 控制模块热嫁接、窄窗 SWA、RLOO 聚簇分叉、两阶段早停盲测与训练 A/B 对比。 |
| [实时训练监控指南（MONITORING.md）](./MONITORING.md) | 2P / 3P / 4P 实时中文 Web 作战大屏（`coop_monitor.py`）、TensorBoard 桥接（`spirenet_tb_bridge.py`）与 Steam 好友状态展示（`steam_presence.py`）。 |

---

## 4. 打包与发布（Packaging & Release）

| 文档 | 内容简介 |
|---|---|
| [打包与发布指南（RELEASE.md）](./RELEASE.md) | 本地一键打包、Steam 创意工坊规则自检与上传、10 国语言文案同步、GitHub Release 发版及上游 SpireNet 模型检查。 |
| [更新日志（CHANGELOG.md）](../CHANGELOG.md) | 按版本记录的玩家面向更新说明（中英双语）与开发变更。 |
