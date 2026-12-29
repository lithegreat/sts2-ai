# SpireNet 特色控制模块（Sidecar）自动化跟进方案

> **文档状态**：设计草案（待上游发布 `v2.3` / `v3.x` 新增控制模块时启动实现）。  
> **目标**：在严格保持玩家端 Mod **纯托管 .NET 9、零原生 DLL、零 P/Invoke（100% 通过 Steam 创意工坊 PE 规则 1–5 自检）**的前提下，把后续跟进上游 SpireNet 新增特色控制模块的维护成本压低到接近 ONNX。

---

## 一、背景与痛点

### 1.1 为什么不直接使用 ONNX Runtime

使用 `Microsoft.ML.OnnxRuntime` 虽然能做到通用计算图零手写算子，但会引入原生 C++ 运行时库（`onnxruntime.dll` / `libonnxruntime.so`）和 P/Invoke 调用，直接违反 Steam 创意工坊纯托管安全规则（由 `third_party/sts2-ai-core/src/Sts2Rl.PeAudit/Program.cs` 强制校验），且跨平台打包体积膨胀。

因此玩家端必须坚持 **纯 .NET 9 + SIMD（`third_party/sts2-ai-core/src/Sts2Rl.Inference/TensorOps.cs`）+ `.snm`** 路线。

### 1.2 当前真正的维护瓶颈

对照 `third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/SpireNetModel.Forward.cs` 与上游 `third_party/spirenet/py/spire/` 可见，仓库中的模型代码自然分成三层：

| 层次 | 代码位置 | 变更频率 | 维护现状 |
|---|---|---|---|
| **主干网络（Backbone）** | `SpireNetModel.Forward.cs`（Entity Embedding → `phi_var` → `phi_kid` → FiLM Transformer → Heads） | 很低 | 已高度优化（SIMD + 4 线程 tiled GEMM），无需改动 |
| **特色控制模块（Sidecar Modules）** | `SpireNetModel.V22*.cs`（如 `silent_control_v1/v2`、`ironclad_control_v1/v2`、`necro_control_v1/v2`、`coop_control_v1/v2`、`draw_top_select_v1` 等） | **高（每次上游大版本都会新增）** | `codegen_snm_loader.py` 已可生成部分加载样板，但核心特征工程与前向逻辑仍需人工逐行翻译 Python → C# |
| **模型外部护栏（UX / Coop Guards）** | `PlayerUxGuard.cs`、`CoopYieldGuard.cs`、`SpireNetCycleGuard.cs` | 低–中 | 代码量小、贴近游戏交互；已由 `codegen_ux_guard.py` 生成常量表 + `sync_spire_advisor.py --check` 防漂移，维持现状即可 |

### 1.3 参考方案：SpireMate 整网生成 C#（不采用）

[SpireMate](https://github.com/SupaNeko/SpireMate)（MIT）同样做到了无 Python、无原生库推理：构建期用 `torch.jit.trace` 追踪**整个网络**（`tools/managed/export.py`），逐算子生成 C#，权重另存为 safetensors。它面向 SpireNet `v2.1`。

不整体切换的原因：

- 需要重写推理层，影响 `.snm` 只换权重即可更新的流程、`coop_models.lock.json` 固定版本和与队友 Mod 的共享接口；
- 生成代码按设计内嵌权重校验和，换权重要重新编译；
- 逐元素张量运行时预计慢于现有 SIMD 主干（未实测），其发布包为 F32 权重（约 476 MiB，含 7 个模型）；
- 直接使用 `System.IO` 等，不符合本仓库 Mod 规则；
- 观测预处理与护栏仍需手写，整图追踪解决不了。

**`torch.jit.trace` 对 `v2.2` 不可直接使用**（`v2.2` IRONCLAD 实测，合成输入，沿用 SpireMate 的布尔运算补丁；未跑它的 C# 生成步骤）：

- 能完成追踪，示例尺寸下与 eager 输出一致（SILENT 同样如此）；
- token 数跨到另一个 `token_buckets` 补齐桶时，图执行报 `shape '[28, 1]' is invalid`（调用栈指向 `tactical_mech.py` 的 `map_dp_init`），说明追踪时的尺寸被写死；`freeze` 后的图直接段错误；
- 上游代码中有 27 处位置触发 `TracerWarning`（其中 16 处在 `ironclad_control_v1/v2`），包括 26 次“张量转 Python 布尔值”和 8 次“遍历张量”警告，这些分支或循环会按示例输入固定下来。

可借鉴之处：逐算子翻译、遇到未知算子立即失败的转换器写法，以及其算子映射表（可作为白名单起点，复用时保留 MIT 署名）。

---

## 二、核心架构洞察

分析上游 `third_party/spirenet/py/spire/*_control_v*.py`（如 `silent_control_v1.py`）可以确认两个决定性事实：

1. **计算本质全部是纯 PyTorch 张量图**  
   为了在 GPU 上做高吞吐批量训练，这些控制模块的 `forward()` 本身就已经写成纯张量运算（无游戏对象依赖），输入只有原始帧张量 `types`、`raw`、`rel` 与分段边界，卡牌/能力/遗物规则则在 `__init__` 阶段预计算并固化为静态查找表 buffer（`CardTbl`、`PromptTbl`、`PwPVec` 等）。
2. **与主干的接口高度收口，仅有 4 个标准残差通道**  
   所有已落地的特色控制模块都是零初始化的插件式残差模块，仅向以下 4 个通道累加输出：
   - `tok_delta [T, d]` → 累加到 `P_v0`（`post_kid` 钩子）或 `H`（`pre_rel` 钩子）
   - `global_pre [d]` → 累加到进入 Transformer 前的 `h[0]`
   - `global_post [d]` → 累加到 `out_norm` 之后的 `h[0]`
   - `action_logit_delta [A]` 或 `card_logit_tok [T]` → 累加到最终动作 logits（如 `CrystalMech`、`DrawTopSelectV1`）

这意味着**完全不需要把整个 SpireNet 主干重写成通用 ONNX 引擎**，只需保留稳定的手写主干，专门把“高频新增的 Sidecar 控制模块”升级为自动导出管线。

---

## 三、推荐架构：手写稳定主干 + 自动编译 Sidecar

### 3.1 两种落地形态对比

| 维度 | 方案 A（推荐）：`.snm` 内嵌精简 IR + 纯托管解释器 | 方案 B（备选）：`torch.export` → 构建期 AOT 生成 `.g.cs` |
|---|---|---|
| **导出前端** | Python 端在 **CPU + `B=1`** 下用 `torch.export` 捕获新模块的 `aten` 图（动态维度 `T / Nk / Nv / A`），做常量折叠与 CUDA `sink` 消除 | 相同 |
| **产物形态** | 紧凑指令流 + 权重/查表写入 `.snm` 的 `sidecars` 段 | 直接生成 `third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/SpireNetModel.<Mod>.g.cs` |
| **C# 运行时** | 单一纯托管执行器 `SidecarIrRunner.cs`（复用 `TensorOps.cs` 与帧级 `TensorArena`） | 编译为普通静态 C# 方法 |
| **跟进 `v2.3` / `v3.x` 成本** | **最低（最接近 ONNX）**：未引入新算子时 **C# 零改动**；配置钩子 → 导出 `.snm` → 跑 `test_spirenet_parity.py` 即完成 | **很低**：运行代码生成 → 挂载钩子 → 跑 parity 测试 |
| **创意工坊 PE 合规** | 100% 纯托管（无原生 DLL、无 P/Invoke、无 `System.Reflection.Emit`） | 100% 纯托管 |
| **单帧性能** | 极快（Sidecar 输入仅 10–60 维、MLP 隐层 32–64 维，单模块预计 < 0.2ms） | 接近手写，且可直接单步调试生成的 C# |
| **适用场景** | 持续高频跟进多个新模块，追求最少 C# 侧改动 | 模块数量较少，或个别模块需要人工排查/极致微调 |

**默认推荐方案 A**；若后续算子摸底发现某些模块存在较多复杂控制流，可混合使用（常规模块走方案 A，极个别特殊模块走方案 B 或手写）。

### 3.2 预估核心算子集（~30–40 个）

Sidecar 模块不需要实现完整 ONNX 算子库，只需覆盖特征聚合与小型残差 MLP 实际用到的核心算子：

- **逐元素算术与数学**：`add`, `sub`, `mul`, `div`, `neg`, `abs`, `sign`, `floor`, `sqrt`, `log1p`, `exp`, `clamp`, `minimum`, `maximum`
- **比较与位/逻辑运算**：`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `logical_and`, `logical_or`, `logical_not`, `bitwise_and`, `bitwise_rshift`, `where`
- **类型转换与形状变换**：`cast(i32/i64/f32/bool)`, `reshape`, `unsqueeze`, `squeeze`, `slice`, `select`, `stack`, `cat`, `expand`, `permute`
- **索引与稀疏归约（控制模块核心）**：`index_select` / `gather`（查表 `CardTbl`/`PwPVec`）、`index_add`（按 `owner` 累加到玩家/敌人/卡牌）、`scatter_reduce(amin/amax)`（求最小/最大属性，如敌人最小 WP）
- **密集归约与神经网络层**：`sum`, `amax`, `amin`, `mean`, `layer_norm(no affine)`, `linear`, `gelu(tanh)`, `silu`, `relu`

### 3.3 过渡期轻量优化（如果不立即引入图导出）

若某一阶段只需跟进 1–2 个小模块、暂不启动图导出器，也可先通过以下两项低成本措施减半手写量：
1. **将 `codegen_snm_loader.py` 扩展到常量与全模块**：自动生成 `*Data`、`Load*()` 以及位标志/查表列索引常量（如 `IC1_CB_*`、`ScIs*`）。
2. **抽取公共实体索引与 MLP 原语**：在单帧内一次扫描 `EntGlobal`/`EntDecision`/`EntSeat`/`EntCreature` 生成共享 `FrameEntityIndex`（所有控制模块复用），并统一 `ApplyResidualMlp` 调用，消除各 `V22*.cs` 中重复的四段式扫描代码。

---

## 四、分阶段零风险实施路线

> **核心原则**：现有已验证通过的 `v2.2` 手写模块（`SpireNetModel.V22*.cs`）**全部保留不动**，新旧管线并行共存，零回归风险。

### Phase 0：算子与可导出性摸底（无业务代码改动）
1. 编写一次性分析脚本，在现有 Python `.venv` 中对代表性上游模块（`silent_control_v1`、`ironclad_control_v2`、`draw_top_select_v1`、`coop_control_v2`）执行 `torch.export`（CPU、`B=1`、动态维度 `T / Nk / Nv / A`）。不用 `torch.jit.trace`（见 1.3 节，它会静默写死分支与尺寸）；`torch.export` 遇到数据相关分支通常直接报错，但尚未在上述模块上验证。
2. 统计并冻结：
   - 完整 `aten` 算子白名单；
   - 依赖运行期张量值的 Python `if` 分支与张量遍历清单及对应改写方式（1.3 节的警告表明现有模块中确实存在）；
   - 空分段（`Nk=0` / `Nv=0` / `A=0`）时的导出行为。

### Phase 1：最小原型与同帧 Parity 闭环
1. 定义 `.snm` Sidecar IR 二进制段格式（版本号向后兼容现有 `.snm` 读取器）。
2. 在 `python/sts2_export/` 实现最小 IR 导出器（含常量折叠、dtype 规整与 CUDA `sink` 退化检查）；遇到白名单之外的算子立即失败。
3. 在 `third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/` 实现纯托管 `SidecarIrRunner.cs` 与基于 `ArrayPool<T>` 的帧级 `TensorArena`。
4. 用 Phase 0 选定的 2–3 个 `v2.2` 模块作为黄金基准，对比 **PyTorch ↔ 手写 C# ↔ Sidecar IR** 三端输出：
   - 验证最大浮点误差满足 `python/tests/test_spirenet_parity.py` 阈值；
   - 输入须与导出时的示例尺寸不同，跨多个 `token_buckets` 桶并包含空分段，避免尺寸写死漏检；
   - 验证单帧推理延迟与每帧堆分配（目标：稳态零额外 GC 压力）；
   - 验证 `python scripts/package_player_mod.py` 的 `Sts2Rl.PeAudit` 0 违规通过。

### Phase 2：接入通用 Sidecar 钩子
1. 在 `SpireNetModel.Loader.cs` 中加载 `.snm` 的 `sidecars` 列表（每项携带 `hook_point`：`pre_rel` / `post_kid` / `post_norm` / `logit`）。
2. 在 `SpireNetModel.Forward.cs` 的 4 个标准钩子点统一循环执行对应 Sidecar 并累加残差。

### Phase 3：接管 `v2.3` / `v3.x` 新模块
1. 自下一个上游版本起，所有新增特色控制模块默认通过 Sidecar IR 管线导出；
2. 仅当上游引入白名单之外的新 `aten` 算子时，在 `SidecarIrRunner.cs` 增补对应算子实现及单元测试；
3. 老 `v2.2` 手写模块按需保留或逐步迁移。

---

## 五、关键工程风险与防雷清单

1. **动态维度下界与空分段（`Nk == 0` / `Nv == 0` / `A == 0`）**  
   非战斗界面（事件、商店、选牌等）经常出现空 kids 或空 vars；`torch.export` 必须配置允许下界为 `0` 的动态维度（或对空分段在执行器入口显式短路保护），并在 parity 测试中覆盖战斗外帧。
2. **CUDA 专属 `sink` 防原子冲突技巧**  
   上游模块中常见 `sink = _SC_SINK if dev.type == "cuda" else 1`（如 `silent_control_v1.py`）。导出阶段必须固定在 **CPU + `B=1`** 下进行，确保 `sink` 退化为 `1`（或在导出 pass 中化简为纯 `index_add`）。
3. **运行期数据相关 Python 分支**  
   若未来上游在某个模块 `forward()` 中写了依赖张量值的 Python `if`，需在导出 wrapper 中改写为 `torch.where` 或按钩子拆分子图，不要在运行时引入复杂动态控制流虚拟机。
4. **每帧零 GC 抖动**  
   执行器中间张量全部从帧级 `TensorArena`（底层 `ArrayPool<float>` / `ArrayPool<int>`）租借，单帧 `Predict()` 结束时在 `finally` 中统一归还，避免高速自动出牌（`0.10s`）或联机多帧刷新时触发 GC 卡顿。
5. **Steam 创意工坊 PE 合规红线**  
   `SidecarIrRunner.cs` 严禁使用 `System.Reflection.Emit`、`NativeLibrary`、`DllImport`、`unsafe`、`System.IO` 或 `Environment.ProcessorCount`；每次改动必须通过 `python scripts/package_player_mod.py` 的 `Sts2Rl.PeAudit` 检查。
6. **跨端数值对齐验收**  
   所有通过新管线导出的模块必须纳入 `python/tests/test_spirenet_parity.py`（涵盖单人 6 角色与多人合作帧），确保 `.snm` 与 PyTorch 数值强一致。
