# REWIND 工程实现计划书（Coding Agent Executable Spec）

> 本文件放在项目根目录，交给 Coding Agent 按 Phase 0 → Phase 3 顺序实现、单测并交付。所有模块边界、数据结构、防作弊硬约束、预算口径与验收命令均已写死，避免 Agent 自行发挥导致实验混淆。
> 本文件自成一体，实现只需要它。若仓库里有 `docs/rewind_plan.md`（研究方案的 Markdown 导出），可参考其中的动机、理论与实验设计；两者冲突时以方案为准，并在汇报中指出。

## 0. 代码基础：在 hjy8848/rewind 上实现

本项目不新建仓库，直接在 [hjy8848/rewind](https://github.com/hjy8848/rewind)（[MSR-Orchard/autoenvscaling](https://github.com/MSR-Orchard/autoenvscaling) 的 fork）里新增 `autoenvscaling/rewind/` 子包。fork 相对原版只改了沙箱与 proposer 基础设施，训练、校准、奖励逻辑与原版相同：

| fork 新增或修改 | 作用 | 对 REWIND 的影响 |
| --- | --- | --- |
| `sandbox/apptainer_backend.py`、`apptainer/proposer.def` | proposer 跑在无网络的 Apptainer 实例里（systemd user slice 限资源，模型调用走实例内 Unix socket 中转） | 不再有 Docker；任何 `docker exec` / `docker commit` 方案都不可用 |
| `sandbox/apptainer_tasks.py` | 把任务 Dockerfile 翻译成 SIF 再跑 Harbor trial；只支持 FROM（本地 SIF 基底）、WORKDIR、单源 COPY、shell RUN；网络一律 no-network；拒绝 services、mounts、多阶段等 | 生成题的分布比原文窄（不能联网装包、不能用 ENV/ARG）；B1 与 REWIND 受同样限制，对比仍公平，但和原文数字不可直接比 |
| `sandbox/offline_singularity.py`、`offline_pi.py` | Harbor 的 Singularity 环境（仅回环网络）与预装 Pi 的 solver agent | solver 尝试通过 `HarborRunner(environment_import_path=...)` 与 `AgentSpec.import_path` 加载这两个类；REWIND 的包装 agent 继承 `OfflinePi` |
| `sandbox/task_service.py`、`model_proxy.py` | proposer 在沙箱内调用 validate / solve 的回环服务，一次只允许一个子 trial | 只影响 proposer 侧速度；REWIND 的校准和训练在宿主侧跑，不经过它 |
| `validation/harbor_runner.py` | `AgentSpec.import_path`、`HarborRunner(environment_import_path=...)` | REWIND 用这两个钩子替换 agent，不改 Harbor |

原版中与本项目直接相关、必须复用而不是重写的接口：`calibration/band.py::calibrate`（4 条、靠近边界扩到 8 条、均值 ∈ [0.25, 0.75] 且 std ≥ 0.1）、`calibration/solver.py::run_solver / with_hints / reference_hints`、`rewards.py`（solver 奖励 = 测试通过比例；组内均值中心化，丢弃无方差组）、`selfplay/loop.py` 的 `rollout_fn`、`training/miles/`（DPPO）。

## 1. 项目目标与全局硬性不变量（Invariants）

本仓库实现 REWIND（面向自带 Oracle 验证解的可验证终端环境，通过“物化 Oracle 前 k 步 + Staircase 在线倒带”替代传统过滤式校准）及全部 ICML 2027 对比基线（B0–B5）与消融实验。

Coding Agent 在所有代码中必须严格遵守以下 11 条硬性不变量，违背任一条视为 Bug：

1. **Proposer 提示词严格一致**：B1（原版过滤）与 REWIND 必须共享完全相同的 Proposer 提示词（统一要求 solve.sh 按 3–10 个里程碑分步编写），禁止在 REWIND 提示词中添加“不要缩题”等额外引导；两者唯一差异只能是准入反馈函数。
2. **共享稳定性校验层**：3 次连续完整执行 oracle 均拿 1.0 分、空解得分小于 0.5，作为共享 Validation 层，同时作用于 B1、B2、B3、REWIND。
3. **无痕状态物化（脚本绝不落盘）**：构造中途状态 T_k 时禁止改 Dockerfile、禁止重建镜像或 SIF、禁止把前缀脚本写入环境磁盘。每次 solver 尝试仍是一次普通 Harbor trial，由包装 agent 在启动 Pi 之前通过 Harbor 的环境 exec（与 `OfflinePi` 使用的 `exec_as_agent` 同一机制）执行 `echo <base64> | base64 -d | bash -s`，并关闭 HISTFILE。实现不得依赖任何具体后端（Modal、Docker、Singularity 都要能跑）。
4. **起点必须可解（后缀校验）**：只有通过“后缀可解校验”（见模块 A 第 3.4 条）的 k 才能作为起点。T_k 只保留文件系统状态：oracle 会话里的 cwd、export 的环境变量、已启动的进程都不会带给 solver，后缀校验正是为了排除依赖这些状态的 k。
5. **不做快照**：Apptainer 后端没有 `docker commit` 的对应物，每次尝试都重新执行前 k 步。依赖后台常驻进程（数据库、Web 服务）的 k 由后缀校验排除，不做服务重放。
6. **Staircase 统计口径隔离**：在线回退触发器（连续 2 次组均值 ≥ 0.75 则 k* 退到前一个可用起点，连续 2 次 ≤ 0.25 则 k* 进到后一个可用起点）只统计从 k* 启动的主训练组（75%），绝对禁止将 25% 从 k* 的前一个可用起点启动的混合组混入统计。当 k* = 0 时取消混合（100% 从 0 启动）。
7. **预算全量记账与对齐**：所有条件（B1/B2/B3/REWIND 及选做项）必须通过同一个 BudgetLedger 记录 API token/美元、GPU 秒数、训练 rollout 数、校准 rollout 数、B2 拒绝采样开销。各条件以 `budget.gpu_hours_total`（含校准与 SFT 采样）作为统一停止条件，不按训练步数对齐。
8. **评测零泄露**：所有评测（Terminal-Bench 2.1 及留出难题集）一律强制 k = 0 从头运行，严禁注入任何 Oracle 信息。
9. **统一 harness**：所有条件与评测使用同一 system prompt、同一工具集、同一 `base_max_turns`（仅 B3 按规则放宽）。中性提示是否开启是全局开关，第一周决定后对所有条件与评测同时生效，只有消融配置可以单独改它。
10. **B2 禁止稻草人实现**：B2 的 SFT 数据必须来自强模型在容器内跑出的真实多轮工具调用成功轨迹（格式与 Qwen3.5-9B 一致），禁止把声明式 solve.sh 机械包装成 tool-call。
11. **训练口径沿用原版**：校准规则（`band.calibrate`）、solver 奖励（测试通过比例）、优势计算（组内均值中心化、丢弃无方差组）、RL 算法（Miles + DPPO）与原版完全一致，B1 与 REWIND 共用。二值奖励只作为消融。

## 2. 仓库目录结构

Agent 在 fork 里新增以下文件（原版模块只通过 import 复用；需要改原版文件时，改动必须最小并在汇报里列出）：

```
hjy8848/rewind/
├── autoenvscaling/rewind/
│   ├── __init__.py
│   ├── schemas.py                # 全部 Pydantic 数据模型与 JSONL 序列化
│   ├── ledger.py                 # 统一预算记账器 (API / GPU / Rollouts) + 预算停止判断
│   ├── oracle/
│   │   ├── step_parser.py        # 解析 # STEP、合并假步骤、校验 3-10 步
│   │   ├── step_refactor.py      # 用低成本 API 为现成题 solve.sh 离线补 # STEP
│   │   └── validator.py          # 共享校验：复用原版 validate + 3 次完整满分 + 前缀 exit 0 + 后缀可解
│   ├── agents/
│   │   ├── prefix_pi.py          # PrefixPi(OfflinePi)：启动 Pi 前执行前 k 步；B3 时不执行、只改指令
│   │   └── oracle_split.py       # OracleSplitAgent：只跑前 k 步 / 跑前 k 步后在新会话跑剩余步骤，供校验用
│   ├── runner.py                 # RewindRunner：包装 HarborRunner，把 agent 换成 PrefixPi 并传入 k
│   ├── calibration/
│   │   ├── calibrator.py         # 分层早停校准：k=0 直接调用原版 band.calibrate，其余按模块 C
│   │   └── full_sweep.py         # 第一周专用：扫全量 k 曲线 + 任务类型分类
│   ├── training/
│   │   ├── staircase_pool.py     # 任务池、k* 状态机、75/25 局部混合、k=0 锚点
│   │   ├── prompt_builder.py     # 统一 system prompt / 中性提示开关 / B3 文本注入
│   │   ├── rollout_fn.py         # 传给 selfplay.loop 的 rollout_fn：抽 k、调用 run_solver、回调 staircase
│   │   └── b2_sft_collector.py   # B2 专用：强模型多轮拒绝采样收集 + SFT 导出（复用 trajectories/export.py）
│   ├── evaluation/
│   │   ├── tb21_runner.py        # 包装原版 evals：中间点 1 遍 / 最终点 5 遍 + CI
│   │   └── heldout_runner.py     # 训练前 p_0=0 留出难题集评测
│   └── reporting/
│       ├── stopgo_report.py      # 自动生成第一周 6 项硬/软门槛判定表 + 抽检轨迹包
│       └── plot_paper_figs.py    # 自动产出论文 4 张主图 + 附录 p_k 曲线 + 预算表
├── cmd/rewind/
│   ├── base.toml                 # 全局路径、模型端点、并发上限、随机种子、budget.gpu_hours_total
│   ├── week1_stopgo.toml
│   ├── exp_b1_filter.toml
│   ├── exp_b2_sft_rl.toml
│   ├── exp_b3_text_hint.toml
│   ├── exp_rewind.toml
│   ├── exp_b4_static.toml        # 选做
│   ├── exp_b5_opsd.toml          # 选做
│   ├── ablations/                # 6 个单变量消融覆盖配置
│   └── run.sh                    # 与原版 cmd/*/run.sh 同风格的入口
└── tests/
    ├── test_rewind_step_parser.py
    ├── test_rewind_validator.py
    ├── test_rewind_prefix_agent.py
    ├── test_rewind_calibrator.py
    ├── test_rewind_staircase_pool.py
    └── test_rewind_ledger_and_baselines.py
```

配置用 TOML，与原版 `cmd/*/config.toml` 和 `Settings` 的风格一致。测试沿用原版做法：用 fake 替代 Harbor trial、模型端点和 Miles。

## 3. 核心数据结构（autoenvscaling/rewind/schemas.py）

Agent 必须使用 `pydantic>=2.0` 定义并严格校验所有落盘 JSON/JSONL，核心 Schema 如下：

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

class OracleStep(BaseModel):
    index: int                      # 1-based: 1..n
    title: str                      # 注释里的步骤说明
    script: str                     # 该步骤的纯 bash 代码
    starts_daemon: bool = False     # 是否含后台服务启动（仅作诊断；是否可作起点由后缀校验决定）

class ParsedTask(BaseModel):
    task_id: str
    task_dir: str                   # Harbor 任务路径
    instruction_path: str
    dockerfile_path: str
    test_cmd: str
    preamble: str = ""              # solve.sh 头部的 set -e 等通用声明
    steps: list[OracleStep]
    n_steps: int                    # len(steps)
    startable_k: list[int] = Field(default_factory=lambda: [0])
                                    # 通过前缀 + 后缀校验的起点，升序，恒含 0
    sliceable: bool                 # n_steps >= 3 且 startable_k 中至少有一个 k > 0
    task_category: Literal[
        "multi_stage_build",        # 多阶段构建/部署/数据流水线
        "root_cause_debug",         # 根因排障/读日志改单行
        "forensics_extract",        # 逆向/取证/信息提取
        "atomic_algorithm",         # 单文件核心算法/Kernel
        "coupled_refactor",         # 强耦合重构
        "ephemeral_state",          # 瞬时内存态
        "unknown"
    ] = "unknown"
    validated_3x: bool = False      # 完整执行连续 3 次满分
    empty_sol_score: float = 0.0    # 空解得分（须 < 0.5）

class CalibrationProbe(BaseModel):
    k: int
    n_rollouts: int
    rewards: list[float]            # 测试通过比例 [0, 1]（与原版 r_S 相同）；binary 消融时为 {0.0, 1.0}
    mean_reward: float
    variance: float

class CalibrationResult(BaseModel):
    task_id: str
    mode: Literal["filter_only", "rewind", "text_hint"]
    admitted: bool
    k_star: Optional[int] = None    # 合法起点；B1 只能为 0 或 None
    p0_mean: float
    probes: list[CalibrationProbe]
    total_cal_rollouts: int
    reject_reason: Optional[str] = None  # "too_easy" | "unrecoverable" | "zero_variance" | "unsliceable_p0_fail"

class StaircaseState(BaseModel):
    task_id: str
    n_steps: int
    startable_k: list[int]          # 来自 ParsedTask；B3 为 list(range(n_steps))
    k_star: int
    initial_k_star: int
    consecutive_high: int = 0       # 仅统计 is_primary_k=True 的组
    consecutive_low: int = 0        # 仅统计 is_primary_k=True 的组
    mastered_zero: bool = False
    sampling_weight: float = 1.0
    history: list[dict] = Field(default_factory=list)
    # history 元素: {"global_step": int, "k_used": int, "is_primary_k": bool, "mean": float, "var": float}

class BudgetEvent(BaseModel):
    timestamp: float
    exp_name: str
    phase: Literal["propose", "validate", "calibrate", "sft_collect", "train", "eval"]
    gpu_seconds: float = 0.0
    rollouts: int = 0
    api_prompt_tokens: int = 0
    api_completion_tokens: int = 0
    api_cost_usd: float = 0.0
```

## 4. 核心模块详细规格

### 模块 A：oracle/step_parser.py、step_refactor.py、validator.py

1. **解析规则（step_parser.py）**
   - 正则匹配行首 `# STEP <int>[:\s]*(.*)` 切分 solve.sh（保留脚本头部的 `set -e` 等前置声明作为通用 preamble）。
   - 假步骤自动合并：若某段去掉注释和空行后，所有命令都属于纯内存/会话态命令（cd、export、alias、unset、echo、set），则自动并入下一段（若为最后一段则并入上一段），并重新编号 1..n。
   - 后台进程检测：若脚本段包含 `service ... start/restart`、`systemctl`、`nohup`、行尾 `&`、`supervisord`、`daemon` 等特征，标记 `starts_daemon = True`。
   - 可切片判定：若解析后 n_steps 小于 3，置 `sliceable = False`（不报错，后续自动退化为 k = 0 原版逻辑）。若 n_steps 大于 10，按相邻短步骤自动合并或打回 Proposer 重写（配置项 `max_steps: 10`）。
2. **现成题库离线补标（step_refactor.py）**
   - 面向第一周复用开源题库：将原 solve.sh 发给配置的低成本 API，要求不改变任何语义，仅插入 3–10 个 `# STEP i:` 里程碑注释，确保每步结束时有可检验的文件系统产出。
   - 重构后的脚本必须通过下方 validator.py 才替换入库，失败则保留原脚本并标 `sliceable = False`。
3. **共享稳定性验证器（validator.py）**：顺序执行以下检查。第 1、2 条任一失败则整题不入候选池（对 B1/B2/B3/REWIND 一视同仁）；第 3、4 条只决定 `startable_k`。
   1. 原版 validation：直接调用原版 `validation/admission.py` 的执行类检查（参考解 ≥ 1.0、空解 < 0.5），Apptainer 后端下走 fork 的 `apptainer_tasks` 路径，不重写。
   2. 3 次连续满分校验：用 `HarborRunner` 以参考解 agent 跑 `n_attempts=3`，3 次必须全部拿到 1.0（过滤随机不稳定题）。
   3. 前缀可执行校验（仅当解析后 n_steps ≥ 3）：对每个 k ∈ {1, …, n−1}，用 `OracleSplitAgent(mode="prefix", k)` 跑一次 trial，要求前缀命令返回码为 0 且不超时（不看测试分）。
   4. **后缀可解校验**：对第 3 条通过的每个 k，用 `OracleSplitAgent(mode="suffix", k)` 跑一次 trial：先执行前 k 步，再用一次全新的 exec 调用（不继承前缀会话的 cwd、环境变量和进程）执行 preamble + steps[k..n−1]，然后由 Harbor 正常跑测试，必须拿到 1.0。通过者加入 `startable_k`。这一条保证 T_k 只靠文件系统状态就能继续解完，同时排除依赖 export 变量或后台服务的 k。
   - 第 3、4 条每题最多 2(n−1) 次 trial，不调用模型，只耗 CPU；写入 BudgetLedger(phase="validate")。
   - 最终 `startable_k` 恒包含 0；`sliceable = (n_steps >= 3) and any(k > 0 for k in startable_k)`。

### 模块 B：agents/prefix_pi.py、agents/oracle_split.py 与 runner.py

1. **PrefixPi（继承 fork 的 `OfflinePi`；非 Apptainer 后端时继承原版 Pi agent）**
   - 构造参数：`prefix_b64`（preamble + steps[0..k−1] 的 base64，可为空）、`hint_text`（B3 用，可为空）。二者不得同时非空。
   - 在 Pi 启动前，若 `prefix_b64` 非空，执行一次：

     ```bash
     echo <prefix_b64> | base64 -d | env -u HISTFILE HISTSIZE=0 bash -s
     ```

     前缀脚本开头强制带 `set -eo pipefail`。用与 `OfflinePi.install` 相同的环境 exec 机制（`exec_as_agent` 或 `environment.exec`，以 harbor==0.23.0 的实际签名为准），返回码非 0 时让这次 trial 以“环境错误”结束（不计入奖励，与原版 `_draw_scored` 的“无奖励重试一次”逻辑一致）。
   - 前缀的 stdout/stderr 只写入宿主侧日志，不进入 Pi 的对话，也不进入训练样本。
   - 若配置开启 `strict_anti_cheat_check`，前缀执行后再跑只读探测：任务内不存在 solve.sh，`~/.bash_history` 不存在或为空。
2. **OracleSplitAgent**：只用于模块 A 的第 3、4 条校验。`mode="prefix"` 只执行前 k 步并记录返回码；`mode="suffix"` 先执行前 k 步，再用第二次独立 exec 执行剩余步骤。两种模式都不调用模型。
3. **RewindRunner（runner.py）**
   - 仿照 fork 里 `apptainer_tasks._solve` 的 `OfflineRunner` 写法：包装一个 `HarborRunner`，在 `run()` 里用 `dataclasses.replace(agent, import_path="autoenvscaling.rewind.agents.prefix_pi:PrefixPi", kwargs={...原 kwargs, "prefix_b64": ..., "hint_text": ...})` 替换 agent，其余参数原样转发。
   - 由于原版 `run_solver(task, solver, n=..., runner=...)` 已接受 `runner` 参数，REWIND 不需要修改 `run_solver`。
   - Apptainer 后端下，`HarborRunner` 的构造参数与 `apptainer_tasks._validate` 中一致（`env_type="singularity"`、`environment_import_path=...OfflineSingularity`、`singularity_no_mount`），并且必须在同样的隔离 user namespace 里调用（复用 fork 的 worker 启动方式），不要另起一套容器管理。
4. **并发与清理**：沿用 `HarborRunner(max_concurrent=...)` 的限流；每个实验结束后检查 `apptainer instance list` 为空、对应的 systemd user slice 已停止，残留实例写入 errors.jsonl 并强制停止。

### 模块 C：calibration/calibrator.py 与 full_sweep.py

1. **正式校准（calibrator.py，分层早停）**
   - 输入：任务 task、当前 Solver 推理客户端、模式 `mode in {"filter_only", "rewind", "text_hint"}`。`text_hint` 供 B3 使用：环境始终为 T_0，探测点 k 时由 prompt_builder 把 steps[0..k−1] 的完整命令写进指令（通过原版 `with_hints`），并按 B3 规则放宽 max_turns。B3 不得复用 REWIND 校准出的 k*。
   - 可用起点集合：`rewind` 模式只在 `task.startable_k` 中搜索；`text_hint` 模式在 `range(n_steps)` 中搜索。
   - **Step 1（必跑 k = 0）**：直接调用原版 `band.calibrate`（4 条，均值离区间边界 0.15 以内时扩到 8 条，判定条件为均值 ∈ [0.25, 0.75] 且 std ≥ 0.1），所有 rollout 写入 `BudgetLedger(phase="calibrate")`。`filter_only` 保留原版的 hint probe；`rewind` 与 `text_hint` 关闭 hint probe（`hint_probe_below_band=False`），由下面的搜索代替。
     - 若均值 > 0.75：直接拒绝（`reject_reason="too_easy"`）。
     - 若原版判定通过：直接接纳，`k_star = 0`，与 B1 的结果和花费完全相同。
     - 若均值在区间内但 std < 0.1：拒绝（`reject_reason="zero_variance"`）。
     - 若均值 < 0.25，且 `mode == "filter_only"`（B1）或 `rewind` 模式下 `task.sliceable == False`：拒绝（`reject_reason="unrecoverable"`）。
   - **Step 2（仅 rewind / text_hint 且 p0 < 0.25 触发粗网格搜索）**
     - 在可用起点集合 S（去掉 0）上构造去重有序网格：
       - 若 `len(S) <= 4`：grid = S
       - 否则：grid = S 中最接近 `n_steps * f`（f ∈ {0.25, 0.5, 0.75}）的点，加上 `max(S)`，去重排序
     - 对 grid 中每个 k 用轻量采样 G_cal = 4 估计 p_k（不假设单调）。p_k 指奖励均值（默认为测试通过比例）。
     - 找到满足 p_k ≥ 0.25 的最小网格点 k_hi（若全小于 0.25 则拒绝）。取 k_hi 在 {0} ∪ grid 中的前驱 k_lo。
   - **Step 3（局部细扫 + G = 8 确认）**
     - 在 S ∩ (k_lo, k_hi) 内从小到大逐一探测（G_cal = 4），寻找满足 0.25 ≤ p_k ≤ 0.75 的最小候选 k_cand；若区间内无点落入区间，回退检查 k_hi 本身（需 p_hi ≤ 0.75）。
     - 对候选 k_cand 补足采样至 8 条（复用已跑的 4 条，再补 4 条），用与原版相同的判定（均值 ∈ [0.25, 0.75] 且 std ≥ 0.1）。通过则接纳并设 `k_star = k_cand`，否则拒绝。复用会让确认略偏乐观，附录里报告“补跑 4 条单独计算”的通过率作为对照。
2. **第一周全量扫描（full_sweep.py）**
   - 给定 200 题，先对全部 200 题跑 k = 0（固定 8 条，便于画分布）；随机抽取 30–50 道 p_0 = 0 且 `sliceable == True` 的题，对所有 k ∈ startable_k 跑 G = 8，完整落盘每条轨迹与每个 p_k。
   - 任务类型分类：用低成本 API 依据 instruction + solve.sh 给出 `task_category`，再由人工抽查 20 题；报告人工与模型一致率。
   - 顺带跑两项附加测试：
     - 中性提示 A/B：在同一批 30–50 道题上分别跑“无额外提示”与“System prompt 加中性句：工作区可能已有前期进展，请先检查现状再完成剩余目标”，对比 p_k 平滑度与可救回率。结论写入 `cmd/rewind/base.toml` 的全局开关（不变量 9）。
     - 多尺寸动机扫描：支持传入 `--models`（如 Qwen3.5-4B、Qwen3.5-9B、Qwen3.5-35B-A3B，以本地实际可用的模型名为准），在同批 200 题上仅跑 k = 0 统计各尺寸被过滤掉的比例，直接产出论文动机图数据。

### 模块 D：training/staircase_pool.py

精确实现以下采样与状态更新逻辑，确保单元测试覆盖全部边界。k* 只在 `state.startable_k` 中移动：

```python
class StaircaseTaskPool:
    @staticmethod
    def prev_startable(state: StaircaseState, k: int) -> int:
        """startable_k 中小于 k 的最大值；不存在时返回 0。"""
        smaller = [s for s in state.startable_k if s < k]
        return max(smaller) if smaller else 0

    @staticmethod
    def next_startable(state: StaircaseState, k: int) -> int | None:
        """startable_k 中大于 k 的最小值；不存在时返回 None。"""
        larger = [s for s in state.startable_k if s > k]
        return min(larger) if larger else None

    def sample_rollout_k(self, state: StaircaseState, rng) -> tuple[int, bool]:
        """返回 (实际启动的 k, is_primary_k)。"""
        if self.cfg.ablation_random_k:
            return rng.choice(state.startable_k), True
        if state.k_star == 0 or self.cfg.ablation_no_local_mix:
            return state.k_star, True
        # 75% 从 k* 启动（主组），25% 从前一个可用起点启动（衔接组）
        if rng.random() < 0.75:
            return state.k_star, True
        return self.prev_startable(state, state.k_star), False

    def update_after_group(
        self, state: StaircaseState, global_step: int,
        k_used: int, is_primary_k: bool, group_rewards: list[float]
    ) -> None:
        mean_r = sum(group_rewards) / len(group_rewards)
        var_r = sum((r - mean_r) ** 2 for r in group_rewards) / len(group_rewards)
        state.history.append({
            "global_step": global_step, "k_used": k_used,
            "is_primary_k": is_primary_k, "mean": mean_r, "var": var_r
        })
        # 硬性约束：固定 k 消融、随机 k 消融、或非主组（25% 混合组）严禁修改 k*
        if self.cfg.ablation_fixed_k or self.cfg.ablation_random_k or not is_primary_k:
            return

        threshold = 1 if self.cfg.ablation_single_step_staircase else 2

        if mean_r >= 0.75:
            state.consecutive_high += 1
            state.consecutive_low = 0
            if state.consecutive_high >= threshold:
                if state.k_star > 0:
                    state.k_star = self.prev_startable(state, state.k_star)
                    state.consecutive_high = 0
                else:
                    # k* 已为 0 且连续达标：标记从头掌握，降权为防遗忘锚点
                    state.mastered_zero = True
                    state.sampling_weight = self.cfg.mastered_anchor_weight  # 默认 0.15
        elif mean_r <= 0.25:
            state.consecutive_low += 1
            state.consecutive_high = 0
            if state.consecutive_low >= threshold:
                nxt = self.next_startable(state, state.k_star)
                if nxt is not None:
                    state.k_star = nxt
                    state.consecutive_low = 0
                    state.mastered_zero = False
                    state.sampling_weight = 1.0
        else:
            state.consecutive_high = 0
            state.consecutive_low = 0
```

### 模块 E：对比基线与消融矩阵（cmd/rewind/ + prompt_builder.py + b2_sft_collector.py）

通过 TOML 配置统一切换，严禁复制粘贴多套训练代码：

| 配置名 | 核心实现差异 | 特殊护栏 |
| --- | --- | --- |
| exp_b1_filter.toml | `calibrator.mode = "filter_only"`，k 锁定为 0 | 与 REWIND 共享 Proposer 提示词与 3x Validation |
| exp_b2_sft_rl.toml | 先运行 b2_sft_collector.py，用强模型在同批题上做多轮拒绝采样（保留 Thought + ToolCall + EnvObs 完整格式），对 Qwen3.5-9B 做 SFT，再切入 exp_b1_filter 配置跑 RL；SFT 走原版 `trajectories/export.py` 与 Miles 的 SFT 路径 | 预算表透明单列 SFT 采样 API 花费，计入 `budget.gpu_hours_total` 对应的总口径；不削减 B2 的候选出题量 |
| exp_b3_text_hint.toml | `calibrator.mode = "text_hint"`；复用 StaircaseTaskPool 和 k* 调度（`startable_k = list(range(n_steps))`），环境始终为 T_0，由 prompt_builder.py 通过原版 `with_hints` 把 steps[0..k_used−1] 的完整命令写进指令 | 单局最大交互轮数 `max_turns = base_max_turns + k_used`，对齐剩余步数预算 |
| exp_rewind.toml | 完整 REWIND（分层校准 + 无痕注入 + 后缀可解起点 + 连续 2 次 Staircase + 75/25 局部混合；奖励与原版相同） | 主方法 |
| ablations/*.toml | 6 个开关：`ablation_fixed_k`、`ablation_single_step_staircase`、`ablation_no_local_mix`、`ablation_random_k`、`reward_mode = "binary"`、`use_neutral_prompt`（与全局设定相反） | 每次只改 1 个字段 |

B4（选做）的静态题池必须带可执行的 oracle 解。原版 `baselines/tmax.py` 说明 Tmax 不带参考解（转换后的 solve.sh 是空操作），且转换出的 Dockerfile 含 ENV 行，fork 的离线构建器不支持，所以不能直接用 Tmax；需换带解的题池，或先用强模型补解并通过模块 A 的全部校验。

### 模块 F：接入原版 self-play / Miles 训练循环（training/rollout_fn.py）

不修改 Miles 补丁，也不改 `selfplay/loop.py` 的主流程。原版 `SelfPlayLoop` 构造时接受 `rollout_fn` 和 `review_fn`（签名均为 `(entry, task, n, endpoint)` 形式，默认实现调用 `run_solver`），REWIND 只提供这两个替代函数：

- `rollout_fn(entry, task, n, endpoint)`：
  1. 按 sampling_weight 从 StaircaseTaskPool 取该题状态，调用 `sample_rollout_k()` 得到 (k_used, is_primary_k)；同一组 n 条尝试使用同一个 k。
  2. REWIND：用 `RewindRunner(prefix=steps[0..k_used−1])` 调用原版 `run_solver(task, endpoint, n=n, runner=...)`。B3：`prefix` 为空，`hints` 为 steps[0..k_used−1] 的完整命令，并把 agent 超时或轮数上限按 k_used 放宽。B1：直接调用原版 `_run_solver`。
  3. 拿到轨迹后调用 `pool.update_after_group(...)`，奖励就是轨迹里的 `reward`（原版 r_S）；binary 消融时在这里改写为 `1.0 if tests_passed == tests_total else 0.0`。
  4. 记录该组是否有效（组内奖励有差异），按 n_steps 分桶写入指标日志（支撑论文图 2）。
- `review_fn(entry, task, endpoint)`：原版每隔 `pool_review_interval` 步用当前 solver 复查训练池，把不在区间内的题退役（`pool.review`）。REWIND 的复查必须在该题当前的 k* 上进行（主组口径），并按以下规则处理，不能直接用原版的退役逻辑：k* > 0 时“太简单”只触发 staircase 回退，不退役；“太难”只触发 staircase 前进，只有没有下一个可用起点时才退役；只有 k* = 0 且太简单时才按原版退役为 too_easy。B1 沿用原版 review。
- 轨迹送进 Miles 的方式、优势计算、DPPO 更新全部沿用原版（`training/miles/`），不得改动。
- `should_stop()`：每轮结束后查询 BudgetLedger，本实验累计 GPU 小时（含 calibrate、validate、sft_collect、train）达到 `budget.gpu_hours_total` 即写原版的 stop 文件并保存最终 checkpoint。
- 写代码前先读 `selfplay/loop.py` 确认 `rollout_fn` 的确切签名与调用时机；若与上面描述不一致，以实际代码为准，并在汇报里说明。

### 模块 G：自动化报表与论文出图（reporting/stopgo_report.py & plot_paper_figs.py）

1. **stopgo_report.py**（第一周止损核心产出）：读取 full_sweep.py 输出，自动打印并保存 `week1_stopgo_summary.md`：
   - 硬门槛 1：p_0 == 0 占比（标准：≥ 30%）→ PASS / FAIL
   - 硬门槛 2：全量扫 k 样本中，存在合法 k 使 p_k ∈ [0.25, 0.75] 且有方差的比例（标准：≥ 50%）→ PASS / FAIL
   - 软检查 3：按 task_category 分组报告单调性（Spearman 相关系数与倒挂率）与不可切题占比
   - 软检查 4：n_steps ≥ 3 且至少一个 k > 0 通过前缀 + 后缀校验的比例（标准：≥ 70%）；另报每题可用起点占全部 k 的比例
   - 软检查 5：随机导出 20 条 T_k 完整轨迹到 `audit_20_traces.md` 供人工 15 分钟核查是否作弊或重写前序成果
   - 软检查 6：中性提示 A/B 对比表
2. **plot_paper_figs.py**：直接从训练与评测 JSONL 自动生成 4 张主图（PDF/PNG）+ 附录图：
   - Figure 1：双子图——左：过滤式范式在不同尺寸（4B/9B/35B-A3B）上丢弃的 p_0=0 难题比例；右：REWIND 训练过程中中位数 k*/n 下降曲线与 k*=0 占比上升曲线（禁止画原版管线改框图）。
   - Figure 2：按 n_steps 分桶的有效训练组比例（组内奖励有差异，即原版不丢弃的组），对比 B1 vs. REWIND（验证命题 1）。
   - Figure 3：数据产出效率（每美元 API、每 GPU 小时产出的可训练任务数）+ 两个训练池的 n_steps 分布对比。
   - Figure 4：TB 2.1 从头成功率随总预算（ledger 累计 GPU 小时）变化曲线（B0/B1/B2/B3/REWIND 同图，最终检查点附 5 遍均值与 95% Bootstrap 置信区间）。
   - Appendix Figure：第一周 30–50 题的完整 p_k 曲线，按多阶段构建类 vs. 排障/原子类分栏展示。

## 5. 分阶段开发任务单与验收标准（Agent 逐步交付）

要求 Agent 严格按 Phase 顺序推进，每个 Phase 必须跑通对应的自动化测试后，才能进入下一个 Phase。

### Phase 0：骨架、Schema 与 Mock 单元测试（预计半天）

- 交付物：cmd/rewind/*.toml、schemas.py、ledger.py、step_parser.py、staircase_pool.py、全部 tests/test_rewind_*.py；原版测试 `pytest -q` 仍全部通过。
- 验收命令：`pytest tests/ -v` 100% 通过，且测试必须显式覆盖：
  1. 合并 cd/export 假步骤及 n < 3 自动降级 `sliceable=False`；
  2. `is_primary_k=False`（25% 混合组）连续出现 0.0 或 1.0 时，k_star 绝对不变；
  3. `k_star=0` 时 100% 返回 (0, True)，且连续 2 次 ≥ 0.75 后 `mastered_zero=True`；
  4. `startable_k=[0, 2, 5, 6]` 时，k* 只在这些值之间移动，混合组从 prev_startable 启动；
  5. n_steps=4 与 n_steps=9 的粗网格去重与早停逻辑（p_0 ∈ [0.25, 0.75] 时总校准 rollout 严格等于 8）；
  6. BudgetLedger 达到 `gpu_hours_total` 时 `should_stop()` 返回 True。

### Phase 1：无痕物化 + 第一周 200 题止损流水线（12 月 8 日–12 月 10 日完成代码，12 月 11–13 日跑数据）

- 交付物：agents/prefix_pi.py、agents/oracle_split.py、runner.py、validator.py、step_refactor.py、calibrator.py、full_sweep.py、stopgo_report.py、`cmd/rewind/run.sh week1`。
- 验收标准：
  1. 在 3 道真实 Harbor 样例题上跑通 dry-run：`bash cmd/rewind/run.sh week1 --max-tasks 3`（Apptainer 后端）；
  2. 后缀可解校验在这 3 道题上跑通，并输出每题的 `startable_k`；
  3. 验证 T_k 中无 solve.sh、无 .bash_history 残留；前缀输出不出现在 Pi 对话里；退出后 `apptainer instance list` 为空、对应 systemd user slice 已停止（零泄漏）；
  4. 自动产出 `week1_stopgo_summary.md` 与 `audit_20_traces.md`。

### Phase 2：RL 训练桥接与 B1 / B2 / B3 / REWIND 主线（止损通过后启动，12 月 14 日–12 月 18 日完成代码）

- 交付物：prompt_builder.py、rollout_fn.py、b2_sft_collector.py、`cmd/rewind/run.sh train`。
- 验收标准：
  1. 分别以 `--dry-run-steps 2` 跑通 exp_b1_filter、exp_b3_text_hint、exp_rewind；B1 的 dry-run 与直接运行原版 `cmd/exp2_solver_rl` 的行为一致（同样的校准结果与样本格式）；
  2. 检查 budget_ledger.jsonl 同时包含 calibrate 与 train 两类事件；
  3. 检查 B3 的单局 max_turns 日志确实等于 base_max_turns + k_used，且 B3 的校准记录 `mode == "text_hint"`；
  4. 检查 B1 与 REWIND 的 Proposer prompt SHA-256 哈希值完全一致；所有条件的 solver system prompt 哈希也一致（B3 的指令注入除外）。

### Phase 3：评测流水线、消融与论文出图（12 月 19 日–12 月 22 日完成代码，配合主实验并行运行）

- 交付物：tb21_runner.py、heldout_runner.py、plot_paper_figs.py、scripts/run_eval.py。
- 验收标准：
  1. 中间 checkpoint 默认 `--repeats 1`，最终 checkpoint 支持 `--repeats 5` 并自动计算均值与 95% 置信区间；
  2. 用合成 mock 日志跑通 `python src/rewind/reporting/plot_paper_figs.py --mock`，成功生成全部 4 张主图与附录图且无坐标截断。

## 6. 给 Coding Agent 的执行纪律

请把以下 5 条直接附在给 Agent 的启动指令里：

1. **先探测本地环境再写 Adapter**：在写 prefix_pi.py、runner.py 和 rollout_fn.py 前，先读 fork 里的 `sandbox/apptainer_tasks.py`、`offline_pi.py`、`calibration/`、`selfplay/loop.py`，并检查本地 harbor==0.23.0 中 Pi agent 与环境 exec 的确切签名，不要凭空臆造第三方包名或函数签名；找不到接口时先定义清晰的抽象基类与 Mock 实现，并在终端汇报缺失的本地路径。
2. **所有长任务必须支持断点续跑（Resume）**：第一周 200 题扫描、3 次稳定性校验、后缀可解校验、B2 轨迹收集、TB 2.1 的 5 遍评测都按 task_id 粒度逐条追加写入 JSONL；进程重启后自动跳过已完成条目，绝不重跑已烧过钱和卡时的任务。
3. **防御性容器超时**：所有容器命令（构建、注入、单步测试、Agent 推理）必须带硬超时，超时后停止对应 Apptainer 实例与 systemd slice，任何单题异常只能记录到 errors.jsonl 并跳过，绝不允许单题挂死拖垮整批实验。
4. **可复现性**：每次运行自动把完整生效的 TOML 配置、git commit hash、Proposer prompt hash、solver system prompt hash 冻结存入 `runs/<exp_name>/run_meta.json`。
5. **汇报方式**：每完成一个 Phase，输出：① 修改/新增文件清单；② pytest 和 dry-run 的真实终端输出摘要；③ 需要人工确认的配置项（如本地模型路径、API Key 环境变量名、GPU 数量）。

## 附：相对原稿的修订

| 位置 | 修订 | 原因 |
| --- | --- | --- |
| 不变量 4、模块 A 3.4、Schema | 新增后缀可解校验与 `startable_k` | 前缀 exit 0 不代表 T_k 可解：cwd、export 变量、后台进程不会带给 solver |
| 模块 C、模块 E（B3） | 新增 `text_hint` 校准模式，B3 自己校准 k* | B3 若沿用 REWIND 在状态上校准出的 k*，难度区间不对，对比不公平 |
| 不变量 7、模块 F | 以 `gpu_hours_total`（含校准与 SFT 采样）为统一停止条件 | 原稿只记账、没规定怎么对齐预算 |
| 不变量 9 | 统一 harness 与全局中性提示开关 | 防止各条件 system prompt 不一致 |
| 模块 D | k* 只在 `startable_k` 中移动；随机 k 消融判断提前 | 避免 k* 落到不可解的起点；原稿 k*=0 时随机 k 消融会失效 |
| 模块 C | 复用 4 条探测结果的偏差在附录报告 | 口径说明 |
| 模块 C | 任务类型由低成本 API 分类 + 人工抽查 | 原稿没写分类方法 |
| 模块 C | 多尺寸模型名以本地实际可用为准 | Qwen3.5 的 35B 是 35B-A3B |
| 第 0 节、不变量 3/5、模块 B/F | 去掉 Docker：前缀由包装 agent 在 Harbor trial 内执行；不做快照；接入原版 `rollout_fn` 与 `RewindRunner` | fork 已改用 Apptainer/Singularity，没有 docker exec / commit |
| 不变量 11、模块 C/E | 校准规则、奖励、DPPO 全部沿用原版；二值奖励改为消融 | 原版奖励是测试通过比例、校准要求 std ≥ 0.1；B1 与 REWIND 必须同口径，否则奖励差异会混进结论 |
| 模块 C | B1 保留原版 hint probe；REWIND 用起点搜索代替它 | 与原版行为一致 |
