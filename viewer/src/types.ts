export type TabId = 'overview' | 'calibration' | 'files' | 'trace' | 'evolution' | 'compare';

export interface RunSummary {
  run_id: string;
  condition: string;
  backend: string;
  git_commit: string;
  task_count: number;
  trace_count: number;
  gpu_hours: number;
  total_rollouts: number;
  api_cost_usd: number;
}

export interface BudgetPhaseRow {
  phase: string;
  gpu_hours: number;
  rollouts: number;
  api_cost_usd: number;
  tokens: number;
}

export interface BudgetSummary {
  total_gpu_hours: number;
  total_rollouts: number;
  total_api_cost_usd: number;
  by_phase: BudgetPhaseRow[];
}

export interface TaskSummary {
  task_id: string;
  title: string;
  status: string;
  task_category: string;
  parent_task_id: string | null;
  n_steps: number;
  startable_k: number[];
  k_star: number;
  initial_k_star: number;
  p0_mean: number | null;
  latest_mean: number | null;
  solver_trace_count: number;
  proposer_trace_count: number;
  error_count: number;
}

export interface RunOverview {
  run_id: string;
  meta: Record<string, unknown>;
  budget: BudgetSummary;
  tasks: TaskSummary[];
}

export interface CurvePoint {
  step: number;
  groups: number;
  valid_groups: number;
  valid_fraction: number;
  mean_reward: number | null;
  mean_k_star: number;
}

export interface RunMetrics {
  run_id: string;
  condition: string;
  curve: CurvePoint[];
  cumulative: { phase: string; gpu_hours: number; rollouts: number; api_cost_usd: number }[];
  k_star_counts: { k: number; initial: number; current: number }[];
  admitted: number;
  rejected: number;
  reject_reasons: { reason: string; count: number }[];
  evolved: {
    task_id: string;
    parent_task_id: string;
    parent_mean: number | null;
    mean: number | null;
    parent_k_star: number;
    k_star: number;
  }[];
}

export interface TaskFileEntry {
  path: string;
  name: string;
  category: 'instruction' | 'data' | 'oracle' | 'tests' | 'environment' | 'other';
  language: string;
  size_bytes: number;
}

export interface OracleStepInfo {
  index: number;
  title: string;
  starts_daemon: boolean;
  startable: boolean;
  line: number;
}

export interface ProbeRolloutLink {
  run_index: number;
  reward: number;
  trace_id: string | null;
  label: string;
}

export interface CalibrationProbeView {
  k: number;
  n_rollouts: number;
  rewards: number[];
  mean_reward: number;
  variance: number;
  rollouts: ProbeRolloutLink[];
}

export interface CalibrationView {
  task_id: string;
  mode: string;
  admitted: boolean;
  k_star: number | null;
  p0_mean: number;
  probes: CalibrationProbeView[];
  total_cal_rollouts: number;
  reject_reason: string | null;
}

export interface StaircasePoint {
  step: number;
  phase: string;
  k: number;
  k_star: number;
  is_primary_k: boolean;
  valid_group: boolean;
  mean: number | null;
  rewards: number[];
}

export interface TraceSummary {
  trace_id: string;
  role: 'solver' | 'proposer';
  label: string;
  k_used: number | null;
  model: string;
  reward: number | null;
  tests_passed: number;
  tests_total: number;
  duration_s: number | null;
  event_count: number;
  error_count: number;
}

export interface TaskDetail {
  task_id: string;
  title: string;
  task_dir: string | null;
  status: string;
  source: string;
  parent_task_id: string | null;
  task_category: string;
  n_steps: number;
  startable_k: number[];
  sliceable: boolean;
  k_star: number;
  initial_k_star: number;
  p0_mean: number | null;
  latest_mean: number | null;
  files: TaskFileEntry[];
  oracle_steps: OracleStepInfo[];
  calibration: CalibrationView | null;
  staircase_history: StaircasePoint[];
  traces: TraceSummary[];
}

export interface TaskFilePayload {
  path: string;
  name: string;
  language: string;
  viewer_kind: 'markdown' | 'csv' | 'json' | 'code';
  content: string;
  truncated: boolean;
  size_bytes: number;
  csv_preview: {
    headers: string[];
    rows: string[][];
    total_rows: number;
  } | null;
}

export interface TraceEvent {
  index: number;
  kind: 'user' | 'thinking' | 'assistant' | 'tool_call' | 'tool_result' | 'verifier';
  title: string;
  content: string;
  tool_name?: string;
  tool_call_id?: string;
  command?: string | null;
  arguments?: unknown;
  tests_passed?: number;
  tests_total?: number;
  reward?: number | null;
  is_error: boolean;
}

export interface TraceDetail {
  trace_id: string;
  role: 'solver' | 'proposer';
  task_id: string;
  label: string;
  k_used: number | null;
  model: string;
  harness?: string;
  reward: number | null;
  tests_passed: number;
  tests_total: number;
  duration_s: number | null;
  error_count: number;
  event_count: number;
  events: TraceEvent[];
}

export interface EvolutionNode {
  task_id: string;
  title: string;
  parent_task_id: string | null;
  k_star: number;
  p0_mean: number | null;
  latest_mean: number | null;
  n_steps: number;
  status: string;
}

export interface EvolutionFileDiff {
  path: string;
  language: string;
  changed: boolean;
  original: string;
  modified: string;
  added_lines: number;
  removed_lines: number;
}

export interface EvolutionDetail {
  task_id: string;
  parent_task_id: string | null;
  lineage: EvolutionNode[];
  rationale: {
    assignment_id?: string;
    parent_task_id?: string;
    parent_pass_rate?: number;
    common_failure?: string;
    direction?: string;
    proposer_model?: string;
    proposer_reward?: number;
    revision?: number;
  } | null;
  parent_metrics: {
    task_id: string;
    p0_mean: number | null;
    latest_mean: number | null;
    k_star: number;
  } | null;
  current_metrics: {
    task_id: string;
    p0_mean: number | null;
    latest_mean: number | null;
    k_star: number;
  };
  diffs: EvolutionFileDiff[];
}
