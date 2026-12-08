# REWIND Deviations from Upstream AutoEnvScaling

This document records intentional configuration and behavioral deviations from upstream
`autoenvscaling` that are applied **identically** to both B1 (filter-only) and REWIND
arms for controlled experimental comparability.

## 1. Disabled Cross-Round Proposer State Persistence (`proposer.persist_state = false`)

- **Upstream behavior**: `GenerationPipeline` restores `memory/` and `tools/` from
  `<out_dir>/proposer_state` via `ProposerWorkspace.restore_persistent(...)` at the start
  of each round and writes them back via `save_persistent(...)` after every episode.
- **REWIND deviation**: `proposer.persist_state` defaults to `false` in
  `cmd/rewind/base.toml` (and `ProposerStreamlineConfig`). When `persist_state = false`:
  - Every proposer episode starts with fresh empty `memory/` and `tools/` templates.
  - Neither `restore_persistent` nor `save_persistent` is called.
- **Rationale**: Prevents cross-round hidden state drift in proposer memory/custom tools
  from confounding controlled A/B comparisons between B1 and REWIND, and ensures
  individual episodes are reproducible and independent. Both B1 and REWIND share the exact
  same setting.
