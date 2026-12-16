# REWIND × tool calling

Initial pool: EnvFactory (`LARK-Lab/EnvFactory-RL`). Evaluation target: BFCL multi-turn.
The curriculum, staircase, pool reviews, bottleneck state machine and veRL bridge are the ones in
`rewind_pddl` / `rewind` / `training/verl`; `autoenvscaling/rewind_toolcall/` only adds the domain.

## Status

CPU only. Tested with a synthetic tool module, a scripted Solver/Proposer and a training stub that
builds the veRL tensors but updates nothing. **None of this shows that RL improves a model.**

## Data

The tool modules are third-party code and are not vendored:

```bash
git clone https://github.com/RolandXMR/verl.git /path/to/envfactory-verl     # Apache-2.0
git -C /path/to/envfactory-verl checkout 99f4e3780d10b3ae104c62b2fdce5d44eeb0114d
python -m autoenvscaling.rewind_toolcall.data fetch --out data/toolcall/envfactory_rows.jsonl.gz
python -m autoenvscaling.rewind_toolcall.data build \
  --rows data/toolcall/envfactory_rows.jsonl.gz \
  --tools /path/to/envfactory-verl/EnvFactory/tools \
  --out data/toolcall/pool.jsonl --expect cmd/rewind_toolcall/pool_v1.jsonl
```

`pool_v1.jsonl` lists the 232 tasks (row digests only). Importing a tool module runs its Python.

**Build and train on Linux.** Some tools compute with local time and the rows were produced in
UTC+8, so `ToolLibrary` fixes the process to that zone. Windows cannot, and drops two of the rows.

A row is kept if it has at least 4 reference calls; replays without errors, identically twice, to
the stored final state; has at least one call using an earlier result (string heuristic); needs no
network; every observation is short enough to be shown in full; and it can be graded objectively,
i.e. no note, title, message or search phrase has to be composed by the model (55 rows that pass
everything else are left out for this; generated tasks are held to the same rule). Many rows are multi-turn: the
earlier turns are part of the request (context, never trained) and the reference covers the last one.

## One task

- Start `k`: reference calls `0..k-1` are executed and shown with their results; the model does the
  rest. A `k` is not offered if a remaining call is identical to an already shown one.
- Reward 1 needs both: every remaining reference call made successfully (any order, extra calls
  allowed, `masked_arguments` free) **and** final state equal to the reference's. Swap
  `verifier.py` to change it.
- Extra read-only look-ups are replayed along with the reference, so tools that record searches do
  not turn them into failures.
- Composed text is excluded from the pool for now. `build_task(..., free_wording=True)` would admit
  it under a lexical check in `verifier.py` (keeps the task's numbers, emails and links, shares a
  fifth of the reference's words); that is not a judgement of meaning and no run uses it.

## Arms

| `--arm` | start states | ordinary synthesis | bottleneck synthesis |
|---|---|---|---|
| `static` | k = 0, B1 filter | no | no |
| `b1` | k = 0, B1 filter | yes | no |
| `b2` | REWIND | yes | no |
| `ours` | REWIND | yes | yes |

```bash
# the veRL worker is started as for PDDL (same bridge directory protocol)
python -m autoenvscaling.rewind_toolcall.train --arm ours \
  --tools /path/to/tools --pool data/toolcall/pool.jsonl --holdout /path/to/bfcl/data \
  --out runs/toolcall/ours --bridge-dir <dir> --gpus 8 --proposer-endpoint <url>
```

Set `proposer.model` and `budget.gpu_hours_total` in `base.toml` first; the key is read from
`AES_PROPOSER_API_KEY`.

## Evaluation and isolation

`--holdout` takes BFCL's data directory. Training refuses to start if a pool request repeats or
largely shares wording with a BFCL multi-turn request, generated requests are checked the same way,
and BFCL text never enters a prompt. `--no-holdout-check` is for smoke runs only.

This does not remove **tool** overlap: several EnvFactory servers (VehicleControl, TradingBot,
GorillaFileSystem, Message, Posting, TravelBooking, ...) imitate BFCL's API suites. All arms share
them, so arm comparisons stay fair, but absolute BFCL gains must be reported with this caveat.

```bash
python -m autoenvscaling.rewind_toolcall.evaluate run --model Qwen/Qwen3-8B-FC \
  --checkpoint step200 --host 127.0.0.1 --port 8000 --out runs/toolcall/eval/step200
python -m autoenvscaling.rewind_toolcall.evaluate summary --out runs/toolcall/eval/step200
```

The wrapper calls the official `bfcl generate` / `bfcl evaluate`. It has **not** been run against a
real BFCL install.

## Needs a real run before trusting

1. Qwen3-8B pass rate on this pool (whether tasks fall in the trainable band).
2. Prompt token IDs from the veRL endpoint equal the worker's rendering for tool conversations
   (the worker raises if not), and conversations fit `max_tokens`.
3. `bfcl` commands, model name and score file names against our served checkpoint.
4. The Proposer's acceptance rate under these checks.
