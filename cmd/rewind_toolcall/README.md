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
| `targeted` | REWIND | yes | replaced by targeted practice, below |

```bash
# the veRL worker is started as for PDDL (same bridge directory protocol)
python -m autoenvscaling.rewind_toolcall.train --arm ours \
  --tools /path/to/tools --pool data/toolcall/pool.jsonl --holdout /path/to/bfcl/data \
  --out runs/toolcall/ours --bridge-dir <dir> --gpus 8 --proposer-endpoint <url>
```

Set `proposer.model` and `budget.gpu_hours_total` in `base.toml` first; the key is read from
`AES_PROPOSER_API_KEY`.

## Targeted practice (`--arm targeted`)

Replaces the bottleneck state machine of `ours`; the code is `targeted.py`, the settings are `[targeted]`.

REWIND needs a start from which the Solver sometimes succeeds. On a cliff there is none: it almost always
fails from one start and almost always succeeds from the next. Targeted practice builds the missing step.

1. From step 20, every 10 steps, 8 hard tasks are tried 8 times from every legal start. A task is stuck
   when it fails (<= 25%) from one start and succeeds (>= 75%) from the next; both are tried 8 more times.
   Every other scanned task goes on from its earliest start with at least 25% success.
2. A Proposer call names one cause and a one-sentence reminder that does not give the step away. The Solver
   tries the stuck step 8 times with the reminder. The cause is accepted if it then solves at least 4, and at
   least 37.5 points more than before. Otherwise the Proposer guesses once more. Reminders are never used in
   training or retests. The call can also report that the task itself is at fault.
3. A second call writes three exercises: the missing step between "almost always fails" and "almost always
   succeeds". Each is kept only if the Solver alone solves 1 to 4 of 8 attempts and, with the stuck step done,
   at least 6, and at least 3 more than alone. Rejected ones are rewritten twice at most.
4. Two of the eight groups per batch are exercises. They always start from step 0.
5. After 16 trained groups (48 steps at most) the parent is retested; >= 50% passes, and a failure gets a
   second round. The parent is not trained on from discovery to its last retest, nor are retest attempts.
6. A task leaves the pool if it stays stuck, if no cause is confirmed, or if the task itself is at fault:
   on a cliff neither start has anything left to teach. The records keep it.
7. A random quarter of the stuck tasks with a confirmed cause gets no exercises. Each is retested once, when half of the practised
   tasks found by the same scan have been, so both groups had the same time to improve.

`targeted_summary.json` compares the treated and control groups, `targeted_events.jsonl` has every
decision and `targeted_calls.jsonl` every Proposer reply. The worker stops serving after the last update,
so the last retests run one step before the end.

## Ordinary synthesis that tries first (`[synthesis] try_first = true`)

For `b1`, `b2` and `targeted`; the code is `ordinary.py`. `ours` needs the old background Generator.

- Parents are tasks the Solver has already tried. The Proposer sees the success rate and failed attempts.
- With `[proposer] audit = true`, a new task first passes the pool audit (`audit.py`: the prompt of
  `analysis/run4_targeted_1.7b/audit_pool.py`, plus what each reference call returns). A dropped task goes
  back to the Proposer with the defect, before anyone tries it. Exercises of `targeted` pass the same audit.
- A new task is tried 8 times from step 0. Above 75% it goes back as too easy, at most twice. Below 25% it
  is kept and starts in the middle (`b1` has no later starts and sends it back).
- New tasks get half of the seats that retired tasks leave, and waiting initial tasks the rest.
  `generated_task_audit.jsonl` has every decision and `ordinary_calls.jsonl` every Proposer reply.

```bash
python -m autoenvscaling.rewind_toolcall.train --arm targeted --config cmd/rewind_toolcall/run4_targeted.toml ...
```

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
