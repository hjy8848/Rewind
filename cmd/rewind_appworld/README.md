# REWIND AppWorld data validation

Run in a dedicated Python 3.12 environment. The validated SDK revision is AppWorld
`42b5bcf3cd334fee33f0c37c02070a9f5807add5`. It uses official dataset version `0.2.0`.
The dependency pins in this directory match the CPU pilot. In particular, the
SDK overrides Pydantic schema handling and uses FastAPI's path parameter API.

From the Rewind checkout, with an isolated data directory and Git LFS available:

```bash
appworld_home="$HOME/.cache/rewind/appworld"
mkdir -p "$appworld_home"
git clone https://github.com/StonyBrookNLP/appworld.git "$appworld_home/upstream"
git -C "$appworld_home/upstream" checkout 42b5bcf3cd334fee33f0c37c02070a9f5807add5
git -C "$appworld_home/upstream" lfs pull --include="src/appworld/.source/apps.bundle,src/appworld/.source/tests.bundle"
uv venv --python 3.12 "$appworld_home/sdk"
uv pip install --python "$appworld_home/sdk/bin/python" \
    -r cmd/rewind_appworld/requirements.txt "$appworld_home/upstream"
"$appworld_home/sdk/bin/appworld" install
curl -fsSL https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.2.0.bundle \
    -o "$appworld_home/data-0.2.0.bundle"
"$appworld_home/sdk/bin/python" -m autoenvscaling.rewind_appworld.prepare_data \
    --bundle "$appworld_home/data-0.2.0.bundle" --root "$appworld_home/official-train"
"$appworld_home/sdk/bin/python" -m autoenvscaling.rewind_appworld.scan \
    --root "$appworld_home/official-train" --out "$appworld_home/train-d1" \
    --difficulty 1 --workers 4
```

The data command extracts the official train split and shared databases and API docs
from the public minimal bundle. The scan records the input bundle and train split
digests. Reuse the same output directory and arguments to resume completed rows.
The scan only accepts official training IDs at the selected difficulty.

## How a start is validated

The official compiled solution runs in a private AppWorld Python session. The
instrumentation inserts checkpoints between complete top-level statements in the
solution function. Loops, branches, local variables and early returns retain
their original Python behavior. The scan considers a checkpoint when AppWorld's
persisted application state changes. It excludes supervisor completion and
session bookkeeping from the state fingerprint. Read-only tasks can still be
used at `k=0`.

For each candidate, a fresh World replays the prefix and runs the official
verifier. A second fresh World checks the same prefix state and executes the
suffix. The candidate survives when the prefix state is reproducible, the task
still needs work, and the suffix earns full credit. Each task's full reference
also has to pass the verifier.

`oracle.jsonl` records the official and observed API call counts, source length,
replayed statement count, expert step count, and the validated starts. The
expert step count groups actions around state-changing checkpoints. It is a
property of the reference, separate from the number of Solver turns.

For a Solver handoff, `replay_for_solver` takes the statement offset and hashes
from a validated row. It replays in an isolated Python namespace. The public
REPL, interaction count and logs are restored before the Solver runs. The changed
application state stays in the live World and can be queried through the public
AppWorld APIs. No database snapshot restore is required.

## Codex handoff for Claude

Phase 1 ran on macOS with four CPU workers. All 90 official train references
passed the official verifier.

| Official difficulty | Replay passed | Tasks with a nonzero start | Validated nonzero starts | Median reference API calls | Median expert steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Easy | 36/36 | 21 | 30 | 36 | 2 |
| Medium | 36/36 | 30 | 36 | 35 | 2 |
| Hard | 18/18 | 18 | 21 | 65 | 2 |

The scan produced `~/.cache/rewind/appworld/train-d{1,2,3}/oracle.jsonl` on the
Codex machine. Recreate these manifests on another host using the commands above
and matching each output directory with its difficulty. The SDK and data stay
outside Git. In each manifest, `k` indexes the validated starts and `statement`
is the offset to pass to `replay_for_solver` along with the source and state
hashes. Only public AppWorld API docs, task instructions and Solver-generated
observations belong in the model prompt.

1. Build the Solver protocol and isolated CPU rollout workers. Give each worker
   one World at a time, a fresh run directory per rollout, and bounded cleanup
   with worker replacement after a timeout or crash. Use the official executor
   and verifier. Track invalid code and execution errors separately from
   infrastructure failures.
2. Pilot a small set of Easy examples with Qwen3-8B and thinking on, comparing
   `k=0` with validated later starts. Use a separate available inference
   endpoint and keep AppWorld CPU dependencies in their own environment. Record
   binary success, turns, input/output tokens and elapsed time. Use those
   measurements to choose budgets.
3. Port the PDDL online `collect()` flow and reuse the veRL bridge. Keep Oracle
   replay and tool observations out of the loss. Verify that reasoning and
   Python tokens align with training tokenization, Remove Padding and Dynamic
   Batch Size are active, each group has one policy version, and an optimizer
   update can be confirmed. Use seed tasks for the smoke test.

The Solver, rollout workers, online sampler, veRL integration and dynamic task
generation are pending. No model rollouts or RL updates were run. Base-model
success, token lengths and throughput are still unknown.
