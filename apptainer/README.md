# Apptainer proposer

The Pi proposer uses a local SIF, a systemd user slice, and a loopback-only
network namespace. Model calls use an episode-local Unix socket and a fixed
upstream. API keys stay in the launcher process.

With Apptainer on the server, build the image from the repository root. Use a
Python 3.12 SIF that already has Harbor's execution service dependencies
installed under `/opt/harbor-server`, and the official Node 22.19.0 Linux x64
archive. The recipe checks the Node archive's SHA-256.

```bash
apptainer build --fakeroot \
  --build-arg PYTHON_SIF=/absolute/path/to/harbor-runtime.sif \
  --build-arg NODE_ARCHIVE=/absolute/path/to/node-v22.19.0-linux-x64.tar.gz \
  proposer-pi.sif apptainer/proposer.def

export AES_SANDBOX_BACKEND=apptainer
export AES_SANDBOX_HARBOR_ENV=singularity
export AES_SANDBOX_PROPOSER_IMAGE="$PWD/proposer-pi.sif"
export AES_APPTAINER_TASK_BASES="{\"python:3.12-slim\":\"$PWD/proposer-pi.sif\"}"
```

Set the Pi endpoint and credentials on the launcher as usual. To enable
`solver_model`, also configure `AES_SOLVER_BASE_URL` and `AES_SOLVER_MODEL` with
the solver endpoint and supply its key at runtime. The task base used by the
solver must have Pi preinstalled. Set `AES_APPTAINER_BIN` if the server uses an
Apptainer wrapper; Harbor still uses its native Singularity environment.

The offline builder supports a configured local base, absolute `WORKDIR`,
single-source `COPY` and shell `RUN`. Package installation that requires public
network access belongs in a trusted base SIF. External service configurations
and multi-stage builds fail with an explicit error. Child trials and build
reports are preserved below the episode's `child_trials` directory.
