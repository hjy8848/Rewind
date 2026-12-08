# Cross-Agent Handoff (`docs/handoff/`)

This folder is the shared memory between all agents working on this repository (Gemini / Antigravity, Codex, etc.).

## Files
- [`ENVIRONMENT.md`](ENVIRONMENT.md): Living reference of server quirks, build workarounds, container networking gotchas, and tool paths that are not obvious from code alone.
- [`LOG.md`](LOG.md): Append-only handoff log updated before every `git push` with what changed, verification results, gotchas, and next steps.

## Rules (enforced via `AGENTS.md`)
1. **Before starting work** on a server, experiment, or follow-up task, read `ENVIRONMENT.md` and the latest entries in `LOG.md`.
2. **Before every `git push`**, append a concise entry to `LOG.md` (and update `ENVIRONMENT.md` if you discovered or fixed any machine/environment quirk).
3. **Never write secrets**: Do not commit API keys, passwords, private tokens, or raw `.env` values. Reference file paths and variable names only.
