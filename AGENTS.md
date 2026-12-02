# Agent Rules

## Commit signing is mandatory

- NEVER bypass GPG signing. Do not use `commit.gpgsign=false`, `--no-gpg-sign`, `-c commit.gpgsign=false`, or any equivalent.
- If the signing key is locked, STOP and wait for the user to unlock it. Do not create unsigned commits, and do not work around the prompt.
- Any commit that is already unsigned must be rewritten and re-signed before further work.
- This applies to the parent repository and both submodules (`third_party/balatro-rs`, `third_party/balatrobot`).

## Use subagents for large changes

- Delegate large, independent code changes to subagents to keep the main
  orchestrator context small.
- Give each subagent the relevant roadmap section, exact files, constraints,
  and an explicit instruction not to commit. The orchestrator reviews diffs,
  runs tests, and creates signed commits.

## Roadmap

- `docs/jimbo_rl_roadmap.md` is the single source of truth for the RL plan,
  current focus, task log, and decisions. Read §0, §3, and §16 before starting
  work, and update the task log when you finish.
