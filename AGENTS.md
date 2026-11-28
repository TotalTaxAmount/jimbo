# Agent Rules

## Commit signing is mandatory

- NEVER bypass GPG signing. Do not use `commit.gpgsign=false`, `--no-gpg-sign`, `-c commit.gpgsign=false`, or any equivalent.
- If the signing key is locked, STOP and wait for the user to unlock it. Do not create unsigned commits, and do not work around the prompt.
- Any commit that is already unsigned must be rewritten and re-signed before further work.
- This applies to the parent repository and both submodules (`third_party/balatro-rs`, `third_party/balatrobot`).
