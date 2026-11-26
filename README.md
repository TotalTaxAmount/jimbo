# Jimbo

A Balatro bot. The long-term design has two engines:

- **Micro**: given the current blind, choose plays, discards, card order, and
  joker order to maximize the probability of clearing the blind and then the
  money earned from it.
- **Macro** (later): shop, packs, vouchers, skip tags, and run-level economy.

## Status

M0: live state parsing and a naive level-0 policy.

- `balatrobot` gamestate is parsed into a `balatro-rs::Game`.
- Jokers are mapped generically with `Jokers::from_id`; unknown and
  unimplemented jokers are reported instead of silently faked.
- The micro policy currently enumerates every legal 1-5 card play and picks the
  highest immediate score. Discards, money, joker ordering, and search come
  next.

## Repository layout

```
src/balatrobot/      JSON-RPC client and typed gamestate model
src/engine/          orchestrator + micro policy
third_party/         git submodules (forks)
scripts/link-mod.sh  link the vendored mod into Balatro
```

`third_party/balatro-rs` is wired in through a Cargo path dependency:

```toml
balatro-rs = { path = "third_party/balatro-rs/core" }
```

## Setup

Clone with submodules:

```bash
git clone --recurse-submodules git@github.com:TotalTaxAmount/jimbo.git
```

If the submodule directories are empty:

```bash
git submodule update --init --recursive
```

Both submodules track the `jimbo` branch on their fork:

- `third_party/balatro-rs` - `TotalTaxAmount/balatro-rs`
- `third_party/balatrobot` - `TotalTaxAmount/balatrobot`

### Editing a fork

1. Edit and commit inside the submodule, then push `jimbo`.
2. In the parent repo, stage the new gitlink:
   `git add third_party/balatro-rs && git commit`.

## Running

```bash
cargo run
```

The bot talks to Balatro over JSON-RPC at `127.0.0.1:12346`. Start Balatro with
the balatrobot mod first. To use the vendored mod:

```bash
scripts/link-mod.sh
# or: BALATRO_MODS_DIR=/path/to/Mods scripts/link-mod.sh
```

### Commands

| Command | Action |
| --- | --- |
| `health` | Check the RPC connection |
| `state` | Parse and print the current game state |
| `raw` | Print the raw gamestate JSON |
| `start [STAKE] [DECK]` | Start a run (defaults: `WHITE RED`) |
| `play` | Advance one step (select blind, play a hand, cash out, leave shop) |
| `auto [STEPS]` | Advance up to STEPS steps (default 100) |
| `quit` | Exit |

## Current limitations

- The micro policy is naive: no discard search, no money objective, no joker
  reordering, no rollouts.
- `balatro-rs` does not implement every joker or boss blind. Unimplemented
  jokers are logged and score as if absent.
- Stateful jokers (Ride the Bus, Green Joker, Obelisk, Spare Trousers, etc.)
  need per-instance state that the gamestate does not expose yet. They are
  logged until the mod patch/state importer lands.
- The gamestate does not expose the discard pile, so deck composition can be
  incomplete mid-round. A tracker or a small balatrobot patch is planned.
