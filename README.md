# Jimbo

A Balatro bot. The long-term design has two engines:

- **Micro**: given the current blind, choose plays, discards, card order, and
  joker order to maximize the probability of clearing the blind and then the
  money earned from it.
- **Macro** (later): shop, packs, vouchers, skip tags, and run-level economy.

## Status

M4: recursive one-ply micro planner. Wave 1 structural jokers are in.

- `balatrobot` gamestate is parsed into a `balatro-rs::Game`.
- Jokers are mapped generically with `Jokers::from_id`; unknown and
  unimplemented jokers are reported instead of silently faked.
- Wave 1 adds Four Fingers, Shortcut, Smeared Joker, Splash, Blueprint,
  Brainstorm, and Seltzer. Rule-flag jokers feed hand classification; Splash
  makes every played card score, including for card-counting jokers; Blueprint
  and Brainstorm copy the neighboring joker's effects; Seltzer retriggers and
  tracks its remaining hands.
- The mod exposes sanitized per-card ability state (joker counters such as
  Seltzer's remaining hands), stable blind keys, and the discard pile.
- The pure scorer matches the client on hand types, enhancements, editions,
  seals, Stone/Gold timing, and the client's Glass multiplier.
- The planner enumerates plays, optimizes card and joker order, and evaluates
  discard/play choices with Monte Carlo rollouts over the known draw pile using
  common random numbers.
- M4 adds a one-ply recursive expectimax after the root action: the next hand's
  play/discard choice is chosen by lookahead rather than a fixed greedy policy,
  with exact last-hand handling.
- If a play is guaranteed to clear the blind, it is taken immediately (best
  clearing play by cash-out money). The planner never discards a winning hand.
- The objective prefers survival, then cash-out money (blind reward + interest
  + unused hands + held Gold). Discards are free and are used to preserve
  hands when that earns more unused-hand money.
- Every live decision is shadow-validated against the actual score/money;
  divergences go to `target/fidelity_mismatches.jsonl`.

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

- M4 is one-ply recursion plus exact last-hand handling; deeper expectimax,
  beam search, and richer chance sampling are future work.
- `balatro-rs` does not implement every joker or boss blind. Unimplemented
  jokers are logged and score as if absent.
- Stateful jokers (Ride the Bus, Green Joker, Obelisk, Spare Trousers, etc.)
  need per-instance state that the gamestate does not expose yet. They are
  logged until the mod patch/state importer lands.
- Vanilla Balatro never reshuffles the discard pile, and the remaining draw
  pile is exposed exactly, so draws are modeled correctly. Full-deck and
  discard-scaling jokers still need a local discard-pile tracker; those jokers
  are mostly unimplemented today.
- The money model covers base blind reward, interest, unused hands/discards,
  and held Gold. Rental costs and end-of-round joker money are not modeled yet.
