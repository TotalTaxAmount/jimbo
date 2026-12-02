# Jimbo

A Balatro bot. The long-term design has two engines:

- **Micro**: given the current blind, choose plays, discards, card order, and
  joker order to maximize the probability of clearing the blind and then the
  money earned from it.
- **Macro** (later): shop, packs, vouchers, skip tags, and run-level economy.

## Status

The micro planner covers all 150 vanilla jokers and runs a one-ply recursive
search.

- `balatrobot` gamestate is parsed into a `balatro-rs::Game`.
- Jokers are mapped generically with `Jokers::from_id`; unknown jokers are
  reported instead of silently faked.
- Structural jokers include Four Fingers, Shortcut, Smeared Joker, Splash,
  Blueprint, Brainstorm, and Seltzer. Rule-flag jokers feed hand classification;
  Splash makes every played card score, including for card-counting jokers;
  Blueprint and Brainstorm copy the neighboring joker's effects; Seltzer
  retriggers and tracks its remaining hands.
- The remaining jokers cover passive/config effects, scaling and selector
  jokers, round-end economy and destruction, blind-selection and
  card-generation effects, and shop/macro effects. A generic lifecycle event
  hook covers blind selection, hand play, discards, card add/destroy,
  consumable use, rerolls, packs, sales, bosses, and shop exit.
- The mod exposes sanitized per-card ability state (joker counters, scaling
  values, selectors, sell bonuses), stable blind keys, skips, and the discard
  pile.
- The pure scorer matches the client on hand types, enhancements, editions,
  seals, Stone/Gold timing, boss rules, and the client's Glass multiplier. The
  live differential matrix passes with all 150 jokers and no skips.
- The planner enumerates plays, jointly searches card and joker order (exact up
  to five jokers, coordinate ascent above), adds the best play of each made-hand
  rank as a setup candidate, and evaluates discard/play choices with Monte
  Carlo rollouts over the remaining draw pile using common random numbers.
- After the root action, a one-ply recursive expectimax chooses the next hand's
  play/discard by lookahead rather than a fixed greedy policy, with exact
  last-hand handling.
- If a play is guaranteed to clear the blind, it is taken immediately. Among
  clearing plays and joker orders, expected cash wins: the order is re-optimised
  for expected money (including held Gold, Mime and red-seal retriggers), and
  the exact last hand prefers cash over score. The planner never discards a
  winning hand.
- The objective prefers survival, then cash-out money (blind reward + interest
  + unused hands + held Gold). Discards are free and are used to preserve
  hands when that earns more unused-hand money.
- Every live decision is shadow-validated against the actual score/money;
  divergences go to `target/fidelity_mismatches.jsonl`.

## Repository layout

```
jimbo-types/          shared config and blind-intent types
jimbo-client/         JSON-RPC client and typed gamestate model
jimbo-micro/          blind planner
jimbo-macro/          run, shop, pack, and consumable policy
src/                  root `jimbo` app: live loop, run/search/data, binaries
third_party/          git submodules (forks)
scripts/link-mod.sh   link the vendored mod into Balatro
```

The root crate re-exports the split crates so existing paths such as
`jimbo::engine::micro::Micro` and `jimbo::balatrobot::BalatroBot` keep working.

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
cargo run --release
```

Release builds are strongly recommended: the planner evaluates tens of worlds
per decision, and debug builds are roughly an order of magnitude slower. The
rollout budget in `jimbo.yaml` caps a decision either way.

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
| `auto [STEPS]` | Advance up to STEPS steps (default 100), through shops |
| `auto blind` / `n` | Play the current blind through cash-out and stop at the shop |
| `help` | Show the command list |
| `quit` | Exit |

### Differential matrix

`cargo run --bin matrix -- --suite score` runs the scoring scenarios (all 150
jokers). `--suite exotic` runs blind-selection, first hand/discard,
discard-specific, end-of-blind, and condition-gap scenarios. `--suite all`
runs both; `--filter` and `--limit` still apply.

## Current limitations

- The planner is one-ply recursion plus exact last-hand handling; deeper
  expectimax and richer chance sampling are future work.
- Joint card/joker search is exhaustive only up to five jokers; above that it
  is coordinate ascent with a budgeted beam search. Roots and rank setups are
  capped by config.
- All 150 vanilla jokers are implemented, but some boss blinds and tag effects
  are still simplified.
- Stateful jokers import their live counters/selectors from the mod. A few
  random or macro-only effects use expected values or simplified semantics
  (e.g. Misprint, Diet Cola's tag application).
- Vanilla Balatro never reshuffles the discard pile, the remaining draw pile
  is exposed exactly, and the discard pile is imported, so draws are modeled
  correctly.
- The money model covers base blind reward, interest (including To the Moon),
  unused hands/discards, held Gold, end-of-round joker payouts, sell-value
  growth, and Credit Card debt. Rental costs are not modeled yet.
- The macro engine (shop/pack/voucher/skip decisions) is not built yet; the
  shop jokers are implemented in the simulator and will be used when macro
  lands.
