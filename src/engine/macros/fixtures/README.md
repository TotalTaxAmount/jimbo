# Run fixtures (Batch 2.4c2)

Saved-run fixtures start `bench --mode run` from a constructed or captured
state instead of ante 1. They are deterministic JSON documents.

## Format

```json
{
  "schema_version": 1,
  "schema_name": "jimbo.run.fixture",
  "name": "ante8_flush_five_win",
  "seed": 2401235441,
  "ante": 8,
  "cap": 8,
  "notes": "Constructed ante-8 Violet Vessel state...",
  "game": { }
}
```

- `schema_version` / `schema_name`: guarded by `src/engine/fixture.rs`.
- `seed`: the seed passed to `new_run` for this state (kept for logging and
  provenance).
- `ante` / `cap`: the starting ante and the highest ante whose Boss Blind ends
  the run. They must match `game.ante_current` and `game.ante_end`.
- `game`: the full `balatro_rs::game::Game` serde form. Loading goes through
  `Game::from_json`, which rebuilds joker effects and advances card/Joker id
  counters.

Fixtures are small enough to review in a diff. The ante-8 states are one-hand
wins so replay is fast.

## Files

| File | Cap | Validated result |
|---|---|---|
| `ante8_flush_five_win.json` | 8 | Wins ante 8 (Violet Vessel, 300,000 target) in one hand: level-9 Flush Five of five Polychrome King of Hearts with The Duo/Trio/Family/Tribe + Joker. |
| `ante8_baron_held_kings_win.json` | 8 | Wins ante 8 in one hand: level-13 High Card with five Steel Kings held and Baron ×2, Mime, Blueprint, Brainstorm. |
| `ante8_flush_five_endless10.json` | 10 | Starts at ante 8 and wins through ante 10. King-heavy deck sustains Flush Five across blinds. |

The fixtures are validated by:
- `src/engine/fixture.rs` unit tests (schema, malformed/missing files,
  round-trip).
- `bench` unit test `committed_winning_fixtures_win` (both cap-8 fixtures
  produce `RunEnd::Win` with deterministic Micro budgets).

## Commands

```sh
# Start from a fixture and log positive transitions.
cargo run --release --bin bench -- \
  --mode run --fixture src/engine/macros/fixtures/ante8_flush_five_win.json \
  --quick --log-transitions target/fixture_flush_five.jsonl

# Ante-8..10 endless fixture; P(reach ante 10) = 100% for this run.
cargo run --release --bin bench -- \
  --mode run --fixture src/engine/macros/fixtures/ante8_flush_five_endless10.json \
  --quick --log-transitions target/fixture_endless10.jsonl

# Save a high-ante state from a normal run (on a win or at a chosen ante).
cargo run --release --bin bench -- \
  --mode run --cases 1 --seed 0x5EED --quick \
  --save-fixture target/run_ante3.json --save-fixture-ante 3

# Evaluate one state with macro search. No full run is played.
cargo run --release --bin bench -- \
  --search-fixture path/to/shop_or_blind_select.json \
  --search-rollouts 4 --search-fast
```

`--search-fixture` accepts a `Shop`, `PreBlind` (blind select), `PostBlind`, or
`PackOpen` fixture. A `Blind` fixture reports that macro search has no non-blind
action and exits. `--search-fast` uses one Micro world with no recursive
lookahead; `--search-serial` disables Rayon for timing comparisons.

## Determinism

The same seed plus unlimited (non-wall-clock) Micro budgets reproduces the
same macro/action sequence in a fresh process. `--quick` enables wall-clock
search budgets, so it is not guaranteed to be bit-identical between runs.

The bench sets `state_seed` from the visible game state, which includes card
ids. Within one process the global card-id allocator is monotonic; fidelity of
"same seed" comparisons therefore assumes separate process invocations (the
normal CLI usage). The seed suite runs each seed once per process.
