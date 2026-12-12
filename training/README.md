# Entity-transformer value/Q pipeline

This directory trains an entity-transformer model from macro transition logs and
serves it in closed-loop and live games. It predicts:

- **`V_win`** - one logit for the probability that the run wins the real game.
- **`V_depth`** - a 38-way distribution over terminal antes **1..38**, plus a
  differentiable expected ante `sum(p(ante) * ante)`.
- **per-action Q** - one `Q_win` logit and one 38-bin terminal-ante distribution
  for every action that search evaluated at the state.

The model consumes a typed entity sequence (global state, Jokers, cards,
consumables, shop offers, vouchers, tags, packs) plus action tokens. Actions are
encoded by `jimbo_rl.policy.encode_action`, so variable legal-action lists,
targeted packs/Tarots, and blind intent pseudo-actions need no fixed action
vocabulary. There is deliberately **no policy or behavior-cloning head**:
`chosen_action` and `chosen_action_index` are never model inputs or targets.

Training is implemented and smoke-tested. The committed pilot is still a
smoke-test set, not a large-scale training set; real training needs more
searched runs.

## Environment

Use the repo Nix shell for a CPU-capable PyTorch environment:

```sh
cd /path/to/jimbo
nix-shell --run 'cd training && python3 -m unittest discover -s tests -v'
```

For a CUDA build or a pinned Python version, use `uv`/venv (3.10+; 3.11
recommended) and install the package there. Do not install into the host 3.14
interpreter.

```sh
cd training

# uv
uv venv --python 3.11
. .venv/bin/activate
uv pip install -e ".[dev]"
```

Nix users can get a shell with Python and uv, then run the same commands:

```sh
nix shell nixpkgs#python311 nixpkgs#uv
```

`torch` and `pytest` are declared in `pyproject.toml`.

## Data generation

Transitions are JSONL from `bench --mode run --log-transitions`, schema
`jimbo.macro.transition` **v5** (terminal-only, game-relative win labels; a
`blind` step may carry `SellJoker`/`SellConsumable`/`UseConsumable`/
`ContinueBlind` legal actions), embedding observation
schema `jimbo.macro.observation` **v2 or v3**. Observation v2 adds a phase-gated
`micro_context` block with the Micro planner's survival estimates; v3 adds the
run setup (`deck`/`stake`). Observation v2 loads with an empty context and
default Red/White setup.

```sh
# From the repository root. One normal run.
cargo run --release --bin bench -- \
  --mode run --cases 1 --seed 0x5EED --micro-fast \
  --log-transitions datasets/transitions/jimbo_transitions.jsonl

# A deterministic fixture run that starts at ante 8.
cargo run --release --bin bench -- \
  --mode run --fixture tests/fixtures/ante8_flush_five_win.json \
  --micro-fast --log-transitions datasets/transitions/jimbo_fixture_win.jsonl

# A batch of runs; pass the same glob to the trainer.
mkdir -p datasets/transitions
for seed in 1 2 3 4 5; do
  cargo run --release --bin bench -- \
    --mode run --cases 10 --seed "$seed" --micro-fast \
    --log-transitions "datasets/transitions/seed_${seed}.jsonl"
done
```

Generated datasets belong under `datasets/`, which is git-ignored and outside
`target/`, so `cargo clean` does not delete them. The current T5.3 value dataset
lives in `datasets/m3/t5_sweep/` (views under `datasets/m3/t5_train_view/`
and `datasets/m3/t5_mixed_view/`).

`--micro-fast` is the preferred profile for reproducible observation features:
it uses the fixed two-world deterministic Micro profile (`worlds=2`,
`recursive_depth=0`, no wall-clock budgets), so the generated `micro_context`
does not depend on machine speed or load. `--quick` instead sets wall-clock
search budgets, so its results vary across processes and machines; use it for
throwaway campaigns, not training data. Search rollouts already use the same
fixed profile under `--search-fast`. The committed sample at
`tests/fixtures/transitions_v5_sample.jsonl` is small (4 records,
one run) and is used by the stdlib tests.

## Dataset validation and manifests

Before training on a corpus, validate it and write a provenance manifest:

```sh
nix-shell --run 'cd training && python3 -m jimbo_rl.validate \
  --data "../datasets/m3/t5_train_view/*.jsonl" \
  --manifest "../datasets/m3/t5_train_validation.json" \
  --policy teacher5 \
  --role value-corpus'
```

The validator checks terminal reward/win/`won_game` agreement, non-terminal
zeros, legal action indices and chosen-action identity, successor-observation
alignment, step ordering, and Joker offer/purchase coverage. It exits non-zero
on errors and records warnings (for example coverage below the requested
threshold). The manifest records run/record/win counts, schemas, seeds,
coverage, and the build/runtime/simulator revisions parsed from bench logs.

## Labeling rules

Each run is one `run_id`. Labels are attached at the run level; every record in
a run gets the same terminal labels.

Schema v5 adds `won_game`, a **game-relative** label: did the run clear the real
ante-8 win, regardless of the configured `ante_cap`? The older `win` flag is
**cap-relative** (`end_reason == "win"` means the Boss Blind of `ante_cap` was
cleared), so a cap-10 loss at ante 9 has `win=false` but `won_game=true`, and a
cap-1 smoke win has `win=true` but `won_game=null`.

| Terminal run | `won_game` (v5) | `win` label | `depth` | Default |
|---|---|---|---|---|
| `end_reason == "win"`, `ante_cap >= 8` | 1 | 1 | `final_ante` clamped to 1..38 | included |
| `end_reason == "lose"`, `final_ante > 8` | 1 | 1 | `final_ante` clamped to 1..38 | included |
| `end_reason == "lose"`, `final_ante == 8` | 0 | 0 | `final_ante` clamped to 1..38 | included |
| `end_reason` win/lose with `ante_cap < 8` | `null` (masked) | masked | `final_ante` clamped to 1..38 | included, depth only |
| `step_cap` | `null` (masked) | masked | masked | excluded |
| no terminal record | masked | masked | masked | excluded |

- `won_game` is `true` when `final_ante > 8`, or when `final_ante == 8` and the
  run won. A loss on the ante-8 Boss is therefore `false`. A configured cap below
  8 cannot establish a game win, so `won_game` is `null` and the win target is
  masked instead of teaching a false loss; its depth target is kept.
- Version 3/4 records have no `won_game`; the labeler falls back to their
  cap-relative `win` flag. `step_cap` and incomplete runs keep their existing
  masked-label behavior.
- `depth_label_raw` keeps the unclamped `final_ante`; `depth_label_exact` is
  `true` iff it was already in 1..38. The committed sample loses at ante 5, so
  its depth label is 5 with `depth_label_exact == true`.
- The dataset loader can keep step-capped or incomplete runs with masked
  win/depth targets via `include_step_cap`/`include_incomplete`; the entity
  trainer uses the default exclusions. Masked samples contribute to neither
  value loss.
- Splits are by `run_id`, never by record, so a run cannot leak across
  train/val/test.
- `exploratory` is preserved on every sample. It is not used as a loss weight
  by the entity trainer.
- `next_observation` is not a separate sample in `train_entity`; only the
  pre-action observation is used.

## Feature schema (`FEATURE_VERSION = 3`)

`jimbo_rl/features.py` emits **`FEATURE_DIM = 2554`** finite floats clamped to
`[-10, 10]`. The layout is data independent and built from stable vocabularies;
unknown categorical values use an explicit `unknown` bucket. `FEATURE_NAMES`
contains one name per dimension and `FEATURE_SLICES` maps each top-level block
to its `slice`.

| Block | Dim | Contents |
|---|---:|---|
| `setup` | 23 | 15 deck one-hots + 8 stake one-hots (observation v3; v2 defaults to Red/White) |
| `global` | 90 | stage/blind/next/blind boss one-hots; ante/round; log10 target/score/ratio; hands/discards; money/debt/interest/reroll; deck/hand/slot sizes; run stats and skips |
| `hand_levels` | 48 | 12 scoring ranks × level, log chips, log mult, plays |
| `vouchers` | 33 | 32 base-game voucher ids + unknown multi-hot |
| `tags` | 25 | 24 base-game tag ids + unknown multi-hot (owned/banked plus ante tags) |
| `jokers` | 538 | 8 fixed slots; present/hidden, 32-bucket identity hash, edition, stickers, rarity, state counter/aux/selector hash, sell/cost |
| `consumables` | 199 | 6 fixed slots; present/negative, 24-bucket identity hash, kind, targets, sell value |
| `shop` | 803 | per-catalog fixed shelf slots (4 Jokers, 4 consumables, 2 vouchers, 4 cards, 4 packs): cost, free/affordable, identity hash, type-specific fields |
| `open_pack` | 354 | picks, aggregate kind counts, 5 fixed content slots with kind/identity/card identity |
| `deck` | 61 | known/unknown counts and rank, suit, enhancement, edition, seal distributions |
| `hand` | 372 | 8 fixed card slots with presence/hidden/known, rank/suit/enhancement/edition/seal, debuff, bonus chips |
| `micro` | 8 | phase-gated last-blind `p_clear`/expected cash/clear margin/cleared and current-blind `p_clear`/expected cash |

The manifest is exported through `FEATURE_MANIFEST` in `jimbo_rl/features.py`.

### Micro survival features

Observation v2's `micro_context` carries the Micro planner's belief-aware
estimates, and the `micro` block encodes eight fixed dims:

- Last blind: `present`, `p_clear` (clamped to `[0, 1]`), expected cash and
  clear margin as `log10(1 + max(0, x))`, and `cleared`.
- Current blind: `present`, `p_clear`, and expected cash as
  `log10(1 + max(0, x))`.

The encoder repeats the Rust phase gate: `last_blind` is read only at
`pre_blind`, `post_blind`, `shop`, and `pack_open`; `current_blind` only at
`blind`. At `end`, `tarot_hand`, and `spectral_hand`, or when the context is
absent or invalid, the block is all zeros with `present=0`. These are survival
and estimate features from sampled belief worlds, not hidden hand identities or
future draw order. `margin` is the planner's pre-action estimate of the score
above the blind target on a clear, clamped at zero; it is not a post-hoc reveal
of hidden cards.

### Action features and Q targets

`jimbo_rl/policy.py` turns one legal action or blind intent into a **52-float**
feature vector (`ACTION_FEATURE_VERSION = 4`): 18 action-kind one-hots
(including the blind-stage `ContinueBlind` control, the Python-only
`BlindIntent` pseudo-action, and `BuyAndUseConsumable`), `has_slot`/`slot_norm`,
`has_blind` plus four blind one-hots, `target_count / 8`, eight target slots with
`present` and `index / 8`, and a fixed 10-float intent block (`has_intent`, the
Clear/Farm/Dig/Setup one-hots, `play_count / 8`, `discard_count / 8`,
`risk_floor`, `max_discards / 8`, and `max_hands / 8`). Card identities and
hidden information are never read.

`BuyAndUseConsumable` is a separate shop action for a targetless consumable
(planets, The Hermit, Temperance, etc.). It pays for and applies the item
without occupying a consumable slot. Eligibility also checks that the effect
has somewhere to go: The Fool requires a last Tarot/Planet and one free
consumable slot; High Priestess/Emperor require one free slot; Judgement, Soul,
and Wraith require a free Joker slot; Wheel/Ectoplasm/Ankh/Hex require at least
one Joker. Target-bearing Tarots/Spectrals and hand-touching Spectrals are not
eligible. The existing `BuyConsumable` action remains available for holding the
item for later.

Legacy v3 action-feature checkpoints (51 floats) load by inserting a zero
column for `BuyAndUseConsumable` at index 17 and shifting old columns 17..50 to
18..51, preserving the old action outputs. Legacy v3 prepared corpora are
padded the same way at load time. New checkpoints/corpora use v4/52.

`build_q_target` reads `record.search.stats` and keeps one target per evaluated
action:

- `q_win` is the game-relative win rate. Newer search summaries carry it
  directly; older summaries derive it from `final_antes` and `ante_cap`, using
  the cap-relative `wins` at cap 8 so an ante-8 Boss loss is not mistaken for a
  win.
- `q_depth` is a normalized 38-bin terminal-ante distribution. Antes outside
  1..38 are clamped into the first/last bin.
- Q targets skip stale or unknown legal indices and apply no low-signal filter.
  They are built for exploratory records too, because search stats are
  counterfactual.
- Records without `search.stats` have no Q target and contribute only value
  loss.

### Hidden-information contract

The encoder never reads a card `id` (ids correlate with deck creation order).
For a hand card with `hidden: true`, only `present`, `hidden`, and
`identity_known=0` are set; every identity dimension is zero. A hidden Joker
only sets `present` and `hidden`; its identity hash, edition, rarity, state,
and costs are zero. `schema.py` also rejects incoming JSON where a hidden hand
card carries an id/rank/suit/enhancement/edition/seal, or where a hidden Joker
carries a key/name/edition/state/cost/rarity. Deck composition is already
computed by the Rust encoder over visible cards only. The `micro` estimates
come from the planner's partial-information belief worlds, so they describe
survival probability and margin without exposing hidden identities or future
draws.

## Training

Train the entity transformer with `jimbo_rl.train_entity`:

```sh
cd training
python -m jimbo_rl.train_entity \
  --data '../datasets/transitions/*.jsonl' \
  --val-fraction 0.1 \
  --test-fraction 0.1 \
  --seed 0 \
  --epochs 30 \
  --batch-size 256 \
  --lr 5e-4 \
  --d-model 128 \
  --nhead 4 \
  --layers 4 \
  --ff 512 \
  --dropout 0.1 \
  --positive-class-weight 2.0 \
  --q-loss-weight 0.5 \
  --device auto \
  --output-dir runs/entity_transformer
```

### Prepared corpora (fast/lazy loading)

For large corpora, convert the JSONL runs once into a manifest plus compact
numeric shards. Preparation scans in parallel, builds the vocabulary from the
train split only, and writes variable-length token/action arrays without
materializing every Python record:

```sh
cd training
python -m jimbo_rl.prepare_corpus \
  --data '../datasets/m3/t5_sweep/raw/*.jsonl' \
  --output ../datasets/m3/t5_corpus_1k \
  --seed 7 --workers 8 --progress
```

The output contains `manifest.json`, `vocab.json`, and `shards/*.npz`. Then
train directly from the directory:

```sh
python -m jimbo_rl.train_entity \
  --data ../datasets/m3/t5_corpus_1k \
  --epochs 12 --batch-size 512 --num-workers 0 --amp --progress \
  --device cuda --output-dir ../datasets/runs/entity_t5_corpus
```

The corpus split is fixed by the manifest's `--seed`, `--val-fraction`, and
`--test-fraction`; those flags are ignored when training from a corpus. Shards
are loaded lazily and cached, so startup reads only the manifest. `--num-workers
0` is fastest for this path; worker processes are mainly useful for the JSONL
loader. On the 1,000-run T5 corpus preparation took about 81 s with 8 workers;
the largest preparation process peaked around 200 MB (the eager loader needed
21 GB in one process), and a full train split pass over 100,920 samples took
1.45 s.

The trainer builds the entity vocabulary from the **train split only**, then
pre-tokenizes observations once (use `--no-cache-tokens` to tokenize on demand
in DataLoader workers). Losses are:

- value win BCE and 38-bin depth cross-entropy from run labels;
- Q win BCE and Q depth cross-entropy on search-evaluated actions only.

There is no policy, behavior-cloning, or chosen-action loss. `--q-loss-weight 0`
disables the Q loss while keeping the Q heads. Records without search stats are
masked out of the Q loss.

Outputs in `runs/entity_transformer/`:

- `checkpoint.pt` - final epoch: model, optimizer, config, vocab, feature/action
  versions, split, and final metrics.
- `best.pt` - best total validation loss.
- `config.json` - CLI args, model config, vocab sizes, feature/action versions,
  split run ids, timing, label mapping, and the explicit loss scope.
- `vocab.json` - the train-only entity vocabulary.
- `metrics_history.json` - per-epoch train loss, validation loss, and full
  value/Q metrics.

Useful flags:

- `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--gradient-clip` -
  optimization.
- `--depth-loss-weight`, `--q-loss-weight` - loss weights.
- `--positive-class-weight` - BCE `pos_weight` for the rare win class.
- `--d-model`, `--nhead`, `--layers`, `--ff`, `--dropout`, `--max-tokens`,
  `--max-positions` - model size.
- `--amp` - CUDA fp16 autocast + `GradScaler`.
- `--num-workers`, `--no-cache-tokens` - tokenization/DataLoader throughput.
- `--tokenize-workers`, `--progress` - JSONL pre-tokenization parallelism and
  phase progress.
- `--limit-runs`, `--limit-samples` - small local runs.
- `--smoke` - one forward/backward step; writes no checkpoint.
- `--device`, `--output-dir`, `--log-every` - runtime and output.
- `--data` - JSONL paths/globs, or a prepared corpus directory.

## Evaluation

There is no standalone evaluate command. Evaluation runs inside training on the
validation split every epoch and writes the full report to
`metrics_history.json`:

- win AUROC, accuracy, Brier, ECE, mean probability, and positive rate;
- depth expected MAE, NLL, argmax accuracy, and a per-ante table;
- Q top-1 against the target best action (max `q_win`, then expected depth),
  Q mean win-rate regret, Q win Brier/ECE, and soft-target depth NLL.

The split is stored by `run_id` in `config.json` and the checkpoints, so a run
cannot move between train/val/test. Use `--smoke` for a quick forward/backward
check that prints finite losses without writing files:

```sh
cd training
python -m jimbo_rl.train_entity \
  --data "../tests/fixtures/transitions_v5_sample.jsonl" \
  --smoke --device cpu --batch-size 2 \
  --d-model 32 --nhead 4 --layers 1 --ff 64 \
  --limit-runs 1 --limit-samples 2 \
  --output-dir runs/entity_smoke
```

Closed-loop rollout is the behavioral evaluation of a saved checkpoint; see the
next section.

## Closed-loop evaluation

`jimbo-env` owns a full run and prints one compact JSON object per line. At every
blind prompt it sends a normal `stage="blind"` decision with Joker/consumable
sales, consumable uses, and final `ContinueBlind` legal actions; the Python
evaluator chooses one. `ContinueBlind` runs exactly one Micro play/discard and
then prompts again; a sale or consumable use keeps the blind open and prompts
again immediately. Build the binary once from the repository root:

```sh
cargo build --release --bin jimbo-env
```

Then run the heuristic baseline, one-step value lookahead, and Q lookahead from
`training/`:

```sh
cd training

# Heuristic Macro/Micro baseline; no checkpoint is loaded.
python -m jimbo_rl.closed_loop \
  --policy heuristic \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/m3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --output runs/closed_loop_heuristic.json

# One-step value lookahead with the entity V_win/V_depth heads.
python -m jimbo_rl.closed_loop \
  --policy value \
  --checkpoint ../datasets/runs/entity_t5_mixed12/best.pt \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/m3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --device cpu \
  --risk-epsilon 0.05 \
  --output runs/closed_loop_value.json

# Direct per-action Q scoring; no probes are sent.
python -m jimbo_rl.closed_loop \
  --policy q \
  --checkpoint ../datasets/runs/entity_t5_mixed12/best.pt \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/m3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --device cpu \
  --risk-epsilon 0.05 \
  --output runs/closed_loop_q.json
```

Relative input paths are resolved against the current directory first and the
repository root second, so the commands above work from either `training/` or
the repository root. `--output` stays relative to the current directory.
`--policy value` and `--policy q` require an explicit `--checkpoint`; there are
no implicit default checkpoint paths.

The checkpoint is an entity-transformer checkpoint with its vocabulary. It is
loaded once, kept in eval mode, and used for every seed.

Value mode probes every legal action on a cloned state, including blind-stage
sale/`ContinueBlind` actions. At each external decision it sends
`{"probe":[...legal action positions...]}` and reads one `probes` response, then
sends the chosen `{"action_index":N}`. Each probe is scored as follows:

- terminal: `win`/`lose` score `p_win = 1.0`/`0.0` with depth `final_ante`;
  `step_cap` is a harness stop, not a game win, so it scores `p_win = 0.0`.
- non-terminal: the next observation is tokenized into the entity sequence and
  passed through the transformer; `p_win = sigmoid(win_logit)` and
  `expected_ante = sum(p(ante) * ante)` from the depth logits.

Selection takes the highest `p_win`. Candidates within `--risk-epsilon`
(default `0.05`) of that best win probability may trade the difference for a
higher `expected_ante`; exact score ties choose the lower action index. This is
one-step lookahead, not a search or rollout policy. `--verbose` logs the stage,
chosen action, and every probe's `p_win`/`expected_ante` to stderr.

Q mode scores every legal action of the decision directly with the entity Q
heads and sends `{"action_index":N}` immediately; it never requests a probe. For
each legal action:

- `p_win = sigmoid(q_win_logit)`;
- `expected_ante = sum(softmax(q_depth_logits) * ante)` over terminal antes
  1..38 (`DEPTH_MIN_ANTE`..`DEPTH_MAX_ANTE`).

Selection uses the same highest-`p_win` rule with `--risk-epsilon`. Q targets
are game-relative `Q_win` and the terminal-ante distribution. `--verbose` logs
the stage, chosen action key, and every legal action's Q `p_win`/`expected_ante`
to stderr.

Each episode reports `seed`, `win`, `final_ante`, `end_reason`, and `steps`.
The JSON summary aggregates successful episodes:

- `win_rate` and `wins`/`episodes`;
- mean, median, p90, and max final ante;
- `P(ante >= 8)`, and the same for 10, 15, 20, 30, and 38;
- mean steps and end-reason counts.

Failures are listed separately with their seed, error, and a stderr tail, and
are excluded from the metrics. The command continues with the remaining seeds
unless `--fail-fast` is passed. `--seeds` also accepts comma lists
(`--seeds 1,2,3`), or use `--seed-start`/`--seed-count`.

For a single saved state, `--fixture PATH` runs one episode and ignores seeds;
the fixture's cap and seed win. Other useful flags are `--max-steps` and
`--torch-threads`. Run heuristic, value, and q as separate invocations and
compare their JSON reports.

## Value-based online RL

`jimbo_rl.value_rl` is the value-head counterpart to `online_rl`. It collects
episodes with one-step **value lookahead** (the same selector used by
`closed_loop --policy value`) and fits `V_win` plus the 38-bin `V_depth` head to
the episode's Monte-Carlo outcome. Every visited macro state gets the terminal
win and final-ante target, so losing episodes still train the depth head.

Default stability settings:

- `--train-scope heads` freezes the transformer and trains only the two value
  heads.
- Monte-Carlo targets are attached to every visited state, not just the
  terminal transition.
- Evaluation uses value lookahead, not a q_win-only proxy.
- `best.pt` is selected lexicographically by wins then mean final ante.
- `--episode-workers N` collects N independent episodes concurrently, joins
  them, then performs the gradient updates against frozen weights for that
  batch. `--env-threads` bounds Rayon inside each `jimbo-env` process; when
  omitted with parallel workers it uses `cpu_count / workers` (capped at 8).
- `--eval-log-every N` prints `eval progress completed/total` lines every N
  completed seeds; the default is 10 and 0 disables it.
- `--episode-timeout N` kills one stuck environment episode after N wall-clock
  seconds and records it as a failure, so one pathological seed cannot block a
  whole parallel batch. The default is 600; 0 disables it.
- `--fixture-dir` and `--fixture-ratio` mix saved deep-start fixtures into
  rollout collection. Generate a diverse ante-4/5/6 set from existing winning
  seeds with:
  `python3 ops/generate_deepstart_fixtures.py --count 30 --workers 4 --antes 4 5 6`
  (default output: `datasets/m3/deepstart_fixtures`). No new data collection.

```sh
cd training
python -m jimbo_rl.value_rl \
  --checkpoint ../datasets/runs/entity_t5_5k_mixed/best.pt \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --output-dir ../datasets/runs/value_rl_t5_5k \
  --episodes 200 --seed 20000 --ante-cap 8 \
  --episode-workers 4 \
  --episode-timeout 600 \
  --fixture-dir ../datasets/m3/deepstart_fixtures \
  --fixture-ratio 0.15 \
  --offline-corpus ../datasets/m3/t5_5k_mixed_corpus \
  --offline-ratio 0.5 \
  --risk-epsilon 0.05 \
  --warmup 256 --train-every 1 --gradient-steps 4 \
  --batch-size 64 --lr 1e-4 --train-scope heads \
  --depth-loss-weight 1.0 --positive-class-weight 2.0 \
  --eval-seed-start 4000 --eval-seed-count 20 --eval-every 50 \
  --device cuda
```

`--offline-corpus` mixes prepared value-labelled batches from the corpus train
split into the gradient updates; `--offline-ratio 0.5` makes half the updates
offline. The default `--offline-curriculum` weights shards by winning and
ante-4+ run counts, avoiding a new data collection. Use
`--no-offline-curriculum` for uniform offline sampling. Omit
`--offline-corpus` for online-only updates.

Use `--eval-seed-count 100` for a decision-grade comparison. Resume from
`checkpoint.pt` with `--resume`; the replay buffer is not persisted. The value
lookahead selector is slower than direct Q scoring because it probes every
legal action.

## Online Q-return RL

`jimbo_rl.online_q` is the pure-RL Q-return trainer. It scores every legal
action directly with the scalar `q_return` head, trains with Double-DQN
targets, and keeps `q_win`/`q_depth` as auxiliary heads. No teacher actions and
no chosen-action policy loss are used.

A state-level `q_hint_win` head selects Macro→Micro `BlindIntent` hints at each
blind decision: Clear, ConserveDiscards, Farm, Dig, SetupPlay1/Discard1, and
generic CardBias variants (Face, MajoritySuit, ConnectedRanks, Pairs, Enhanced,
HighRank). A low-weight `q_hint_clear` auxiliary is trained on whether the
blind cleared, so hints get a dense signal before the first full-run wins.
Selection uses `p_win + hint_clear_weight * p_clear`. External `jimbo-env` runs
never read the teacher `blind_intent`; Micro applies only the learned hint and
falls back to Clear when it is invalid. Hints are re-evaluated at every blind
prompt, including after each Micro hand/discard when the policy chooses
`ContinueBlind`.

The shaped reward is:

- `+2.0` per ante cleared,
- `+0.25` per blind cleared,
- `+0.02` per dollar of positive cash-out money (shop purchases are not
  penalized),
- `+0.5 * delta(log1p(max single-hand score))` for new best hands,
- `+10.0` on a win, `0.0` on a loss,
- discount `gamma = 0.99`.

Exploration is epsilon-greedy (`0.3 -> 0.05` over ~20k decisions) plus
targeted shop sell/use and blind-skip sampling and a count-based bonus.
Per-hand runs can use stage-specific schedules and a choice-based clock:

```text
--blind-epsilon-start 0.02 --blind-epsilon-end 0.005
--pre-blind-epsilon-start 0.05 --pre-blind-epsilon-end 0.02
--epsilon-clock choice
```

`blind` is in-blind exploration; `pre_blind` is blind selection. Both override
endpoints must be supplied together. The `choice` clock advances only on
successfully collected decisions with at least two effective legal positions;
singletons still train but do not advance decay. The counter is saved in
checkpoints; a legacy checkpoint without it cannot be resumed with
`--epsilon-clock choice`.

`--replay-stratification per_hand` replaces the legacy shop/other rings with
four strata: `shop_pack` (uses `--shop-replay-fraction` for shop and pack_open),
`blind_intervention`, `blind_continue`, and `other`. Defaults are 0.35/0.20/
0.20/0.25 and the remaining fraction is `other`; fractions must not exceed 1.
Episode eviction removes all affected sampled rows through a reverse index, and
`--win-replay-extra` is rejected in this mode.

Parallel collection uses four environment workers. The existing prepared
corpus Q samples are used for offline Q-head pretraining; no new data corpus is
needed. The existing deep-start fixtures can be mixed in with
`--fixture-dir`/`--fixture-ratio`.

Offline pretraining defaults to `last_block` scope so the action-feature
projection and the last encoder block learn action semantics; the value
checkpoint never trained action tokens. Online training freezes the trunk for
the first 100 episodes, then unfreezes the last block. `--eval-q-head win` runs
the legacy `q_win` selector for comparison; eval always logs q_return/q_win
agreement and action counts. `--eval-fixture-dir` adds a final fixture eval
with ante-gain metrics; it never influences `best.pt`. `--skip-min-ante N`
masks `skip_blind` below ante N as an optional early-run experiment.

```sh
cd training
python -m jimbo_rl.online_q \
  --checkpoint ../datasets/runs/value_rl_t5_5k/best.pt \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --output-dir ../datasets/runs/online_q_return_v2 \
  --episodes 1000 --seed 50000 --ante-cap 8 \
  --episode-workers 4 --episode-timeout 600 \
  --offline-q-corpus ../datasets/m3/t5_5k_mixed_corpus \
  --offline-q-epochs 10 --offline-q-batch-size 128 \
  --offline-q-scope last_block \
  --fixture-dir ../datasets/m3/deepstart_fixtures \
  --fixture-ratio 0.10 \
  --replay-capacity 200000 --batch-size 64 \
  --gamma 0.99 \
  --lr 1e-4 --encoder-lr 3e-5 \
  --freeze-trunk-episodes 100 --train-scope-after last_block \
  --epsilon-start 0.30 --epsilon-end 0.05 \
  --epsilon-decay-decisions 20000 \
  --hint-epsilon 0.2 --hint-loss-weight 0.5 \
  --hint-clear-weight 0.25 \
  --hint-warmup 32 --hint-gradient-steps 2 \
  --hint-replay-capacity 50000 \
  --win-replay-extra 3 \
  --shop-explore 0.15 --blind-explore 0.10 --count-bonus 0.1 \
  --train-q-head win --eval-q-head win \
  --eval-seed-start 4000 --eval-seed-count 20 --eval-every 100 \
  --device cuda
```

The trainer saves `pretrained.pt` after offline Q pretraining,
`checkpoint.pt` after every episode batch, and `best.pt` when a held-out
evaluation improves. `summary.json` includes eval history, fresh vs fixture
metrics, and the `sell_preferred/sell_checks` diagnostic at boss shops. Use
`--eval-seed-count 100` for the final gate. `--eval-fixture-dir` adds a separate
final fixture eval that reports ante gain and never contributes to `best.pt`
selection. `--resume checkpoint.pt` restores model/counters/eval history;
the replay buffer is not persisted. For live serving, pass
`--policy q --q-head return` so the scalar Q-return head is used instead of the
legacy `q_win` selector.

### q_win target modes and the cap curriculum

`--q-win-target` supports five modes:

- `mc`: the episode outcome is copied onto the chosen action.
- `win-td`: fixed n-step targets (`--win-td-steps`, default 5). A genuine
  terminal within the window contributes `1`/`0`; truncation within the window
  masks the sample; otherwise the target bootstraps from the state after the
  window, with online action selection and target-network evaluation. The
  bootstrap is undiscounted.
- `win-td-event`: bounded blind-event targets. The target crosses
  `--win-td-event-count` public blind boundaries (`--win-td-event-kind
  boundary` counts entry or exit; `exit` counts only leaving a blind), capped
  by `--win-td-event-max-steps` actual transitions. Genuine terminals give
  `1`/`0`; truncation, missing references, and horizon overflow mask. At the
  boundary it bootstraps from the successor state with online action selection
  and target-network evaluation.
- `probe-v`: one-step probes every effective legal action and regresses on
  `V_win(s')`.
- `probe-q`: one-step probes use
  `max_a q_win_target(next_state, a)` with the target network.

`win-td-event` uses `--win-td-event-cut-nongreedy watkins` by default. Before
bootstrapping at the blind boundary, it scans intervening behavior actions and
cuts at the first one that is non-greedy under the current online network
(beyond `--win-td-event-cut-tolerance`), bootstrapping from that decision
state. The sampled starting action is never cut. Use `off` for an uncorrected
ablation.

`probe-v`/`probe-q` currently require `--allow-unsafe-probes`. The Rust probe
path advances Micro with `Micro::decide`, which derives a simulation belief
from the true hidden hand; it is not a public-information rollout. Probe modes
are offline diagnostics only until a public-belief probe path exists. `mc`,
`win-td`, and `win-td-event` never request probes.

Win-TD and win-TD-event keep a bounded episode-reference cache
(`--win-td-episode-capacity 4000`) so n-step targets can be recomputed at
training time from stored successor observations/actions/masks. Missing or
evicted episode references are masked, not filled with invented targets.

`--skip-min-ante` is applied consistently to behavior, evaluation, replay
masks, probe requests, and probe successor maximization. Filtering preserves
full action rows and original indices; if it would remove every action, the
original legal set is kept. Step-cap endings are stored as truncated
transitions: they are excluded from q_return TD, q_depth, and hint win/clear
labels, and never invent a terminal loss or final ante.

Cap-4 curriculum from the cap-3 checkpoint (post-fix eval: 8/50 at cap 4,
24/50 at cap 3):

```sh
cd training
python -m jimbo_rl.online_q \
  --checkpoint ../datasets/runs/online_q_cap3/best.pt \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --output-dir ../datasets/runs/online_q_cap4_wintd \
  --episodes 600 --seed 72021 --ante-cap 4 \
  --episode-workers 4 --episode-timeout 600 \
  --fixture-ratio 0 \
  --replay-capacity 200000 --batch-size 64 \
  --gradient-steps 1 --target-update 1000 --gamma 0.99 \
  --lr 1.5e-5 --encoder-lr 1.5e-5 \
  --freeze-trunk-episodes 100 --train-scope-after last_block \
  --epsilon-start 0.10 --epsilon-end 0.05 \
  --epsilon-decay-decisions 40000 \
  --skip-min-ante 9 --shop-explore 0.0 --blind-explore 0.0 \
  --count-bonus 0.05 \
  --train-q-head win --eval-q-head win \
  --hint-mode off \
  --q-win-target win-td-event \
  --win-td-event-kind boundary --win-td-event-count 1 \
  --win-td-event-max-steps 64 \
  --win-td-event-cut-nongreedy watkins \
  --win-td-episode-capacity 4000 \
  --q-win-weight 1.0 --q-return-weight 0.1 --q-depth-weight 0.15 \
  --positive-class-weight 1.0 --win-replay-extra 0 \
  --warmup 1000 --train-every 1 \
  --eval-seed-start 4000 --eval-seed-count 50 --eval-every 100 \
  --eval-workers 4 --money-reward 0 \
  --device cuda
```

`metrics.jsonl` records `q_win_target_mean`, `q_win_positive_rate`,
`q_win_labels`, `q_win_prob_spread`, `q_win_chosen_rank`, and, in win-TD,
`q_win_td_error_abs_mean`, `q_win_td_error_p90`, and
`q_win_td_missing_episode`. Win-TD-event additionally records
`q_win_event_boundary`, `q_win_event_terminal`, `q_win_event_bootstrap`,
`q_win_event_cut`, `q_win_event_cap`, `q_win_event_steps_mean`,
`q_win_event_count_mean`, `q_win_event_candidate_states` (unique evaluated),
`q_win_event_candidate_scanned`, `q_win_event_candidate_duplicates`,
`q_win_event_singleton_candidates_skipped`, `q_win_event_endpoint_states`,
`q_win_event_endpoint_reused_online`, and `q_win_event_target_states`.
Singleton candidates are skipped for Watkins, candidate/endpoint states are
deduplicated within a target call, and online rows already evaluated for a cut
state are reused. Per-episode pre-update diagnostics include
`q_win_initial_state_mean`, `q_win_initial_state_actual`,
`q_win_initial_state_abs_error`, `q_win_terminal_win_prob`,
`q_win_terminal_loss_prob`, `q_win_shop_prob_spread`,
`q_win_shop_best_minus_second`, `q_win_shop_states`,
`q_win_online_target_disagreement`, `q_win_online_target_prob_mae`, and
`q_win_online_target_states`. `q_win_mc_outcome_mean` is the win-transition
fraction in the sampled replay batch. Probe ranking diagnostics remain
probe-mode only. Cap wins are cap-relative; the final gate remains 100 fresh
seeds at ante cap 8.

`--amp` enables CUDA FP16 autocast with GradScaler for the Q learner, selection
scoring, event/candidate inference, and episode diagnostics; model weights stay
FP32. It is off by default because it introduces small numerical differences.
When `--q-return-weight 0`, the learner also skips the separate one-step
return/target bootstrap forward unless the q_win target mode itself needs it.

`--state-tensor-cache N` bounds a process-wide identity cache of per-observation
entity tensors shared by selection scoring, event-target candidates/endpoints,
episode diagnostics, hint training, and Q learning. Entries hold unpadded CPU
tensors and are padded per batch, producing exactly the same tensors as
`collate_entity_tokens` + `entity_batch_to_tensors`. The default capacity is
4096 observations; `0` disables reuse. `summary.json` reports cache `entries`,
`capacity`, `hits`, `misses`, and `evictions` under `state_tensor_cache`. On a
local cap-5 benchmark with an identical 592-step trajectory, enabling the cache
reduced wall time from 114.9s to 86.8–89.1s (about 24%), with a 98% hit rate.

### Batched macro inference (opt-in)

`--inference-batch-size N` routes macro-decision scoring through one shared
inference thread. Episode workers enqueue requests and block; the inference
thread accumulates up to `N` requests for `--inference-batch-wait-ms`
milliseconds, pads the states/actions/references, runs one model forward, and
returns per-request values. It supports the `return`, `win`, and `survival`
heads and preserves the effective action mask, action references, deck context,
and survival cleared-horizon weighting. `0` disables it (default). The path is
mathematically identical to the per-decision `q_*_values` calls up to normal
batched floating-point variation; tests compare all three heads and mixed
action counts against the sequential path.

On the laptop RTX 4070, 20-episode collection-only cap-5 A/B with 12 workers:

```text
per-decision forwards: 12.42s / 20 episodes
batched (wait 2ms):     9.85s
batched (wait 5ms):     9.51s
max observed batch:     12; mean batch 4.3
```

That is about a 20–23% collection speedup. A 10-episode run with training and
event targets was 51.7s -> 49.4s (about 4.5%), because target construction and
the Q update still dominate. Batched inference does not batch training forwards
or event-target scans. `summary.json` reports `batched_inference` request,
batch, mean/max batch, limit, and wait statistics. Use
`--inference-batch-size 64 --inference-batch-wait-ms 5` on a multi-worker run;
disable it when comparing strict sequential numerics.

### Multi-horizon survival Q (`survival_v1`)

`--q-survival-mode survival_v1` adds an eight-output `q_survival_head` whose
columns are `clear_ante_1` .. `clear_ante_8`. Each action is ranked by
`sum_k sigmoid(logit_k) * w_k`, where horizons already cleared at the decision
state are zeroed and the remaining `--survival-policy-weights` are normalized.
Selection, evaluation, live play, Watkins cuts, and event-target endpoint
selection all use this same scorer; `--q-survival-loss-weights` is the separate
per-horizon BCE weighting and is not used for ranking. Survival training
requires `--ante-cap 8`, `--train-q-head survival`, `--eval-q-head survival`,
`--q-win-target mc`, and zero legacy `--q-return-weight`, `--q-win-weight`, and
`--q-depth-weight`.

Event-TD reuses the existing scanner flags (`--win-td-event-kind`,
`--win-td-event-count`, `--win-td-event-max-steps`, `--win-td-event-cut-*`).
One trajectory scan produces all eight targets. Verified boss clears and
terminal wins are hard `1`; genuine losses hard `0`; truncation, missing
episodes, and scan bounds leave unresolved horizons masked. At a boundary or
Watkins cut, one online combined-policy argmax action supplies the whole target
vector from the target network. Short caps censor horizons above the cap, but
survival training requires cap 8.

Migrating a legacy Ante-5 Q-win checkpoint:

```sh
cd training
python -m jimbo_rl.online_q \
  --checkpoint ../datasets/runs/online_q_cap5_v3/best.pt \
  --q-survival-mode survival_v1 \
  --survival-init-source-ante 5 \
  --output-dir ../datasets/runs/online_q_survival \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --episodes 20000 --seed 800000 --ante-cap 8 \
  --episode-workers 4 --episode-timeout 600 --fixture-ratio 0 \
  --replay-capacity 400000 --replay-stratification per_hand \
  --batch-size 64 --gradient-steps 1 --train-every 2 --target-update 1000 \
  --gamma 0.995 --lr 1.5e-5 --encoder-lr 3e-6 --deck-lr 3e-5 \
  --freeze-trunk-episodes 0 --train-scope-after all \
  --epsilon-start 0.10 --epsilon-end 0.05 --epsilon-clock choice \
  --epsilon-decay-decisions 300000 --skip-min-ante 9 \
  --train-q-head survival --eval-q-head survival \
  --q-win-target mc --q-survival-target event-td \
  --q-return-weight 0 --q-win-weight 0 --q-depth-weight 0 \
  --q-survival-weight 1.0 \
  --survival-policy-weights 0.05,0.05,0.10,0.15,0.35,0.15,0.10,0.05 \
  --survival-loss-weights 1,1,1,1,1,1,1,1 \
  --win-td-event-kind boundary --win-td-event-count 1 \
  --win-td-event-max-steps 64 \
  --win-td-event-cut-nongreedy watkins \
  --win-td-episode-capacity 20000 \
  --win-td-episode-transition-capacity 800000 \
  --eval-seed-start 4000 --eval-seed-count 50 --eval-every 100 \
  --device cuda
```

Migration copies the source `q_win` row into all eight survival rows, keeps the
A5 row at parity, drops the incompatible optimizer state, and requires
`--survival-init-source-ante` because older checkpoints do not store their cap.
New checkpoints record `survival_mode`, source cap, policy/loss weights, target
mode, and migration status in `extra` and `summary.json`.

Training metrics include `q_survival_loss`, `q_survival_valid_count`,
`q_survival_skipped_update`, and per-ante
`q_survival_loss_ante_*`, `q_survival_target_mean_ante_*`,
`q_survival_prob_mean_ante_*`, and `q_survival_valid_count_ante_*`. Scanner
diagnostics are prefixed `q_survival_event_*` and include boundary/cut/bootstrap
counts, per-horizon success/loss/censored counts, candidate/endpoint work, and
missing-episode counts. `--q-head survival` works in `closed_loop` and
`live_loop`; when `--survival-policy-weights` is omitted those tools load the
weights stored in the checkpoint `extra`, falling back to the default vector.

#### Hybrid event-TD + observed-outcome MC

`--survival-mc-mix FLOAT` adds an opt-in auxiliary Monte Carlo survival loss
without changing the observation schema, action space, network, or survival
selection rule. It defaults to `None`: use the mix stored in the checkpoint
`extra`, where a checkpoint without the field means `0.0`. A value is finite in
`[0, 1]`. Nonzero mixes require a `survival_v1` checkpoint and the existing
`--q-survival-target event-td` path, and are rejected on legacy models.
Resuming preserves the objective: an explicit value that differs from the
stored mix raises `OnlineQError` before training starts. To change objectives,
start a new branch with `--checkpoint` (fresh optimizer). The mix is stored in
`checkpoint.pt`/`best.pt` `extra`, `summary.json`, the `run_start` event, and
the `QLearner`.

`mix=0.0` is exactly the existing event-TD objective: no MC targets are built
and no MC loss is computed. `mix=1.0` is a pure-MC endpoint for diagnostics; it
skips `compute_survival_targets` entirely and needs no TD targets. Intermediate
values (the first experiment uses `0.2`, leaving `0.8` on event-TD) run the
existing TD scanner plus a CPU-only MC target builder, then combine
`(1 - mix) * L_td + mix * L_mc`. If one component has no valid weighted label,
the other is used alone and the remaining coefficient is renormalized to one.
If neither has labels, the survival update is skipped. The overall
`--q-survival-weight` is applied once after the mix.

MC labels come from the episode's last validated transition, using
`cleared_through_after` and `outcome_kind` rather than `final_ante` (which is
`None` on truncation and can lag a displayed ante). A sampled row masks horizons
already cleared at its starting state. Verified clears are `1`. A genuine loss
labels unresolved horizons up to the configured cap `0`; truncation and
unfinished metadata retain verified successes and mask unknown horizons, with
no fabricated negatives. A successful shorter-cap episode censors horizons
above the cap. Missing or evicted episode references and malformed metadata mask
the row and are counted.

MC loss is **episode-balanced**, not row-weighted: for each episode `e` and
horizon `k`, the pair weight is `alpha[k] / n[e,k]`, where `n[e,k]` is the
number of sampled rows with a valid MC label at that pair. Each
episode-horizon pair therefore receives equal total weight regardless of
episode length or replay multiplicity; a single-episode batch with uniform
per-horizon support matches row weighting. A valid MC row without an episode ID
is masked and counted instead of silently falling back to row weighting.
`positive_class_weight` is not applied to MC, and Watkins correction remains on
event-TD only.

Metrics include `q_survival_td_loss`, `q_survival_mc_loss`,
`q_survival_loss` (combined before the overall weight; identical to the TD loss
at `mix=0`), `q_survival_mc_mix`, `q_survival_mc_mix_effective`,
`q_survival_mc_valid_count`, `q_survival_mc_weight_sum`,
`q_survival_mc_fallback_batches`, `q_survival_td_mc_abs_diff`, and per-ante MC
loss/probability means. The MC target builder reports `q_survival_mc_build_ms`,
`q_survival_mc_missing_episode`, `q_survival_mc_malformed`,
`q_survival_mc_episode_horizons`, `q_survival_mc_episode_rows`,
`q_survival_mc_valid_fraction`, and per-ante valid/positive/negative/target-mean
counts. `q_survival_mc_valid_fraction` is unique valid episode-horizon pairs
over eligible pairs (`horizon > cleared_through_before` at the sampled row), not
replay-row duplicates.

MC adds no model forward pass: it reuses the chosen-action survival logits from
the existing training forward and performs only CPU-side target construction.
A controlled 64-sample synthetic update measured 15.6 ms at mix 0 and 17.2 ms at
mix 0.2 (about 10%); the MC target builder itself is ~0.03 ms. The extra cost is
the MC BCE plus per-horizon metric reduction. Two-episode cap-8 smokes with the
same 104 decisions/updates measured 7.52s at mix 0 and 7.27s at mix 0.2, so the
real run overhead is within noise. Note that MC is an auxiliary
historical-behavior estimate, not an off-policy corrected or counterfactual
action-ranking signal. Because the same episode
outcome supervises many chosen actions, the model can reduce MC BCE without
improving rankings or gameplay. Keep the mix small, track TD/MC
action-ranking diagnostics and actual clears, and revert if only the auxiliary
loss improves.

First-experiment settings (see the roadmap for the full protocol): source is
the current best compatible cap-8 `survival_v1` checkpoint; budget 10,000
episodes with reviews at 1k/2k/5k; `--ante-cap 8`; MC mix `0.20` (TD `0.80`);
policy weights `0.05,0.05,0.10,0.15,0.35,0.15,0.10,0.05`; horizon loss weights
`1,1,1,1,1,1,1,1`; event kind/count/max `boundary / 1 / 64`; Watkins enabled
with the existing tolerance; network, AMP, and the four-stratum replay
unchanged. The documented lower update-to-data ratio
(`--train-every 8`) is a throughput-oriented follow-up, not an MC correctness
requirement; use `--train-every 2` for a strictly isolated MC test. Evaluate on
fixed seeds and compare actual survival/final-ante distributions, not BCE alone.

Run-money metrics are written per episode as `final_money` and `money_spent`
(shop purchases/rerolls/pack costs), with summary means `mean_final_money`,
`mean_money_spent`, `mean_money_at_clear`, `mean_money_at_death`,
`mean_money_spent_clear`, and `mean_money_spent_death`. Joker churn is logged as
`joker_buys`, `joker_sells`, `same_shop_joker_roundtrips`, and
`same_shop_joker_roundtrip_rate`: a round trip is a Joker bought and later sold
during the same shop visit (pack opening stays part of that visit). Hidden
Jokers are counted as sales but are not matched by identity.

### Token schema 2: larger caps and consumable compression

Token schema is checkpoint-scoped. Legacy vocabs loaded without a
`token_schema_version` keep schema 1 and the old caps/feature normalization.
Schema 2 uses:

```text
GLOBAL 1, JOKER 16, CARD 64, CONSUMABLE 32,
SHOP 24, VOUCHER 32, TAG 8, PACK 12
```

Schema 2 groups consumables by public `(key, kind)` into one token with a
stack-count feature and a negative-count fraction. This keeps Perkeo-style
negative duplicates from exhausting the token budget while preserving the
public item identity. Normal and negative copies share a group; inventory
indices for `SellConsumable` / `UseConsumable` resolve to that group token.
`slot_norm` and `order_norm` are computed from the checkpoint's own caps/total,
so old checkpoints are behavior-compatible.

To upgrade an old checkpoint's tokenizer in a new run:

```text
--token-schema-version 2
```

Upgrading changes feature normalization and enables compression, so expect a
fine-tuning shift even though the model weights load. `--resume` cannot change
the checkpoint's token schema.

### Per-card deck context (`set_v1`)

Observation schema 4 adds `deck_cards`: the full public known deck (draw pile +
visible hand + discard, hidden cards excluded) as sorted, run-length encoded
`(rank, suit, enhancement, edition, seal, count)` entries. The model does not
put every card in the main entity sequence. It encodes unique signatures with
32 learned queries and count-weighted cross-attention, then appends the 32 deck
summary tokens **after** the action tokens. Action positions, action slicing,
`max_tokens`, action features, and action references are unchanged.

Legacy checkpoints load as `deck_context_mode="none"`. To migrate an unlinked
checkpoint to the new module for fine-tuning:

```text
--deck-context-mode set_v1
```

Migration is not zero-output equivalent because the deck tokens participate in
attention immediately. Use a fresh optimizer and expect a transient output
shift. `--resume` preserves the stored mode and rejects an override.

For migration, use the `deck_heads` training scope or a dedicated deck learning
rate:

```text
--checkpoint old.pt --deck-context-mode set_v1 \
--train-scope-after deck_heads --deck-lr 1.5e-5
```

`deck_heads` trains the old action/Q heads plus the new deck encoder while
keeping the entity trunk frozen. `heads` still leaves deck parameters frozen;
`last_block` and `all` train deck parameters too. When
`--freeze-trunk-episodes` is positive and the checkpoint is `set_v1`, the freeze
period uses `deck_heads` automatically so the new deck module can adapt before
the last encoder block is unfrozen. Omit `--deck-lr` to keep the deck group on
`--encoder-lr`.

Online deck mode works with a fresh `jimbo-env` that emits observation schema 4.
Offline deck-mode training needs a corpus with per-card deck data:

```sh
cd training
python -m jimbo_rl.prepare_corpus \
  --data '../datasets/m3/<fresh-schema4-rollouts>/*.jsonl' \
  --output ../datasets/m3/deck_context_corpus \
  --require-deck-context \
  --seed 7 --workers 8 --progress

python -m jimbo_rl.train_entity \
  --data ../datasets/m3/deck_context_corpus \
  --deck-context-mode set_v1 \
  ...
```

Existing raw logs and prepared corpora are observation v2/v3 and contain only
aggregate `deck_composition`; they cannot be upgraded in place. They remain
usable in `none` mode, while `set_v1` rejects a version-0 corpus and a legacy
`jimbo-env` schema-3 decision with a clear error.

### Entity-linked action experiment

`--action-link-mode entity_v1` explicitly migrates an unlinked checkpoint: the
legacy weights load exactly, the new primary/secondary residual projections are
zero-initialized, and the linked architecture is stored in the new output
directory. Legacy checkpoints still load in `none` mode. Linked mode requires
the fresh online replay path and rejects unprepared offline Q corpora and probe
targets.

Reference indices address the unpadded public state-token sequence; `-1` is the
absent sentinel. The resolver uses only public observation slots and the raw
serialized action, never hidden identities, RNG state or future draws.

Matched control and linked commands (do not launch until reviewed):

```sh
cd training
# B: padding-fixed, unlinked control
python -m jimbo_rl.online_q \
  --checkpoint ../datasets/runs/online_q_cap3/best.pt \
  --action-link-mode none \
  --token-schema-version 2 \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --output-dir ../datasets/runs/online_q_cap3_wintd5_control \
  --episodes 5000 --seed 100000 --ante-cap 3 \
  --episode-workers 4 --episode-timeout 600 --fixture-ratio 0 \
  --replay-capacity 200000 --shop-replay-fraction 0.5 --warmup 8000 \
  --batch-size 64 --gradient-steps 1 --train-every 2 \
  --target-update 1000 --gamma 0.995 \
  --lr 1.5e-5 --encoder-lr 5e-6 \
  --freeze-trunk-episodes 0 --train-scope-after last_block \
  --epsilon-start 0.10 --epsilon-end 0.05 \
  --epsilon-decay-decisions 200000 \
  --skip-min-ante 9 --shop-explore 0 --blind-explore 0 --count-bonus 0 \
  --train-q-head win --eval-q-head win --hint-mode off \
  --q-win-target win-td --win-td-steps 5 \
  --win-td-episode-capacity 10000 \
  --win-td-episode-transition-capacity 400000 \
  --q-win-weight 1 --q-return-weight 0 --q-depth-weight 0 \
  --positive-class-weight 1 --win-replay-extra 0 \
  --ante-reward 0 --blind-reward 0 --money-reward 0 \
  --score-reward 0 --win-reward 1 \
  --eval-seed-start 4000 --eval-seed-count 50 --eval-every 100 \
  --eval-workers 4 --device cuda

# C: same, with explicit entity links
python -m jimbo_rl.online_q \
  --checkpoint ../datasets/runs/online_q_cap3/best.pt \
  --action-link-mode entity_v1 \
  --token-schema-version 2 \
  --config ../datasets/m3/bench.yaml \
  --env-bin ../target/release/jimbo-env \
  --output-dir ../datasets/runs/online_q_cap3_wintd5_entitylink \
  --episodes 5000 --seed 100000 --ante-cap 3 \
  --episode-workers 4 --episode-timeout 600 --fixture-ratio 0 \
  --replay-capacity 200000 --shop-replay-fraction 0.5 --warmup 8000 \
  --batch-size 64 --gradient-steps 1 --train-every 2 \
  --target-update 1000 --gamma 0.995 \
  --lr 1.5e-5 --encoder-lr 5e-6 \
  --freeze-trunk-episodes 0 --train-scope-after last_block \
  --epsilon-start 0.10 --epsilon-end 0.05 \
  --epsilon-decay-decisions 200000 \
  --skip-min-ante 9 --shop-explore 0 --blind-explore 0 --count-bonus 0 \
  --train-q-head win --eval-q-head win --hint-mode off \
  --q-win-target win-td --win-td-steps 5 \
  --win-td-episode-capacity 10000 \
  --win-td-episode-transition-capacity 400000 \
  --q-win-weight 1 --q-return-weight 0 --q-depth-weight 0 \
  --positive-class-weight 1 --win-replay-extra 0 \
  --ante-reward 0 --blind-reward 0 --money-reward 0 \
  --score-reward 0 --win-reward 1 \
  --eval-seed-start 4000 --eval-seed-count 50 --eval-every 100 \
  --eval-workers 4 --device cuda
```

`metrics.jsonl` adds `action_refs_total`, `action_refs_unresolved`,
`secondary_refs_total`, `secondary_refs_unresolved`, and linked-mode
`q_win_link_action_{primary,secondary}_proj_{grad,weight}_norm`. The linked
smoke shows zero unresolved refs, zero missing episodes, and nonzero link
weight/gradient movement. Detailed per-sale Joker telemetry is a separate
diagnostic addition.

## Live serving

`jimbo_rl.live_loop` serves a Q or value checkpoint against a live
BalatroBot game. It spawns `jimbo-live --policy external`, answers every macro
decision including blind decisions, and never starts or restores a run.
`ContinueBlind` lets Rust Micro play one hand/discard before the next prompt;
sales and consumable uses keep the blind open.

```sh
cd training
python -m jimbo_rl.live_loop \
  --policy q \
  --q-head return \
  --checkpoint ../datasets/runs/online_q_return_v2/best.pt \
  --host 127.0.0.1 --port 12346 --device cuda

python -m jimbo_rl.live_loop \
  --policy value \
  --checkpoint ../datasets/runs/value_rl_t5_5k/best.pt \
  --host 127.0.0.1 --port 12346 --device cuda
```

Live selection now applies the trainer's effective skip mask to both Q and
value policies. `--skip-min-ante N` masks `skip_blind` below ante `N`; omit it
to use the checkpoint's training `skip_min_ante` when present, otherwise `0`.
This prevents a model trained with `--skip-min-ante 9` from skipping live.
The same fallback keeps the skip action when it is the only legal action.

Value serving uses the bridge's speculative probe support: the bridge clones
live states, applies each legal action, advances Micro, and returns next-state
observations for `V_win`/`V_depth` scoring. `--checkpoint` must be an
entity-transformer value/Q checkpoint. Build the bridge from the repository
root before serving:

```sh
cargo build --release --bin jimbo_live
```

For the Rust T5 teacher, run the bridge directly instead:

```sh
target/release/jimbo_live --policy t5 --host 127.0.0.1 --port 12346
```

## Tests and static checks

```sh
cd training
python3 -m py_compile jimbo_rl/*.py tests/*.py
python3 -m unittest discover -s tests -v
# or, in a dev environment:
pytest -q
```

The stdlib tests cover JSONL validation, hidden-leak rejection, run grouping,
terminal verification, depth clamping, masked step-capped/incomplete runs,
deterministic run-level splitting, manifest coverage, finite/clamped features,
dict-order independence, unknown buckets, hidden card/Joker masking, v2
Micro-context validation and phase gating, action-feature encoding, and Q-target
construction. The PyTorch tests cover the entity tokenizer/transformer,
value+Q loss and masking, value/Q metrics and calibration, checkpoints,
`test_train_entity.py` training/evaluation paths, and closed-loop action
selection. `test_closed_loop.py` covers aggregate metrics, the `jimbo-env` line
protocol with a fake process, blind-stage sale/`ContinueBlind` decisions,
entity value lookahead via probes, direct entity Q scoring and selection,
explicit-checkpoint requirements, and the probe-free Q round trip.
`test_online_rl.py` and `test_live_loop.py` cover the online-RL and
live-serving paths.

## Compatibility and limitations

- Transition schema v5 is accepted; observation schema v2 and v3 are accepted.
  Other versions are rejected with a line-numbered error. Terminal records
  carry the game-relative `won_game` and its `ante_cap`. A `blind` step may
  carry non-empty `legal_actions` containing `SellJoker`, `SellConsumable`,
  `UseConsumable`, and/or the final `ContinueBlind` control. `ContinueBlind`
  runs exactly one Micro play/discard; a sale or consumable use keeps the blind
  open and prompts Macro again. Other blind macro actions are rejected.
  Observation v2 records
  have no `micro_context`/setup fields, so their `micro` feature block is zero
  and they default to a Red/White setup.
- Depth targets cover terminal antes 1..38, so early losses keep their exact
  ante instead of collapsing onto ante 7; `depth_label_exact` records the rare
  clamped cases (antes outside 1..38).
- Joker/consumable identity is a bounded hash bucket, not a full one-hot over
  every modded Joker. Slot overflow is summarized by counts, not individual
  entities.
- `shop` and `open_pack` use fixed slot budgets; overflow is counted but its
  per-offer details are not encoded.
- Win labels are sparse and run-level. Calibration on very small datasets will
  be noisy.
- The pilot is a smoke-test set: 23 runs, 2 wins, and a small number of
  search-scored Q states. Real training needs many more searched runs,
  including wins and ante-8 Boss losses, plus val/test splits that contain
  search-scored records.
- Q targets use search rollouts from the baseline policy. The model can only
  learn actions the baseline search actually evaluated.
- Entity checkpoints are not interchangeable with the retired MLP checkpoints;
  old MLP checkpoints are rejected by the entity loader.

## Next

- Generate a larger reproducible dataset with `--micro-fast` and
  game-relative search stats, with several winning runs.
- Add hard-decision search pruning/batching so full searched runs are cheaper.
- Belief encoder for the known hidden-Joker multiset.
- Calibration fitting, cross-validation, and more Q-ranking metrics.
- Distributional/ensemble value heads and online RL against the Q interface.
