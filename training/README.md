# Supervised value/policy pipeline

This directory trains a small, fully supervised value and pointer-policy model
from macro transition logs. It predicts:

- **`V_win`** - one logit for the probability that the run wins the real game.
- **`V_depth`** - a 38-way distribution over terminal antes **1..38**, plus a
  differentiable expected ante `sum(p(ante) * ante)`.
- **policy logits** - one score per evaluated legal action at the state,
  distilled from the soft targets in `search.stats`, plus behavior-cloning
  targets for blind Micro intents and blind consumable choices.

The value heads and the policy scorer share one MLP trunk. The policy branch
encodes each action (kind, slot, blind, target indices, and the optional
`BlindIntent` parameter block) and scores it conditional on the state, so it
handles variable legal-action lists, targeted packs/Tarots, and blind intent
pseudo-actions without a fixed action vocabulary.

Training is implemented and smoke-tested. The committed pilot is still a
smoke-test set, not a large-scale training set; real policy training needs more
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

# optional ONNX export support
uv pip install -e ".[dev,onnx]"
```

Nix users can get a shell with Python and uv, then run the same commands:

```sh
nix shell nixpkgs#python311 nixpkgs#uv
```

`torch`, `numpy`, and `pytest` are declared in `pyproject.toml`; `onnx` is an
optional extra.

## Data generation

Transitions are JSONL from `bench --mode run --log-transitions`, schema
`jimbo.macro.transition` **v3/v4/v5** (v4 adds optional search-target metadata;
v5 adds terminal-only, game-relative win labels and allows a `blind` step to
carry `UseConsumable` legal actions), embedding observation schema
`jimbo.macro.observation` **v1 or v2**. Observation v2 adds a phase-gated
`micro_context` block with the Micro planner's survival estimates; v1 records
load with an empty context.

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
`target/`, so `cargo clean` does not delete them. The pilot set from search
bootstrap lives in `datasets/pilot/`.

`--micro-fast` is the preferred profile for reproducible observation features:
it uses the fixed two-world deterministic Micro profile (`worlds=2`,
`recursive_depth=0`, no wall-clock budgets), so the generated `micro_context`
does not depend on machine speed or load. `--quick` instead sets wall-clock
search budgets, so its results vary across processes and machines; use it for
throwaway campaigns, not training data. Search rollouts already use the same
fixed profile under `--search-fast`. The committed sample at
`tests/fixtures/transitions_v3_sample.jsonl` is small (4 records,
one run) and is used by the stdlib tests.

## Dataset validation and manifests

Before training on a corpus, validate it and write a provenance manifest:

```sh
nix-shell --run 'cd training && python3 -m jimbo_rl.validate \
  --data "../datasets/m3/win_t3/*.jsonl" \
  --manifest "../datasets/m3/win_t3/manifest.json" \
  --log-dir "../datasets/m3/win_t3" \
  --policy teacher3 \
  --role winning-corpus'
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
- `--include-step-cap` and `--include-incomplete` keep those runs with masked
  win/depth targets. Masked samples contribute to neither loss.
- Splits are by `run_id`, never by record, so a run cannot leak across
  train/val/test.
- `exploratory` is preserved on every sample. Off-policy weighting is applied
  only through the sampler; positive-class weighting is the BCE `pos_weight`.
- `next_observation` is not a separate sample unless
  `--include-next-observation` is passed.

## Feature schema (`FEATURE_VERSION = 3`)

`jimbo_rl/features.py` emits **`FEATURE_DIM = 2554`** finite floats clamped to
`[-10, 10]`. The layout is data independent and built from stable vocabularies;
unknown categorical values use an explicit `unknown` bucket. `FEATURE_NAMES`
contains one name per dimension and `FEATURE_SLICES` maps each top-level block
to its `slice`.

| Block | Dim | Contents |
|---|---:|---|
| `setup` | 23 | 15 deck one-hots + 8 stake one-hots (observation v3; v1/v2 default Red/White) |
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

The manifest is exported through `FEATURE_MANIFEST` and written to
`feature_manifest.json` in the output directory.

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

### Action features and policy targets

`jimbo_rl/policy.py` turns one legal action or blind intent into a **50-float**
feature vector (`ACTION_FEATURE_VERSION = 2`): 16 action-kind one-hots
(including the Python-only `BlindIntent` pseudo-action), `has_slot`/`slot_norm`,
`has_blind` plus four blind one-hots, `target_count / 8`, eight target slots with
`present` and `index / 8`, and a fixed 10-float intent block (`has_intent`, the
Clear/Farm/Dig/Setup one-hots, `play_count / 8`, `discard_count / 8`,
`risk_floor`, `max_discards / 8`, and `max_hands / 8`). Card identities and
hidden information are never read.

For records with `search.stats`, the soft policy target is:

```text
utility_i = mean_final_ante_i + win_weight * game_win_rate_i
p_i       = softmax(utility_i / temperature)
```

`game_win_rate` is the real ante-8 win, not the configured cap. Newer search
summaries carry it directly; older summaries derive it from `final_antes` and
`ante_cap`, using the cap-relative `wins` at cap 8 so an ante-8 Boss loss is
not mistaken for a win. Defaults are `temperature=0.7`, `win_weight=2.0`,
`min_trials=2`, and `min_signal=1.0`; states where the best and median
utilities differ by less than `min_signal` are skipped as uninformative.

Records without search stats contribute value loss only, except blind records
with a logged decision. A blind Micro step with `micro.intent` is a one-hot
behavior target over a fixed candidate set: Clear, `Farm {risk_floor: 0.8}`,
a feasible `Dig` (`max_discards = min(2, discards_left)`,
`max_hands = min(2, hands_left)`), both one-card `Setup` shapes, and the logged
intent appended if it is not already present. A blind macro consumable step is
a one-hot target over its logged `legal_actions` at `chosen_action_index`.
Behavior targets ignore `min_signal`/`min_trials`, which stay search-only.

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

```sh
cd training
python -m jimbo_rl.train \
  --data 'datasets/transitions/*.jsonl' \
  --val-fraction 0.1 \
  --test-fraction 0.1 \
  --seed 0 \
  --epochs 30 \
  --batch-size 256 \
  --lr 1e-3 \
  --hidden-sizes 256 256 \
  --dropout 0.1 \
  --positive-class-weight 2.0 \
  --exploratory-weight 0.5 \
  --policy-weight 0.5 \
  --policy-temperature 0.7 \
  --policy-win-weight 2.0 \
  --policy-min-signal 1.0 \
  --policy-min-trials 2 \
  --q-loss-weight 0.5 \
  --device auto \
  --output-dir runs/value_batch31
```

Set `--policy-weight 0` for a value-only run. Records without a search summary
or blind behavior target still train the value heads but are masked out of the
policy loss. Blind intent and blind consumable records are included in the
policy loss.

Q heads are trained separately from the policy head on the same search stats,
which are counterfactual. Every search-evaluated action contributes a
game-relative win target and a normalized 38-bin terminal-ante distribution;
behavior-only records are masked out of the Q loss. `--q-loss-weight 0`
disables Q training while keeping the Q heads in the model config.

Outputs in `runs/value_batch31/`:

- `checkpoint.pt` - final epoch: model, optimizer, config, feature version,
  label mapping, split, metrics.
- `best.pt` - best total validation loss (value-selected checkpoint).
- `best_policy.pt` - policy-selected checkpoint, written when validation policy
  ranking improves (see below).
- `best_q.pt` - Q-selected checkpoint, written when validation Q ranking
  improves (see below).
- `config.json`, `label_mapping.json`, `feature_manifest.json`,
  `metrics_history.json`.

`best_policy.pt` uses a separate policy-aware validation score, so it can be a
different epoch from `best.pt`:

- Only epochs with `val.policy.count > 0` and a finite `top1_search` are
  eligible.
- The primary score is the highest `top1_search` (agreement with the search
  choice).
- Ties break on the lowest `mean_regret`, then on the earliest epoch.
- Non-finite metric values never win; a missing or non-finite `mean_regret` is
  treated as the worst regret for tie-breaking.

The selected epoch and its policy metrics are recorded as `best_policy` in
`config.json`, the final `metrics_history.json` entry, the final result, and
`checkpoint.pt`. `best.pt` remains the best total-validation-loss checkpoint;
neither file replaces the other.

`best_q.pt` uses the analogous Q-aware validation score for Q inference:

- Only epochs with `val.q.count > 0` and a finite `top1` are eligible.
- The primary score is the highest Q top-1.
- Ties break on the lowest Q `mean_regret`, then on the earliest epoch.
- The selected epoch and its Q metrics are recorded as `best_q` next to
  `best_policy`.

Metrics include win AUROC, accuracy, Brier, ECE, and mean probability; depth
expected MAE, NLL, argmax accuracy, and a per-ante table; policy top-1
agreement with the search choice, top-1 best/NDCG@1, mean utility regret, and
the number of policy-scored states; and Q top-1 against the target best action
(max `q_win`, then expected depth), mean Q win-rate regret, and the number of
Q-scored actions.

Useful flags:

- `--include-step-cap`, `--include-incomplete` - keep masked runs.
- `--drop-exploratory` - exclude off-policy records instead of weighting.
- `--include-next-observation` - expand post-action observations.
- `--policy-weight`, `--policy-temperature`, `--policy-win-weight`,
  `--policy-min-signal`, `--policy-min-trials` - tune the soft policy target
  and its loss.
- `--q-loss-weight` - tune the per-action Q win+depth loss (0 disables Q
  training while the heads stay in the checkpoint config).
- `--resume runs/value_batch31/checkpoint.pt` - continue training.
- `--deterministic` - cuDNN deterministic mode.

## Evaluation

```sh
cd training
python -m jimbo_rl.evaluate \
  --checkpoint runs/value_batch31/best.pt \
  --data 'datasets/transitions/*.jsonl' \
  --split test
```

Evaluation uses the checkpoint's stored run-level split by default, so a run
cannot move between partitions. `--split train|val|test|all` selects the
partition; `--json metrics.json` also writes the full report. Policy metrics
are computed on whichever split contains search-scored records; a split with
none reports `count=0`. Pass `--checkpoint runs/value_batch31/best_policy.pt`
to evaluate the policy-selected epoch instead of the value-selected `best.pt`.

## Closed-loop evaluation

`jimbo-env` owns a full run, including every blind stage, and prints one
compact JSON object per line. The Python evaluator only chooses non-blind macro
actions; no blind actions are sent by Python. Build the binary once from the
repository root:

```sh
cargo build --release --bin jimbo-env
```

Then run the heuristic baseline, the trained pointer policy, one-step value
lookahead, and Q lookahead from `training/`:

```sh
cd training

# Heuristic Macro/Micro baseline; no checkpoint is loaded.
python -m jimbo_rl.closed_loop \
  --policy heuristic \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/stage3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --output runs/closed_loop_heuristic.json

# Trained policy; greedy action choice.
python -m jimbo_rl.closed_loop \
  --policy model \
  --checkpoint datasets/runs/stage3_best_policy.pt \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/stage3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --device cpu \
  --temperature 0.0 \
  --output runs/closed_loop_model.json

# One-step value lookahead with V_win/V_depth.
python -m jimbo_rl.closed_loop \
  --policy value \
  --checkpoint datasets/runs/stage3_policy_bc3/best.pt \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/stage3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --device cpu \
  --risk-epsilon 0.05 \
  --output runs/closed_loop_value.json

# Direct per-action Q scoring; no probes are sent.
python -m jimbo_rl.closed_loop \
  --policy q \
  --checkpoint datasets/runs/stage3_q/best.pt \
  --seeds 1 2 3 4 5 \
  --ante-cap 8 \
  --config datasets/stage3/bench.yaml \
  --env-bin target/release/jimbo-env \
  --device cpu \
  --risk-epsilon 0.05 \
  --output runs/closed_loop_q.json
```

Relative input paths are resolved against the current directory first and the
repository root second, so the commands above work from either `training/` or
the repository root. `--output` stays relative to the current directory.

The model is loaded once (model config and weights from the checkpoint), kept
in eval mode, and scores the env's legal macro actions with the pointer policy
head. `--temperature 0.0` is greedy argmax; a positive value samples
`softmax(logits / temperature)`. The checkpoint must contain policy-head
weights; checkpoints without them are rejected instead of running a randomly
initialized policy.

Value mode uses the same shared encoder and checkpoint format but never reads
the policy head. At each external decision it sends
`{"probe":[...legal action positions...]}` and reads one `probes` response, then
sends the chosen `{"action_index":N}`. Each probe is scored as follows:

- terminal: `win`/`lose` score `p_win = 1.0`/`0.0` with depth `final_ante`;
  `step_cap` is a harness stop, not a game win, so it scores `p_win = 0.0`.
- non-terminal: the next observation is encoded and passed through
  `model.encode` and `model.value_heads`; `p_win = sigmoid(win_logit)` and
  `expected_ante = sum(p(ante) * ante)` from the depth logits.

Selection takes the highest `p_win`. Candidates within `--risk-epsilon`
(default `0.05`) of that best win probability may trade the difference for a
higher `expected_ante`; exact score ties choose the lower action index. This is
one-step lookahead, not a search or rollout policy.

`--policy value` defaults `--checkpoint` to
`datasets/runs/stage3_policy_bc3/best.pt` (the best-validation checkpoint from
the Stage 3 behavior-cloning run). Pass `--checkpoint PATH` to evaluate another
value-head checkpoint; checkpoints without value heads are rejected. The
policy head is not required or used in value mode. `--temperature` is ignored
(non-zero values print a note), and `--verbose` logs the stage, chosen action,
and every probe's `p_win`/`expected_ante` to stderr.

Q mode also uses the shared encoder and checkpoint format, but scores every
legal action of the decision directly with the Q heads and sends
`{"action_index":N}` immediately; it never requests a probe. For each legal
action:

- `p_win = sigmoid(q_win_logit)`;
- `expected_ante = sum(softmax(q_depth_logits) * ante)` over terminal antes
  1..38 (`DEPTH_MIN_ANTE`..`DEPTH_MAX_ANTE`).

Selection takes the highest `p_win`. Candidates within `--risk-epsilon`
(default `0.05`) of that best win probability may trade the difference for a
higher `expected_ante`; exact score ties choose the lower action index. Q
targets are game-relative `Q_win` and the terminal-ante distribution, so the
checkpoint must carry `q_encoder`/`q_win_head`/`q_depth_head` weights;
checkpoints without them are rejected instead of scoring random Q values.

`--policy q` defaults `--checkpoint` to `datasets/runs/stage3_q/best.pt`, which
must exist: train a Q-enabled run (`--q-loss-weight` above zero) and point at
its checkpoint, or pass `--checkpoint PATH`. `--temperature` is ignored
(non-zero values print a note), the policy head is not required, and
`--verbose` logs the stage, chosen action key, and every legal action's Q
`p_win`/`expected_ante` to stderr.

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
`--torch-threads`. Run heuristic, model, value, and q as separate invocations
and compare their JSON reports.

## Optional ONNX export

```sh
cd training
uv pip install -e ".[onnx]"
python -m jimbo_rl.export_onnx \
  --checkpoint runs/value_batch31/best.pt \
  --out runs/value_batch31/value_net.onnx
```

The graph exposes `win_logit: [batch]` and `depth_logits: [batch, 38]`.
The pointer policy head is not exported yet.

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
Micro-context validation and phase gating, action-feature encoding, and soft
policy-target construction. The PyTorch tests cover the shared-trunk pointer
scorer, masked policy loss, ranking metrics, and value-only compatibility.
`test_closed_loop.py` covers greedy and temperature action selection, aggregate
metrics, the `jimbo-env` line protocol with a fake process, and value
lookahead selection, terminal scoring, and the probe request/response round
trip. It also covers Q scoring (`sigmoid` and expected depth, legal-position
masking), Q selection, Q checkpoint rejection when Q heads are absent, and a
probe-free Q action round trip.

## Compatibility and limitations

- Transition schema v3, v4, and v5 are accepted; observation schema v1 and v2
  are accepted. Other versions are rejected with a line-numbered error. v5
  terminal records carry the game-relative `won_game` and its `ante_cap`;
  earlier records keep deserializing with those fields absent. v5 also permits
  non-empty `legal_actions` at `blind`, but every entry must be a
  `UseConsumable` action (Macro may spend an in-hand Tarot/Spectral before
  Micro acts); other blind macro actions are rejected. Observation v1
  records have no `micro_context`, so their `micro` feature block is zero.
- Depth targets cover terminal antes 1..38, so early losses keep their exact
  ante instead of collapsing onto ante 7; `depth_label_exact` records the rare
  clamped cases (antes outside 1..38). A future batch may still add a separate
  "lost before the first win" outcome or a survival head.
- Joker/consumable identity is a bounded hash bucket, not a full one-hot over
  every modded Joker. Slot overflow is summarized by counts, not individual
  entities.
- `shop` and `open_pack` use fixed slot budgets; overflow is counted but its
  per-offer details are not encoded.
- Win labels are sparse and run-level. Calibration on very small datasets will
  be noisy.
- The pilot is a smoke-test set: 23 runs, 2 wins, and 42 valid policy states.
  Real policy training needs many more searched runs, including wins and
  ante-8 Boss losses, plus val/test splits that contain search-scored records.
- Policy target utility uses search rollouts from the baseline policy. It can
  only distill actions the baseline search actually evaluated.

## Next

- Generate a larger reproducible dataset with `--micro-fast` and
  game-relative search stats, with several winning runs.
- Add hard-decision search pruning/batching so full searched runs are cheaper.
- Belief encoder for the known hidden-Joker multiset.
- Calibration fitting, cross-validation, and more policy-ranking metrics.
- Optional policy ONNX export and distributional/ensemble value heads.
