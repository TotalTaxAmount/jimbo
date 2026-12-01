"""Closed-loop evaluation of macro policies against ``jimbo-env``.

``jimbo-env`` owns the run loop and Micro. In ``external`` mode it blocks on
stdin once per non-blind macro decision and prints one compact JSON object per
stdout line. This module drives that protocol for two policies:

- ``heuristic``: spawn the binary with ``--policy heuristic`` and only collect
  the terminal result. No checkpoint or PyTorch model is loaded.
- ``model``: spawn the binary with ``--policy external`` and score every
  decision with a saved :class:`~jimbo_rl.model.ValueNet` pointer policy.

Blind stages never reach the external policy, so no blind actions are sent.

Run from ``training/``::

    python -m jimbo_rl.closed_loop --policy model --seeds 1 2 3 4 5

Relative input paths are resolved against the current directory first and the
repository root second, so the documented ``datasets/...`` and ``target/...``
paths work from either location.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .features import FEATURE_DIM, encode_observation
from .model import ValueNet, ValueNetConfig
from .policy import ACTION_FEATURE_DIM, encode_action
from .train import load_checkpoint, load_model_weights, resolve_device

REACH_THRESHOLDS: tuple[int, ...] = (8, 10, 15, 20, 30, 38)

DEFAULT_ENV_BIN = Path("target/release/jimbo-env")
DEFAULT_CONFIG = Path("datasets/stage3/bench.yaml")
DEFAULT_CHECKPOINT = Path("datasets/runs/stage3_best_policy.pt")

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

STDERR_TAIL_LIMIT = 4000


class ClosedLoopError(RuntimeError):
    """A configuration or model-loading error detectable before a run."""


class EpisodeFailure(RuntimeError):
    """One episode failed; other seeds may continue."""

    def __init__(self, message: str, *, stderr_tail: str = "") -> None:
        super().__init__(message)
        self.stderr_tail = stderr_tail


# --- action selection -------------------------------------------------------


def _logit_values(logits: Sequence[float] | torch.Tensor) -> list[float]:
    """Return finite Python floats from a 1-D tensor or float sequence."""

    if isinstance(logits, torch.Tensor):
        raw = logits.detach().cpu().tolist()
        values = raw if isinstance(raw, list) else [raw]
    else:
        values = list(logits)

    result: list[float] = []
    for value in values:
        if isinstance(value, torch.Tensor):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"logit is not a real number: {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("logits must be finite")
        result.append(number)
    if not result:
        raise ValueError("at least one logit is required")
    return result


def softmax_probabilities(
    logits: Sequence[float] | torch.Tensor,
    temperature: float = 1.0,
) -> list[float]:
    """Return ``softmax(logits / temperature)`` for a finite 1-D logit list."""

    values = _logit_values(logits)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be a positive finite number")

    scaled = [value / temperature for value in values]
    peak = max(scaled)
    if not math.isfinite(peak):
        # A temperature this small underflows the scaled logits. Return the
        # greedy limit instead of producing NaNs.
        best = max(range(len(values)), key=values.__getitem__)
        probabilities = [0.0] * len(values)
        probabilities[best] = 1.0
        return probabilities
    exponentials = [math.exp(value - peak) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def choose_action(
    logits: Sequence[float] | torch.Tensor,
    *,
    temperature: float = 0.0,
    rng: random.Random | None = None,
) -> int:
    """Greedy argmax at temperature 0, otherwise sample from softmax.

    Ties in greedy mode resolve to the lowest index. The caller passes only
    legal-action logits, so padding masks are not needed here.
    """

    values = _logit_values(logits)
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be a non-negative finite number")

    if temperature == 0.0:
        return max(range(len(values)), key=values.__getitem__)

    probabilities = softmax_probabilities(values, temperature)
    source = rng if rng is not None else random
    draw = source.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return index
    return len(probabilities) - 1


def _legal_actions(decision: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    legal = decision.get("legal_actions")
    if (
        not isinstance(legal, Sequence)
        or isinstance(legal, (str, bytes, bytearray))
        or not legal
    ):
        raise ClosedLoopError("decision has no legal actions")

    for position, entry in enumerate(legal):
        if not isinstance(entry, Mapping):
            raise ClosedLoopError(f"legal action {position} is not an object")
        declared = entry.get("index")
        if declared is not None and (
            isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared != position
        ):
            raise ClosedLoopError(
                f"legal action {position} declares index {declared!r}; "
                "responses are positional"
            )
    return legal


def _legal_positions(decision: Mapping[str, Any], count: int) -> list[int]:
    mask = decision.get("legal_mask")
    if mask is None:
        return list(range(count))
    if (
        not isinstance(mask, Sequence)
        or isinstance(mask, (str, bytes, bytearray))
        or len(mask) != count
    ):
        raise ClosedLoopError("legal_mask does not match legal_actions")

    positions: list[int] = []
    for position, value in enumerate(mask):
        if value not in (0, 1, True, False):
            raise ClosedLoopError(f"legal_mask[{position}] is not 0 or 1")
        if bool(value):
            positions.append(position)
    if not positions:
        raise ClosedLoopError("decision marks every action illegal")
    return positions


def _score_decision(
    model: ValueNet,
    decision: Mapping[str, Any],
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """Score one decision and return ``(logits, legal_positions)``."""

    legal = _legal_actions(decision)
    positions = _legal_positions(decision, len(legal))

    observation = decision.get("observation")
    if not isinstance(observation, Mapping):
        raise ClosedLoopError("decision observation is not an object")

    action_rows: list[tuple[float, ...]] = []
    for entry in legal:
        row = encode_action(entry)
        if len(row) != model.config.action_feature_dim:
            raise ClosedLoopError(
                f"action feature dim {len(row)} != "
                f"{model.config.action_feature_dim}"
            )
        action_rows.append(row)

    observation_values = encode_observation(observation)
    if len(observation_values) != model.config.input_dim:
        raise ClosedLoopError(
            f"observation feature dim {len(observation_values)} != "
            f"{model.config.input_dim}"
        )

    observation_features = torch.tensor(
        [observation_values], dtype=torch.float32, device=device
    )
    action_features = torch.tensor(
        [action_rows], dtype=torch.float32, device=device
    )
    legal_set = set(positions)
    mask_row = [
        1.0 if position in legal_set else 0.0
        for position in range(len(legal))
    ]
    mask = torch.tensor(
        [mask_row],
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        hidden = model.encode(observation_features)
        logits = model.score_actions(
            hidden, action_features, torch.ones_like(mask)
        )
    return logits.squeeze(0).detach().cpu().tolist(), positions


def model_action_index(
    model: ValueNet,
    decision: Mapping[str, Any],
    *,
    device: torch.device,
    temperature: float = 0.0,
    rng: random.Random | None = None,
) -> int:
    """Choose one positional legal-action index with the policy head."""

    logits, positions = _score_decision(model, decision, device)
    legal_logits = [logits[position] for position in positions]
    local_index = choose_action(
        legal_logits, temperature=temperature, rng=rng
    )
    return positions[local_index]


def load_policy_model(
    checkpoint_path: Path, device: torch.device
) -> ValueNet:
    """Load the pointer-policy checkpoint once for all seeds."""

    try:
        checkpoint = load_checkpoint(checkpoint_path, device=device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(
            f"load checkpoint {checkpoint_path}: {error}"
        ) from error

    raw_config = checkpoint.get("model_config")
    if not isinstance(raw_config, Mapping):
        raise ClosedLoopError(
            f"checkpoint {checkpoint_path} has no model_config mapping"
        )
    try:
        model_config = ValueNetConfig.from_dict(raw_config)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(f"invalid model_config: {error}") from error

    if model_config.input_dim != FEATURE_DIM:
        raise ClosedLoopError(
            f"checkpoint input_dim {model_config.input_dim} != "
            f"observation feature dim {FEATURE_DIM}"
        )
    if model_config.action_feature_dim != ACTION_FEATURE_DIM:
        raise ClosedLoopError(
            f"checkpoint action_feature_dim "
            f"{model_config.action_feature_dim} != "
            f"action feature dim {ACTION_FEATURE_DIM}"
        )

    model = ValueNet(model_config).to(device)
    state = checkpoint.get("model_state")
    if not isinstance(state, Mapping):
        raise ClosedLoopError(
            f"checkpoint {checkpoint_path} has no model_state mapping"
        )
    try:
        missing = load_model_weights(model, state)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise ClosedLoopError(f"load model weights: {error}") from error
    if missing:
        raise ClosedLoopError(
            "checkpoint has no policy-head weights; closed-loop action "
            f"selection would be random (missing: {', '.join(missing[:5])})"
        )

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


# --- process protocol -------------------------------------------------------


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    if process.poll() is None:
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.stdout is not None:
        try:
            process.stdout.close()
        except OSError:
            pass


def _reap_process(process: subprocess.Popen[str]) -> int | None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        return process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def _stderr_tail(stderr_file: Any, limit: int = STDERR_TAIL_LIMIT) -> str:
    try:
        stderr_file.flush()
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - limit))
        data = stderr_file.read()
        if isinstance(data, bytes):
            return data.decode("utf-8", errors="replace").strip()
        return str(data).strip()
    except (OSError, ValueError):
        return ""


def _start_seed(
    start: Mapping[str, Any],
    requested_seed: int | None,
) -> int:
    seed = start.get("seed", requested_seed)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise EpisodeFailure(f"start message has invalid seed {seed!r}")
    return seed


def _episode_from_messages(
    start: Mapping[str, Any],
    done: Mapping[str, Any],
    requested_seed: int | None,
) -> dict[str, Any]:
    seed = _start_seed(start, requested_seed)

    win = done.get("win")
    if not isinstance(win, bool):
        raise EpisodeFailure("done message has no boolean win")
    final_ante = done.get("final_ante")
    if (
        isinstance(final_ante, bool)
        or not isinstance(final_ante, int)
        or final_ante < 0
    ):
        raise EpisodeFailure(
            f"done message has invalid final_ante {final_ante!r}"
        )
    end_reason = done.get("end_reason")
    if end_reason not in ("win", "lose", "step_cap"):
        raise EpisodeFailure(
            f"done message has invalid end_reason {end_reason!r}"
        )
    steps = done.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise EpisodeFailure(f"done message has invalid steps {steps!r}")
    if win != (end_reason == "win"):
        raise EpisodeFailure(
            "done message win flag disagrees with end_reason"
        )

    return {
        "seed": seed,
        "win": win,
        "final_ante": final_ante,
        "end_reason": end_reason,
        "steps": steps,
    }


def _drive_episode(
    process: subprocess.Popen[str],
    *,
    select_action: Callable[[Mapping[str, Any]], int] | None,
    requested_seed: int | None,
) -> dict[str, Any]:
    if process.stdout is None:
        raise EpisodeFailure("jimbo-env stdout is not piped")

    start_message: Mapping[str, Any] | None = None
    done_message: Mapping[str, Any] | None = None
    error_message: str | None = None

    while True:
        line = process.stdout.readline()
        if line == "":
            break
        text = line.strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except json.JSONDecodeError as error:
            raise EpisodeFailure(
                f"malformed JSON from jimbo-env: {text[:200]!r}: {error}"
            ) from error
        if not isinstance(message, Mapping):
            raise EpisodeFailure(
                f"jimbo-env emitted a non-object message: {text[:200]!r}"
            )

        kind = message.get("type")
        if kind == "start":
            if start_message is not None:
                raise EpisodeFailure("jimbo-env emitted more than one start")
            start_message = message
        elif kind == "decision":
            if start_message is None:
                raise EpisodeFailure(
                    "jimbo-env emitted a decision before start"
                )
            if select_action is None:
                raise EpisodeFailure(
                    "jimbo-env asked for an external action while running "
                    "the heuristic policy"
                )
            if message.get("stage") == "blind":
                raise EpisodeFailure(
                    "jimbo-env asked for an external blind decision; "
                    "Micro must own blind stages"
                )
            legal = message.get("legal_actions")
            if (
                not isinstance(legal, Sequence)
                or isinstance(legal, (str, bytes, bytearray))
            ):
                raise EpisodeFailure("decision has no legal_actions list")
            try:
                index = select_action(message)
            except EpisodeFailure:
                raise
            except Exception as error:  # noqa: BLE001 - reported per episode
                raise EpisodeFailure(
                    f"policy failed at step {message.get('step')}: {error}"
                ) from error
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(legal)
            ):
                raise EpisodeFailure(
                    f"policy returned invalid action_index {index!r} "
                    f"for {len(legal)} legal action(s)"
                )
            if process.stdin is None:
                raise EpisodeFailure("jimbo-env stdin is not piped")
            try:
                process.stdin.write(
                    json.dumps({"action_index": index}) + "\n"
                )
                process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise EpisodeFailure(
                    f"write action to jimbo-env: {error}"
                ) from error
        elif kind == "done":
            if start_message is None:
                raise EpisodeFailure("jimbo-env emitted done before start")
            done_message = message
            break
        elif kind == "error":
            raw = message.get("message", "unknown error")
            error_message = raw if isinstance(raw, str) else str(raw)
            break
        else:
            raise EpisodeFailure(
                f"unknown protocol message type {kind!r}"
            )

    if error_message is not None:
        code = _reap_process(process)
        suffix = f" (exit code {code})" if code not in (0, None) else ""
        raise EpisodeFailure(f"jimbo-env error{suffix}: {error_message}")

    if done_message is None:
        code = _reap_process(process)
        raise EpisodeFailure(
            "jimbo-env ended without a done message "
            f"(exit code {code})"
        )

    code = _reap_process(process)
    if code != 0:
        raise EpisodeFailure(f"jimbo-env exited with status {code}")
    if start_message is None:
        raise EpisodeFailure("jimbo-env emitted no start message")
    return _episode_from_messages(start_message, done_message, requested_seed)


def run_episode(
    *,
    env_bin: Path,
    config: Path,
    seed: int | None,
    ante_cap: int,
    max_steps: int | None,
    fixture: Path | None,
    select_action: Callable[[Mapping[str, Any]], int] | None,
) -> dict[str, Any]:
    """Run one ``jimbo-env`` process and return its terminal metrics.

    ``select_action`` is ``None`` for ``--policy heuristic``. Otherwise the
    binary runs in external mode and the callback returns a positional legal
    action index for every non-blind decision.
    """

    command = [str(env_bin)]
    if fixture is not None:
        command.extend(["--fixture", str(fixture)])
    else:
        if seed is None:
            raise ClosedLoopError("a seed is required without --fixture")
        command.extend(["--seed", str(seed), "--ante-cap", str(ante_cap)])
    command.extend(["--config", str(config)])
    command.extend(
        ["--policy", "external" if select_action is not None else "heuristic"]
    )
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])

    stderr_text = ""
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    try:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise EpisodeFailure(
                f"failed to start {env_bin}: {error}"
            ) from error

        try:
            episode = _drive_episode(
                process,
                select_action=select_action,
                requested_seed=seed,
            )
        finally:
            _terminate_process(process)
            stderr_text = _stderr_tail(stderr_file)
        return episode
    except EpisodeFailure as error:
        if not error.stderr_tail:
            error.stderr_tail = stderr_text
        raise
    finally:
        stderr_file.close()


# --- metrics ----------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile over a non-empty sample."""

    if not values:
        raise ValueError("percentile needs at least one value")
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile q must be in [0, 100]")

    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def aggregate_episodes(
    episodes: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[int] = REACH_THRESHOLDS,
) -> dict[str, Any]:
    """Aggregate terminal metrics. Failed episodes are excluded by caller."""

    count = len(episodes)
    if count == 0:
        return {
            "episodes": 0,
            "wins": 0,
            "win_rate": None,
            "final_ante": {
                "mean": None,
                "median": None,
                "p90": None,
                "max": None,
            },
            "reach_probability": {
                str(threshold): None for threshold in thresholds
            },
            "mean_steps": None,
            "end_reasons": {},
        }

    wins = sum(1 for episode in episodes if bool(episode.get("win")))
    final_antes = [float(episode["final_ante"]) for episode in episodes]
    steps = [float(episode["steps"]) for episode in episodes]

    end_reasons: dict[str, int] = {}
    for episode in episodes:
        reason = str(episode.get("end_reason", "unknown"))
        end_reasons[reason] = end_reasons.get(reason, 0) + 1

    return {
        "episodes": count,
        "wins": wins,
        "win_rate": wins / count,
        "final_ante": {
            "mean": sum(final_antes) / count,
            "median": float(statistics.median(final_antes)),
            "p90": percentile(final_antes, 90.0),
            "max": max(final_antes),
        },
        "reach_probability": {
            str(threshold): (
                sum(1 for ante in final_antes if ante >= threshold) / count
            )
            for threshold in thresholds
        },
        "mean_steps": sum(steps) / count,
        "end_reasons": dict(sorted(end_reasons.items())),
    }


# --- CLI --------------------------------------------------------------------


def _seed_token(value: str) -> list[int]:
    """Parse one ``--seeds`` token, accepting ``1,2,3`` and ``0x`` seeds."""

    seeds: list[int] = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            raise argparse.ArgumentTypeError(
                f"empty seed in {value!r}"
            )
        try:
            seed = (
                int(text, 16)
                if text.lower().lstrip("+").startswith("0x")
                else int(text, 10)
            )
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"invalid seed {text!r}"
            ) from error
        if seed < 0:
            raise argparse.ArgumentTypeError("seeds must be non-negative")
        seeds.append(seed)
    return seeds


def _resolve_input_path(path: str | Path) -> Path:
    """Resolve repo-relative defaults from either the repo root or training/."""

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    direct = (Path.cwd() / candidate).resolve()
    if direct.exists():
        return direct
    fallback = (REPOSITORY_ROOT / candidate).resolve()
    if fallback.exists():
        return fallback
    return direct


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seed_count is not None and args.seeds is not None:
        raise ClosedLoopError(
            "--seeds cannot be combined with --seed-count"
        )
    if args.seeds is not None:
        if args.seed_start != 1:
            raise ClosedLoopError(
                "--seeds cannot be combined with --seed-start"
            )
        seeds = [seed for group in args.seeds for seed in group]
    elif args.seed_count is not None:
        if args.seed_count < 1:
            raise ClosedLoopError("--seed-count must be at least 1")
        seeds = list(
            range(args.seed_start, args.seed_start + args.seed_count)
        )
    else:
        seeds = [args.seed_start]
    if any(seed < 0 for seed in seeds):
        raise ClosedLoopError("seeds must be non-negative")
    return seeds


def _make_selector(
    model: ValueNet,
    device: torch.device,
    temperature: float,
    rng: random.Random,
) -> Callable[[Mapping[str, Any]], int]:
    def select_action(decision: Mapping[str, Any]) -> int:
        return model_action_index(
            model,
            decision,
            device=device,
            temperature=temperature,
            rng=rng,
        )

    return select_action


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=("heuristic", "model"),
        default="model",
        help="heuristic baseline or checkpoint policy (default: model)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="model checkpoint (ignored by --policy heuristic)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=_seed_token,
        default=None,
        metavar="SEED",
        help="seed(s); also accepts comma lists such as 1,2,3",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1,
        help="first seed when --seeds is absent (default: 1)",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=None,
        help="number of consecutive seeds from --seed-start",
    )
    parser.add_argument("--ante-cap", type=int, default=8)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--env-bin", type=Path, default=DEFAULT_ENV_BIN)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 is greedy; positive samples softmax(logits / temperature)",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="run one episode from a RunFixture and ignore seeds",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="write the JSON report here"
    )
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop after the first failed episode",
    )
    return parser


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _format_number(value: float | None, *, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _print_summary(report: Mapping[str, Any], output: Path | None) -> None:
    summary = report["summary"]
    print(f"policy: {report['policy']}")
    if report.get("checkpoint"):
        print(f"checkpoint: {report['checkpoint']}")
    print(
        f"episodes: {summary['episodes']}  "
        f"wins: {summary['wins']}  "
        f"win_rate: {_format_number(summary['win_rate'])}"
    )
    ante = summary["final_ante"]
    print(
        "final ante: "
        f"mean={_format_number(ante['mean'])} "
        f"median={_format_number(ante['median'])} "
        f"p90={_format_number(ante['p90'])} "
        f"max={_format_number(ante['max'])}"
    )
    reach = "  ".join(
        f"P(ante>={threshold})="
        f"{_format_number(probability)}"
        for threshold, probability in summary["reach_probability"].items()
    )
    print(f"reach: {reach}")
    print(f"mean steps: {_format_number(summary['mean_steps'])}")
    failures = report.get("failures", [])
    if failures:
        print(f"failures: {len(failures)}")
    if output is not None:
        print(f"report: {output}")


def _run(args: argparse.Namespace) -> int:
    if args.ante_cap < 1:
        raise ClosedLoopError("--ante-cap must be at least 1")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ClosedLoopError(
            "--temperature must be a non-negative finite number"
        )
    if args.max_steps is not None and args.max_steps < 0:
        raise ClosedLoopError("--max-steps must be non-negative")
    if args.torch_threads is not None:
        if args.torch_threads < 1:
            raise ClosedLoopError("--torch-threads must be at least 1")
        torch.set_num_threads(args.torch_threads)

    env_bin = _resolve_input_path(args.env_bin)
    if not env_bin.is_file() or not os.access(env_bin, os.X_OK):
        raise ClosedLoopError(
            f"jimbo-env not found or not executable: {env_bin}\n"
            "build it from the repository root with: "
            "cargo build --release --bin jimbo-env"
        )

    config = _resolve_input_path(args.config)
    if not config.is_file():
        raise ClosedLoopError(f"config not found: {config}")

    fixture: Path | None = None
    if args.fixture is not None:
        fixture = _resolve_input_path(args.fixture)
        if not fixture.is_file():
            raise ClosedLoopError(f"fixture not found: {fixture}")
        seeds: list[int] = []
    else:
        seeds = _resolve_seeds(args)

    device: torch.device | None = None
    model: ValueNet | None = None
    checkpoint: Path | None = None
    if args.policy == "model":
        checkpoint = _resolve_input_path(args.checkpoint)
        if not checkpoint.is_file():
            raise ClosedLoopError(f"checkpoint not found: {checkpoint}")
        try:
            device = resolve_device(args.device)
        except Exception as error:  # noqa: BLE001 - re-raised with context
            raise ClosedLoopError(str(error)) from error
        model = load_policy_model(checkpoint, device)
        print(
            f"loaded checkpoint: {checkpoint} (device={device})",
            file=sys.stderr,
        )

    runs: list[tuple[int | None, Path | None]]
    if fixture is not None:
        runs = [(None, fixture)]
    else:
        runs = [(seed, None) for seed in seeds]

    episodes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for seed, fixture_path in runs:
        select_action: Callable[[Mapping[str, Any]], int] | None = None
        if model is not None and device is not None:
            rng = random.Random(0 if seed is None else seed)
            select_action = _make_selector(
                model, device, args.temperature, rng
            )

        try:
            episode = run_episode(
                env_bin=env_bin,
                config=config,
                seed=seed,
                ante_cap=args.ante_cap,
                max_steps=args.max_steps,
                fixture=fixture_path,
                select_action=select_action,
            )
        except EpisodeFailure as error:
            failures.append(
                {
                    "seed": seed,
                    "error": str(error),
                    "stderr_tail": error.stderr_tail,
                }
            )
            label = (
                f"seed {seed}"
                if seed is not None
                else f"fixture {fixture_path}"
            )
            print(f"error ({label}): {error}", file=sys.stderr)
            if error.stderr_tail:
                print(error.stderr_tail, file=sys.stderr)
            if args.fail_fast:
                break
        else:
            episodes.append(episode)
            print(
                f"seed {episode['seed']}: "
                f"win={episode['win']} "
                f"final_ante={episode['final_ante']} "
                f"end_reason={episode['end_reason']} "
                f"steps={episode['steps']}",
                file=sys.stderr,
            )

    report = {
        "schema_version": 1,
        "policy": args.policy,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "env_bin": str(env_bin),
        "config": str(config),
        "ante_cap": args.ante_cap,
        "temperature": args.temperature,
        "max_steps": args.max_steps,
        "fixture": str(fixture) if fixture is not None else None,
        "seeds": list(seeds),
        "device": str(device) if device is not None else None,
        "torch_threads": args.torch_threads,
        "episodes": episodes,
        "failures": failures,
        "summary": aggregate_episodes(episodes),
    }

    if args.output is not None:
        try:
            _write_report(args.output, report)
        except OSError as error:
            raise ClosedLoopError(
                f"write report {args.output}: {error}"
            ) from error

    _print_summary(report, args.output)
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return _run(args)
    except ClosedLoopError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "REACH_THRESHOLDS",
    "ClosedLoopError",
    "EpisodeFailure",
    "aggregate_episodes",
    "build_arg_parser",
    "choose_action",
    "load_policy_model",
    "main",
    "model_action_index",
    "percentile",
    "run_episode",
    "softmax_probabilities",
]
