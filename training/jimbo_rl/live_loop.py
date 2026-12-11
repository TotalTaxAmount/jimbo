"""Serve a learned value or Q checkpoint against a live BalatroBot game.

``jimbo-live --policy external`` attaches to the already-running game and
blocks once per macro decision, including blind decisions. The Q policy scores
the decision's own legal actions with the scalar discounted ``q_return`` head,
the legacy ``q_win`` head, or the weighted multi-horizon ``survival`` head and
sends one positional ``{"action_index": N}`` response. Blind decisions expose
Joker/consumable sales, consumable uses, and ``ContinueBlind``. The value policy
asks the bridge to probe legal actions with ``{"probe": [indices]}``, scores
the returned next states with ``V_win`` and ``V_depth``, then sends the chosen
action. A non-continue blind action leaves the next state as another blind
decision; ``ContinueBlind`` lets Rust Micro play or discard exactly one hand,
then the bridge asks the external policy again.

The bridge is attach-only: this module never starts, resets, or restores a run.

Run from ``training/``::

    python -m jimbo_rl.live_loop \
      --policy q \
      --q-head return \
      --checkpoint ../datasets/runs/online_q_return_v2/best.pt \
      --host 127.0.0.1 --port 12346 --device cuda

    python -m jimbo_rl.live_loop \
      --policy value \
      --checkpoint ../datasets/runs/value_rl_t5_5k/best.pt \
      --host 127.0.0.1 --port 12346 --device cuda

For the Rust T5 teacher, run the bridge directly instead::

    target/release/jimbo_live --policy t5 --host 127.0.0.1 --port 12346
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .entities import EntityVocab
from .entity_transformer import EntityTransformer
from .closed_loop import (
    ClosedLoopError,
    EpisodeFailure,
    _legal_actions,
    _filter_skip_scores,
    _make_value_selector,
    _score_q_decision,
    _validate_probes,
    choose_q_action,
    load_q_model,
    load_value_model,
)
from .survival import (
    DEFAULT_POLICY_WEIGHTS,
    cleared_through,
    parse_survival_weights,
)
from .train_entity import resolve_device

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 12346
DEFAULT_BINARY = Path("target/release/jimbo-live")
DEFAULT_CONFIG = Path("datasets/m3/bench.yaml")
DEFAULT_RISK_EPSILON = 0.05

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class LiveLoopError(RuntimeError):
    """A bridge protocol, checkpoint, or action-selection failure."""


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


def _resolve_binary_path(path: str | Path) -> Path:
    """Resolve the bridge, accepting Cargo's underscore target spelling."""

    resolved = _resolve_input_path(path)
    if resolved.is_file():
        return resolved
    alternate_name = resolved.name.replace("-", "_")
    if alternate_name != resolved.name:
        alternate = resolved.with_name(alternate_name)
        if alternate.is_file():
            return alternate
    return resolved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a learned value or Q checkpoint against a live BalatroBot game."
    )
    parser.add_argument(
        "--policy",
        choices=("q", "value"),
        default="q",
        help=(
            "serving policy: direct per-action Q scoring or one-step value "
            "lookahead (default: q)"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="entity-transformer value/Q checkpoint",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=DEFAULT_BINARY,
        help=f"jimbo-live bridge binary (default: {DEFAULT_BINARY})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Micro YAML config passed to the bridge (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="maximum live actions before the bridge reports step_cap",
    )
    parser.add_argument(
        "--risk-epsilon",
        type=float,
        default=DEFAULT_RISK_EPSILON,
        help=(
            "how much p_win may be traded for higher expected ante "
            f"(default: {DEFAULT_RISK_EPSILON})"
        ),
    )
    parser.add_argument(
        "--q-head",
        choices=("win", "return", "survival"),
        default="win",
        help=(
            "Q policy head: q_win with risk-epsilon, the scalar discounted "
            "q_return head, or the weighted multi-horizon survival head "
            "(default: win)"
        ),
    )
    parser.add_argument(
        "--survival-policy-weights",
        default=None,
        help=(
            "eight comma-separated non-negative action-selection weights in "
            "ante order (A1..A8); used with --q-head survival. Omit to use "
            "the checkpoint's stored weights, or the default vector when the "
            "checkpoint has none. These are ranking weights, not training "
            "loss weights"
        ),
    )
    parser.add_argument(
        "--skip-min-ante",
        type=int,
        default=None,
        help=(
            "mask skip_blind below this ante; omit to use the checkpoint's "
            "training value when present, otherwise 0"
        ),
    )
    return parser


def build_bridge_command(
    *,
    binary: Path,
    config: Path,
    host: str,
    port: int,
    max_steps: int | None,
) -> list[str]:
    """Build the attach-only external-policy command."""

    command = [
        str(binary),
        "--policy",
        "external",
        "--host",
        host,
        "--port",
        str(port),
        "--config",
        str(config),
    ]
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])
    return command


def load_q_policy(
    checkpoint_path: Path, device: torch.device
) -> tuple[EntityTransformer, EntityVocab | None]:
    """Load an entity Q checkpoint and its attached vocabulary."""

    model = load_q_model(checkpoint_path, device)
    vocab = getattr(model, "entity_vocab", None)
    return model, vocab if isinstance(vocab, EntityVocab) else None


def load_value_policy(
    checkpoint_path: Path, device: torch.device
) -> tuple[EntityTransformer, EntityVocab | None]:
    """Load an entity value checkpoint and its attached vocabulary."""

    model = load_value_model(checkpoint_path, device)
    vocab = getattr(model, "entity_vocab", None)
    return model, vocab if isinstance(vocab, EntityVocab) else None


def select_q_action(
    model: Any,
    decision: Mapping[str, Any],
    *,
    device: torch.device,
    risk_epsilon: float,
    q_head: str = "win",
    skip_min_ante: int = 0,
    vocab: Any | None = None,
    policy_weights: Sequence[float] = DEFAULT_POLICY_WEIGHTS,
    cleared: int | None = None,
) -> int:
    """Score one decision's legal actions with the Q heads and pick one."""

    scores = _score_q_decision(
        model,
        decision,
        device,
        vocab=vocab,
        cleared=cleared,
        policy_weights=policy_weights,
    )
    scores = _filter_skip_scores(decision, scores, skip_min_ante)
    return choose_q_action(
        scores, risk_epsilon=risk_epsilon, q_head=q_head
    )


def _read_message(stream: Any) -> Mapping[str, Any] | None:
    """Read one non-empty JSON object line, or ``None`` at EOF."""

    while True:
        line = stream.readline()
        if line == "":
            return None
        text = line.strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except json.JSONDecodeError as error:
            raise LiveLoopError(
                f"malformed JSON from jimbo-live: {text[:200]!r}: {error}"
            ) from error
        if not isinstance(message, Mapping):
            raise LiveLoopError(
                f"jimbo-live emitted a non-object message: {text[:200]!r}"
            )
        return message


def _validate_done(message: Mapping[str, Any]) -> None:
    if not isinstance(message.get("win"), bool):
        raise LiveLoopError("done message has no boolean win")
    final_ante = message.get("final_ante")
    if (
        isinstance(final_ante, bool)
        or not isinstance(final_ante, int)
        or final_ante < 0
    ):
        raise LiveLoopError(f"done message has invalid final_ante {final_ante!r}")
    end_reason = message.get("end_reason")
    if end_reason not in ("win", "lose", "step_cap"):
        raise LiveLoopError(
            f"done message has invalid end_reason {end_reason!r}"
        )
    if message["win"] != (end_reason == "win"):
        raise LiveLoopError(
            "done message win flag disagrees with end_reason"
        )
    steps = message.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise LiveLoopError(f"done message has invalid steps {steps!r}")


def _reap(process: subprocess.Popen[str], timeout: float = 10.0) -> int:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        code = process.wait()
    if process.stdout is not None:
        try:
            process.stdout.close()
        except OSError:
            pass
    return code


def drive_bridge(
    command: Sequence[str],
    select_action: Callable[..., int],
    *,
    supports_probes: bool = False,
) -> dict[str, Any]:
    """Spawn the bridge, answer its decisions, and return start/done metadata."""

    try:
        process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as error:
        raise LiveLoopError(
            f"failed to start jimbo-live {command[0]!r}: {error}"
        ) from error

    if process.stdin is None or process.stdout is None:
        _reap(process)
        raise LiveLoopError("jimbo-live stdin/stdout are not piped")

    start_message: Mapping[str, Any] | None = None
    done_message: Mapping[str, Any] | None = None
    error_message: str | None = None
    decisions = 0

    try:
        while True:
            message = _read_message(process.stdout)
            if message is None:
                break

            kind = message.get("type")
            if kind == "start":
                if start_message is not None:
                    raise LiveLoopError("jimbo-live emitted more than one start")
                start_message = message
                print(
                    "live start: "
                    f"policy={message.get('policy')} "
                    f"teacher={message.get('teacher')} "
                    f"seed={message.get('seed')} "
                    f"ante={message.get('ante')} "
                    f"deck={message.get('deck')} "
                    f"stake={message.get('stake')}",
                    file=sys.stderr,
                )
            elif kind == "decision":
                if start_message is None:
                    raise LiveLoopError("jimbo-live emitted a decision before start")
                legal = _legal_actions(message)
                started = time.perf_counter()
                if supports_probes:
                    def request_probes(indices: Sequence[int]):
                        if process.stdin is None:
                            raise LiveLoopError(
                                "jimbo-live stdin is not piped for probes"
                            )
                        requested = [int(index) for index in indices]
                        try:
                            process.stdin.write(
                                json.dumps({"probe": requested}) + "\n"
                            )
                            process.stdin.flush()
                        except (BrokenPipeError, OSError) as error:
                            raise LiveLoopError(
                                f"write probe request to jimbo-live: {error}"
                            ) from error
                        response = _read_message(process.stdout)
                        if response is None:
                            raise LiveLoopError(
                                "jimbo-live ended while waiting for probes"
                            )
                        try:
                            return _validate_probes(response, requested)
                        except EpisodeFailure as error:
                            raise LiveLoopError(str(error)) from error

                    index = select_action(message, request_probes)
                else:
                    index = select_action(message)
                latency_ms = (time.perf_counter() - started) * 1000.0
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or not 0 <= index < len(legal)
                ):
                    raise LiveLoopError(
                        f"policy returned invalid action_index {index!r} "
                        f"for {len(legal)} legal action(s)"
                    )
                try:
                    process.stdin.write(
                        json.dumps({"action_index": index}) + "\n"
                    )
                    process.stdin.flush()
                except (BrokenPipeError, OSError) as error:
                    raise LiveLoopError(
                        f"write action to jimbo-live: {error}"
                    ) from error
                decisions += 1
                chosen_key = legal[index].get("key")
                print(
                    f"live decision step={message.get('step')} "
                    f"stage={message.get('stage')} ante={message.get('ante')} "
                    f"legal={len(legal)} chosen={index}:{chosen_key} "
                    f"latency={latency_ms:.1f}ms",
                    file=sys.stderr,
                )
            elif kind == "done":
                if start_message is None:
                    raise LiveLoopError("jimbo-live emitted done before start")
                _validate_done(message)
                done_message = message
                break
            elif kind == "error":
                raw = message.get("message", "unknown error")
                error_message = raw if isinstance(raw, str) else str(raw)
                break
            else:
                raise LiveLoopError(f"unknown protocol message type {kind!r}")
    except Exception:
        _reap(process)
        raise

    code = _reap(process)
    if error_message is not None:
        suffix = f" (exit code {code})" if code not in (0, None) else ""
        raise LiveLoopError(f"jimbo-live error{suffix}: {error_message}")
    if done_message is None:
        raise LiveLoopError(
            f"jimbo-live ended without a done message (exit code {code})"
        )
    if code != 0:
        raise LiveLoopError(f"jimbo-live exited with status {code}")
    if start_message is None:
        raise LiveLoopError("jimbo-live emitted no start message")

    return {
        "start": start_message,
        "done": done_message,
        "decisions": decisions,
    }


def _resolve_skip_min_ante(
    requested: int | None,
    model: Any,
) -> int:
    """Resolve the live skip mask from CLI or checkpoint training metadata."""

    if requested is not None:
        if requested < 0:
            raise LiveLoopError("--skip-min-ante must be non-negative")
        return requested
    extra = getattr(model, "checkpoint_extra", {})
    train_args = (
        extra.get("args") if isinstance(extra, Mapping) else None
    )
    value = (
        train_args.get("skip_min_ante")
        if isinstance(train_args, Mapping)
        else None
    )
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):
        return value
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.policy not in ("q", "value"):
        raise LiveLoopError("policy must be q or value")
    if not math.isfinite(args.risk_epsilon) or args.risk_epsilon < 0.0:
        raise LiveLoopError("--risk-epsilon must be a non-negative finite number")
    if args.max_steps is not None and args.max_steps < 0:
        raise LiveLoopError("--max-steps must be non-negative")
    try:
        survival_policy_weights = (
            parse_survival_weights(
                args.survival_policy_weights,
                name="--survival-policy-weights",
            )
            if args.survival_policy_weights is not None
            else DEFAULT_POLICY_WEIGHTS
        )
    except ValueError as error:
        raise LiveLoopError(str(error)) from error

    binary = _resolve_binary_path(args.binary)
    if not binary.is_file():
        raise LiveLoopError(
            f"jimbo-live not found: {binary}\n"
            "build it from the repository root with: "
            "cargo build --release --bin jimbo_live"
        )
    config = _resolve_input_path(args.config)
    if not config.is_file():
        raise LiveLoopError(f"config not found: {config}")
    checkpoint = _resolve_input_path(args.checkpoint)
    if not checkpoint.is_file():
        raise LiveLoopError(f"checkpoint not found: {checkpoint}")

    try:
        device = resolve_device(args.device)
    except Exception as error:  # noqa: BLE001 - re-raised with context
        raise LiveLoopError(str(error)) from error
    if args.policy == "value":
        model, vocab = load_value_policy(checkpoint, device)
        supports_probes = True
    else:
        model, vocab = load_q_policy(checkpoint, device)
        supports_probes = False
        survival_mode = getattr(model.config, "q_survival_mode", "none")
        if survival_mode == "survival_v1" and args.q_head != "survival":
            raise LiveLoopError(
                "survival_v1 checkpoints must use --q-head survival"
            )
        if survival_mode != "survival_v1" and args.q_head == "survival":
            raise LiveLoopError(
                "--q-head survival requires a survival_v1 checkpoint"
            )
        if args.survival_policy_weights is None:
            extra = getattr(model, "checkpoint_extra", {})
            stored_weights = (
                extra.get("survival_policy_weights")
                if isinstance(extra, Mapping)
                else None
            )
            if stored_weights is not None:
                try:
                    survival_policy_weights = parse_survival_weights(
                        stored_weights,
                        name="checkpoint survival_policy_weights",
                    )
                except ValueError as error:
                    raise LiveLoopError(str(error)) from error
    skip_min_ante = _resolve_skip_min_ante(args.skip_min_ante, model)
    if args.policy == "value":
        selector = _make_value_selector(
            model,
            device,
            risk_epsilon=args.risk_epsilon,
            skip_min_ante=skip_min_ante,
            vocab=vocab,
        )
    else:
        last_cleared = 0

        def selector(decision: Mapping[str, Any]) -> int:
            nonlocal last_cleared
            observation = decision.get("observation")
            if isinstance(observation, Mapping):
                last_cleared = cleared_through(
                    observation, previous=last_cleared
                )
            return select_q_action(
                model,
                decision,
                device=device,
                risk_epsilon=args.risk_epsilon,
                q_head=args.q_head,
                skip_min_ante=skip_min_ante,
                vocab=vocab,
                policy_weights=survival_policy_weights,
                cleared=last_cleared,
            )

    print(
        f"loaded {args.policy} checkpoint: {checkpoint} "
        f"(device={device}, skip_min_ante={skip_min_ante})",
        file=sys.stderr,
    )

    command = build_bridge_command(
        binary=binary,
        config=config,
        host=args.host,
        port=args.port,
        max_steps=args.max_steps,
    )
    episode = drive_bridge(
        command,
        selector,
        supports_probes=supports_probes,
    )
    print(json.dumps(episode["done"], sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return _run(args)
    except (LiveLoopError, ClosedLoopError) as error:
        print(f"live_loop: {error}", file=sys.stderr)
        return 1


__all__ = [
    "LiveLoopError",
    "build_arg_parser",
    "build_bridge_command",
    "drive_bridge",
    "load_q_policy",
    "load_value_policy",
    "main",
    "select_q_action",
]


if __name__ == "__main__":
    raise SystemExit(main())
