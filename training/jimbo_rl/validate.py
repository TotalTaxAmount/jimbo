"""F0/F1 dataset validation and provenance manifests.

This is the gate before training: it checks that a transition corpus is
internally consistent, that terminal/reward labels agree, that chosen actions
are legal, and that a dataset manifest records enough provenance to reproduce
it.

Usage:
    python -m jimbo_rl.validate \
        --data "../datasets/m3/win_t3/*.jsonl" \
        --manifest "../datasets/m3/win_t3/manifest.json" \
        --log-dir "../datasets/m3/win_t3" \
        --policy teacher3 \
        --role winning-corpus
"""

from __future__ import annotations

import argparse
import glob as glob_module
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import (
    END_REASON_LOSE,
    END_REASON_STEP_CAP,
    END_REASON_WIN,
    TRANSITION_SCHEMA_VERSION,
    TransitionRecord,
    is_blind_macro_action,
    load_jsonl,
)

# A healthy corpus should evaluate every implemented Joker many times. This is
# a reporting threshold, not a hard schema rule.
DEFAULT_MIN_JOKER_OFFERS = 20

_BUILD_RE = re.compile(
    r"^build: rev=(?P<rev>\S+) dirty=(?P<dirty>\S+) "
    r"sim_rev=(?P<sim_rev>\S+) sim_dirty=(?P<sim_dirty>\S+) "
    r"threads=(?P<threads>\d+) "
    r"(?:policy=\S+ policy_hash=\S+ )?"
    r"config_hash=(?P<config_hash>\S+)"
)
_RUNTIME_RE = re.compile(
    r"^runtime: rev=(?P<rev>\S+) dirty=(?P<dirty>\S+) "
    r"sim_rev=(?P<sim_rev>\S+) sim_dirty=(?P<sim_dirty>\S+)"
)
_MICRO_RE = re.compile(r"^micro: (?P<micro>.+)$")


@dataclass
class DatasetReport:
    paths: list[str] = field(default_factory=list)
    runs: int = 0
    records: int = 0
    wins: int = 0
    losses: int = 0
    step_caps: int = 0
    incomplete: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    schema_versions: dict[int, int] = field(default_factory=dict)
    observation_versions: dict[int, int] = field(default_factory=dict)
    joker_offers: Counter[str] = field(default_factory=Counter)
    joker_buys: Counter[str] = field(default_factory=Counter)
    provenance: dict[str, Any] = field(default_factory=dict)
    min_joker_offers: int = DEFAULT_MIN_JOKER_OFFERS

    @property
    def coverage_ok(self) -> bool:
        if not self.joker_offers:
            return False
        return min(self.joker_offers.values()) >= self.min_joker_offers

    def as_dict(self, *, policy: str, role: str) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "policy": policy,
            "dataset": {
                "paths": self.paths,
                "runs": self.runs,
                "records": self.records,
                "wins": self.wins,
                "losses": self.losses,
                "step_caps": self.step_caps,
                "incomplete": self.incomplete,
            },
            "seeds": {
                "count": len(self.seeds),
                "list": sorted(self.seeds),
            },
            "schema": {
                "transition_versions": {str(k): v for k, v in sorted(self.schema_versions.items())},
                "observation_versions": {
                    str(k): v for k, v in sorted(self.observation_versions.items())
                },
            },
            "coverage": {
                "min_joker_offers": self.min_joker_offers,
                "coverage_ok": self.coverage_ok,
                "joker_offers": dict(sorted(self.joker_offers.items())),
                "joker_buys": dict(sorted(self.joker_buys.items())),
            },
            "provenance": self.provenance,
            "validation": {
                "errors": self.errors,
                "warnings": self.warnings,
            },
        }


def _git(args: Sequence[str], root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _dirty(root: Path) -> str:
    return "clean" if not _git(["status", "--porcelain"], root) else "dirty"


def _current_provenance() -> dict[str, Any]:
    root = _repo_root()
    sim = root / "third_party" / "balatro-rs"
    return {
        "git_rev": _git(["rev-parse", "--short", "HEAD"], root),
        "git_dirty": _dirty(root),
        "sim_rev": _git(["rev-parse", "--short", "HEAD"], sim),
        "sim_dirty": _dirty(sim),
    }


def _log_provenance(log_dir: Path) -> dict[str, Any]:
    """Collect unique build/runtime provenance recorded in bench logs."""
    revs: set[str] = set()
    dirties: set[str] = set()
    sim_revs: set[str] = set()
    sim_dirties: set[str] = set()
    threads: set[int] = set()
    config_hashes: set[str] = set()
    micro: set[str] = set()
    for path in sorted(log_dir.glob("*.log")):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            if match := _BUILD_RE.match(line):
                revs.add(match.group("rev"))
                dirties.add(match.group("dirty"))
                sim_revs.add(match.group("sim_rev"))
                sim_dirties.add(match.group("sim_dirty"))
                threads.add(int(match.group("threads")))
                config_hashes.add(match.group("config_hash"))
            elif match := _RUNTIME_RE.match(line):
                revs.add(match.group("rev"))
                dirties.add(match.group("dirty"))
                sim_revs.add(match.group("sim_rev"))
                sim_dirties.add(match.group("sim_dirty"))
            elif match := _MICRO_RE.match(line):
                micro.add(match.group("micro"))
    provenance: dict[str, Any] = {}
    if revs:
        provenance.update(
            {
                "git_rev": sorted(revs),
                "git_dirty": sorted(dirties),
                "sim_rev": sorted(sim_revs),
                "sim_dirty": sorted(sim_dirties),
                "threads": sorted(threads),
                "config_hash": sorted(config_hashes),
                "micro": sorted(micro),
            }
        )
    return provenance


def _joker_key(offer: Mapping[str, Any]) -> str | None:
    key = offer.get("key")
    return key if isinstance(key, str) and key.startswith("j_") else None


def _shop_jokers(observation: Any) -> list[Mapping[str, Any]]:
    shop = observation.shop
    if not isinstance(shop, Mapping):
        return []
    offers = shop.get("jokers", ())
    if not isinstance(offers, Sequence):
        return []
    return [offer for offer in offers if isinstance(offer, Mapping)]


def _pack_contents(observation: Any) -> list[Mapping[str, Any]]:
    pack = observation.open_pack
    if not isinstance(pack, Mapping):
        return []
    contents = pack.get("contents", ())
    if not isinstance(contents, Sequence):
        return []
    return [item for item in contents if isinstance(item, Mapping)]


def _chosen_key(record: TransitionRecord) -> str | None:
    chosen = record.chosen_action
    if isinstance(chosen, Mapping):
        if (index := chosen.get("BuyJoker")) is not None and isinstance(index, int):
            if 0 <= index < len(_shop_jokers(record.observation)):
                return _joker_key(_shop_jokers(record.observation)[index])
        if (pick := chosen.get("PickPackCard")) is not None and isinstance(pick, Mapping):
            contents = _pack_contents(record.observation)
            index = pick.get("index")
            if isinstance(index, int) and 0 <= index < len(contents):
                return _joker_key(contents[index])
    return None


def _check_record(
    record: TransitionRecord,
    *,
    run_id: str,
    errors: list[str],
    warnings: list[str],
) -> None:
    prefix = f"{run_id} step {record.step}"

    if record.done:
        if record.end_reason not in (END_REASON_WIN, END_REASON_LOSE, END_REASON_STEP_CAP):
            errors.append(f"{prefix}: invalid terminal end_reason {record.end_reason!r}")
            return
        if record.ante_cap is None:
            errors.append(f"{prefix}: terminal record must set ante_cap")
            return
        if record.final_ante is None:
            errors.append(f"{prefix}: terminal record must set final_ante")
            return

        if record.end_reason == END_REASON_WIN:
            if record.win is not True:
                errors.append(f"{prefix}: win terminal must have win=true")
            if record.reward != 1.0:
                errors.append(f"{prefix}: win terminal reward must be 1.0, got {record.reward}")
            if record.final_ante != record.ante_cap:
                errors.append(
                    f"{prefix}: win final_ante {record.final_ante} != ante_cap {record.ante_cap}"
                )
            expected_won = None if record.ante_cap < 8 else True
        elif record.end_reason == END_REASON_LOSE:
            if record.win is not False:
                errors.append(f"{prefix}: lose terminal must have win=false")
            if record.reward != -1.0:
                errors.append(f"{prefix}: lose terminal reward must be -1.0, got {record.reward}")
            if record.final_ante > record.ante_cap:
                errors.append(
                    f"{prefix}: lose final_ante {record.final_ante} > ante_cap {record.ante_cap}"
                )
            expected_won = (
                None
                if record.ante_cap < 8
                else (record.final_ante > 8 or (record.final_ante == 8 and False))
            )
        else:
            if record.win is not None:
                errors.append(f"{prefix}: step_cap terminal must have win=null")
            if record.reward != 0.0:
                errors.append(f"{prefix}: step_cap terminal reward must be 0.0, got {record.reward}")
            expected_won = None

        if record.won_game != expected_won:
            errors.append(
                f"{prefix}: won_game {record.won_game!r} != expected {expected_won!r}"
            )
        if record.end_reason in (END_REASON_WIN, END_REASON_LOSE) and record.next_observation is None:
            errors.append(f"{prefix}: real terminal step must carry next_observation")
    else:
        if record.reward != 0.0:
            errors.append(f"{prefix}: non-terminal reward must be 0.0, got {record.reward}")
        if record.win is not None:
            errors.append(f"{prefix}: non-terminal win must be null")
        if record.final_ante is not None:
            errors.append(f"{prefix}: non-terminal final_ante must be null")
        if record.end_reason is not None:
            errors.append(f"{prefix}: non-terminal end_reason must be null")
        if record.ante_cap is not None:
            errors.append(f"{prefix}: non-terminal ante_cap must be null")
        if record.next_observation is None:
            errors.append(f"{prefix}: non-terminal record must carry next_observation")

    if record.chosen_action_index is None:
        if record.chosen_action is not None:
            errors.append(
                f"{prefix}: chosen_action present without a legal chosen_action_index"
            )
    else:
        index = record.chosen_action_index
        if not 0 <= index < len(record.legal_actions):
            errors.append(f"{prefix}: chosen_action_index {index} outside legal actions")
        else:
            legal = record.legal_actions[index]
            expected = legal.get("action")
            if record.chosen_action != expected:
                errors.append(
                    f"{prefix}: chosen_action does not match legal action {index} "
                    f"({record.chosen_action!r} != {expected!r})"
                )
            if record.stage == "blind" and not is_blind_macro_action(
                record.chosen_action
            ):
                errors.append(
                    f"{prefix}: blind stage may only execute SellJoker, "
                    "SellConsumable, UseConsumable, or ContinueBlind macro actions"
                )

    # A chosen action must be a member of the legal list by identity, not only
    # by index. This catches stale indices and target-order mismatches.
    if record.chosen_action is not None and record.chosen_action_index is not None:
        keys = [action.get("key") for action in record.legal_actions]
        if len(keys) != len(set(keys)):
            errors.append(f"{prefix}: duplicate legal action keys")


def _check_run(
    run_id: str,
    records: Sequence[TransitionRecord],
    errors: list[str],
    warnings: list[str],
) -> None:
    ordered = sorted(records, key=lambda record: record.step)
    steps = [record.step for record in ordered]
    if len(steps) != len(set(steps)):
        errors.append(f"{run_id}: duplicate step numbers")
    if any(b <= a for a, b in zip(steps, steps[1:])):
        errors.append(f"{run_id}: steps are not strictly increasing")
    if steps and steps[0] < 1:
        errors.append(f"{run_id}: first step must be >= 1")

    seeds = {record.seed for record in ordered}
    if len(seeds) != 1:
        errors.append(f"{run_id}: records disagree on seed: {sorted(seeds)}")

    terminals = [record for record in ordered if record.done]
    if len(terminals) > 1:
        errors.append(f"{run_id}: multiple terminal records")
    if terminals and terminals[0] is not ordered[-1]:
        errors.append(f"{run_id}: records exist after the terminal record")
    if not terminals:
        warnings.append(f"{run_id}: run has no terminal record")

    for current, following in zip(ordered, ordered[1:]):
        prefix = f"{run_id} step {current.step}"
        if current.step + 1 != following.step:
            warnings.append(
                f"{prefix}: step gap to {following.step}; skipping successor check"
            )
            continue
        if current.next_observation is None:
            continue
        successor = following.observation
        for field_name in ("stage", "ante", "round", "blind", "score", "blind_target", "money"):
            current_value = getattr(current.next_observation, field_name)
            successor_value = getattr(successor, field_name)
            if current_value != successor_value:
                errors.append(
                    f"{prefix}: next_observation.{field_name}={current_value!r} "
                    f"!= next record observation {successor_value!r}"
                )
                break
        else:
            current_jokers = [joker.get("key") for joker in current.next_observation.jokers]
            successor_jokers = [joker.get("key") for joker in successor.jokers]
            if current_jokers != successor_jokers:
                errors.append(
                    f"{prefix}: next_observation jokers {current_jokers} "
                    f"!= next record jokers {successor_jokers}"
                )


def validate_records(
    records: Iterable[TransitionRecord],
    *,
    paths: Sequence[str] = (),
    log_dir: Path | None = None,
    policy: str = "teacher3",
    role: str = "dataset",
    min_joker_offers: int = DEFAULT_MIN_JOKER_OFFERS,
) -> DatasetReport:
    records = list(records)
    report = DatasetReport(
        paths=list(paths),
        records=len(records),
        min_joker_offers=min_joker_offers,
    )
    report.provenance = (
        _log_provenance(log_dir) if log_dir is not None else _current_provenance()
    )
    report.provenance.setdefault("policy", policy)
    report.provenance.setdefault("role", role)

    grouped: dict[str, list[TransitionRecord]] = defaultdict(list)
    for record in records:
        grouped[record.run_id].append(record)
        report.seeds.append(record.seed)
        report.schema_versions[record.schema_version] = (
            report.schema_versions.get(record.schema_version, 0) + 1
        )
        version = record.observation.schema_version
        report.observation_versions[version] = report.observation_versions.get(version, 0) + 1
        for offer in _shop_jokers(record.observation):
            if (key := _joker_key(offer)) is not None:
                report.joker_offers[key] += 1
        if (key := _chosen_key(record)) is not None:
            report.joker_buys[key] += 1

    report.runs = len(grouped)
    report.seeds = sorted(set(report.seeds))

    for run_id, run_records in grouped.items():
        _check_run(run_id, run_records, report.errors, report.warnings)
        for record in run_records:
            _check_record(record, run_id=run_id, errors=report.errors, warnings=report.warnings)
        terminal = next((record for record in run_records if record.done), None)
        if terminal is None:
            report.incomplete += 1
        elif terminal.end_reason == END_REASON_WIN:
            report.wins += 1
        elif terminal.end_reason == END_REASON_LOSE:
            report.losses += 1
        elif terminal.end_reason == END_REASON_STEP_CAP:
            report.step_caps += 1

    if report.joker_offers and not report.coverage_ok:
        low = sorted(report.joker_offers.items(), key=lambda item: (item[1], item[0]))[:10]
        report.warnings.append(
            f"coverage below {min_joker_offers} offers for some Jokers; lowest: {low}"
        )
    if report.records and report.schema_versions.get(TRANSITION_SCHEMA_VERSION, 0) == 0:
        report.warnings.append(
            f"no transition schema v{TRANSITION_SCHEMA_VERSION} records in the dataset"
        )
    return report


def _expand(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path(match) for match in glob_module.glob(pattern, recursive=True))
        for match in matches:
            if match.is_file() and match not in paths:
                paths.append(match)
    return paths


def _print_report(report: DatasetReport) -> None:
    print(
        f"dataset: runs={report.runs} records={report.records} wins={report.wins} "
        f"losses={report.losses} step_caps={report.step_caps} "
        f"incomplete={report.incomplete}"
    )
    print(
        f"schemas: {report.schema_versions} observations: {report.observation_versions} "
        f"seeds={len(report.seeds)}"
    )
    print(
        f"coverage: {len(report.joker_offers)} Joker keys, "
        f"min_offers={min(report.joker_offers.values()) if report.joker_offers else 0}, "
        f"coverage_ok={report.coverage_ok}"
    )
    print(f"provenance: {json.dumps(report.provenance, sort_keys=True)}")
    if report.errors:
        print(f"errors ({len(report.errors)}):", file=sys.stderr)
        for error in report.errors[:20]:
            print(f"  - {error}", file=sys.stderr)
        if len(report.errors) > 20:
            print(f"  ... {len(report.errors) - 20} more", file=sys.stderr)
    if report.warnings:
        print(f"warnings ({len(report.warnings)}):", file=sys.stderr)
        for warning in report.warnings[:20]:
            print(f"  - {warning}", file=sys.stderr)
        if len(report.warnings) > 20:
            print(f"  ... {len(report.warnings) - 20} more", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="JSONL path(s) or glob(s)",
    )
    parser.add_argument("--manifest", type=Path, help="write a dataset manifest here")
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="read build/runtime provenance from bench *.log files in this directory",
    )
    parser.add_argument("--policy", default="teacher3")
    parser.add_argument("--role", default="dataset")
    parser.add_argument(
        "--min-joker-offers",
        type=int,
        default=DEFAULT_MIN_JOKER_OFFERS,
    )
    args = parser.parse_args(argv)

    paths = _expand(args.data)
    if not paths:
        print("no input files matched", file=sys.stderr)
        return 1
    records: list[TransitionRecord] = []
    for path in paths:
        records.extend(load_jsonl(path))
    report = validate_records(
        records,
        paths=[str(path) for path in paths],
        log_dir=args.log_dir,
        policy=args.policy,
        role=args.role,
        min_joker_offers=args.min_joker_offers,
    )
    _print_report(report)

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(report.as_dict(policy=args.policy, role=args.role), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print(f"manifest: {args.manifest}")

    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())