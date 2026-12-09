"""External-agent proposal boundary.

The controller never invents an agent's reasoning.  It consumes a proposal
file or the JSON printed by an explicitly supplied command, validates the
shape, and records the proposal alongside the measured evidence.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


class ProposalError(ValueError):
    """A proposal is malformed or its external command failed."""


@dataclasses.dataclass(frozen=True)
class AgentProposal:
    proposal_id: str
    knobs: Mapping[str, Any]
    hypothesis: str = ""
    source: str = "agent"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.proposal_id,
            "hypothesis": self.hypothesis,
            "knobs": dict(self.knobs),
            "source": self.source,
        }


# Knobs whose value is a JSON object rather than a scalar. vLLM parses these
# with ``json.loads``; restricting them to an explicit allowlist keeps the
# boundary from accepting arbitrary nested structures.
STRUCTURED_KNOBS = frozenset({"speculative_config", "compilation_config"})
SPECULATIVE_SCHEDULE = "num_speculative_tokens_per_batch_size"


def _scalar(value: Any, *, field: str) -> bool | int | float | str:
    if isinstance(value, (bool, int, float, str)):
        return value
    raise ProposalError(f"{field} must be a JSON scalar, got {type(value).__name__}")


def _structured(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProposalError(f"{field} must be a JSON object, got {type(value).__name__}")
    cleaned: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ProposalError(f"{field} has a non-string key")
        if field == "knobs.speculative_config" and key == SPECULATIVE_SCHEDULE:
            cleaned[key] = _speculative_schedule(item, field=f"{field}.{key}")
            continue
        cleaned[key] = _scalar(item, field=f"{field}.{key}")
    return cleaned


def _speculative_schedule(value: Any, *, field: str) -> list[list[int]]:
    if not isinstance(value, list) or not value:
        raise ProposalError(f"{field} must be a non-empty list of [start, end, tokens]")
    schedule: list[tuple[int, int, int]] = []
    for index, entry in enumerate(value):
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or any(not isinstance(item, int) or isinstance(item, bool) for item in entry)
        ):
            raise ProposalError(f"{field}[{index}] must contain three integers")
        start, end, tokens = entry
        if start <= 0 or end < start or tokens < 0:
            raise ProposalError(f"{field}[{index}] has an invalid range or token count")
        schedule.append((start, end, tokens))
    schedule.sort()
    if schedule[0][0] != 1 or any(
        current[0] <= previous[1] for previous, current in zip(schedule, schedule[1:])
    ):
        raise ProposalError(f"{field} must start at batch size 1 and have non-overlapping ranges")
    return [list(entry) for entry in schedule]


def parse_proposal(payload: Mapping[str, Any], *, index: int = 0) -> AgentProposal:
    if not isinstance(payload, Mapping):
        raise ProposalError(f"proposal #{index} must be a JSON object")
    raw_knobs = payload.get("knobs") or {}
    if not isinstance(raw_knobs, Mapping):
        raise ProposalError(f"proposal #{index} knobs must be a JSON object")
    knobs: dict[str, Any] = {}
    for key, value in raw_knobs.items():
        if not isinstance(key, str) or not key:
            raise ProposalError(f"proposal #{index} has a non-string knob name")
        if key in STRUCTURED_KNOBS:
            knobs[key] = dict(_structured(value, field=f"knobs.{key}"))
            continue
        knobs[key] = _scalar(value, field=f"knobs.{key}")
    proposal_id = str(payload.get("id") or payload.get("proposal_id") or f"proposal-{index:03d}")
    if not proposal_id.strip():
        raise ProposalError(f"proposal #{index} has an empty id")
    return AgentProposal(
        proposal_id=proposal_id,
        knobs=knobs,
        hypothesis=str(payload.get("hypothesis") or ""),
        source=str(payload.get("source") or "agent"),
    )


def parse_proposals(payload: Any) -> list[AgentProposal]:
    if isinstance(payload, Mapping) and "proposals" in payload:
        payload = payload["proposals"]
    if isinstance(payload, Mapping):
        payload = [payload]
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ProposalError("proposal payload must be a list or {'proposals': [...]}")
    proposals = [parse_proposal(item, index=i) for i, item in enumerate(payload)]
    seen: set[str] = set()
    for proposal in proposals:
        if proposal.proposal_id in seen:
            raise ProposalError(f"duplicate proposal id: {proposal.proposal_id}")
        seen.add(proposal.proposal_id)
    return proposals


def load_proposals(path: str | os.PathLike[str]) -> list[AgentProposal]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProposalError(f"cannot read proposals from {path}: {exc}") from exc
    return parse_proposals(payload)


def _command_argv(command: str) -> list[str]:
    """Split a user-owned command without silently invoking a second shell."""

    if os.name == "nt":
        # shlex's POSIX mode eats backslashes in Windows paths.  Preserve quoted
        # arguments as-is and let subprocess perform the Windows quoting.
        argv = shlex.split(command, posix=False)
        return [item[1:-1] if len(item) >= 2 and item[0] == item[-1] == '"' else item for item in argv]
    return shlex.split(command)


def run_proposal_command(
    command: str,
    context: Mapping[str, Any],
    *,
    cwd: str | os.PathLike[str] | None = None,
    timeout: float = 120.0,
) -> list[AgentProposal]:
    """Run an external agent once and parse its JSON proposals.

    The context is written to a temporary JSON file and passed as
    ``--context PATH``.  ``RSI_PROPOSAL_CONTEXT`` is also set for agents that
    prefer an environment variable.  The command is expected to print either a
    JSON list or ``{"proposals": [...]}``.
    """

    if not command.strip():
        raise ProposalError("proposal command is empty")
    with tempfile.TemporaryDirectory(prefix="rsi-proposal-") as tmp:
        context_path = Path(tmp) / "context.json"
        context_path.write_text(json.dumps(context, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        argv = [*_command_argv(command), "--context", str(context_path)]
        environment = dict(os.environ)
        environment["RSI_PROPOSAL_CONTEXT"] = str(context_path)
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd) if cwd else None,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProposalError(f"proposal command failed to run: {exc}") from exc
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "")[-4000:]
        raise ProposalError(f"proposal command exited with {completed.returncode}\n{tail}")
    raw = completed.stdout.strip()
    if not raw:
        raise ProposalError("proposal command produced no JSON on stdout")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        # Agents often emit a log line before the JSON.  Accept the last
        # non-empty line only, rather than hiding a malformed document.
        lines = [line for line in raw.splitlines() if line.strip()]
        try:
            payload = json.loads(lines[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise ProposalError(f"proposal command did not print valid JSON: {exc}") from exc
    return parse_proposals(payload)


__all__ = [
    "AgentProposal",
    "ProposalError",
    "load_proposals",
    "parse_proposal",
    "parse_proposals",
    "run_proposal_command",
]
