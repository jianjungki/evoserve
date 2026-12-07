"""Task contracts, receipts, and cryptographic receipt signing.

The contract is the trust boundary that both papers rely on: a candidate may
change launch knobs and source patches, but it may not change the effective
workload, the numerical menu, or the timing window.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Mapping


SCHEMA_TASK = "rsi-repro-task-v1"
SCHEMA_RECEIPT = "rsi-repro-receipt-v1"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_digest(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_digest(root: str | os.PathLike[str], suffixes: tuple[str, ...] = (".py", ".json", ".yaml", ".yml")) -> str:
    root_path = Path(root)
    entries = []
    for path in sorted(root_path.rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            entries.append([path.relative_to(root_path).as_posix(), file_digest(path)])
    return digest(entries)


def new_attempt_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclasses.dataclass(frozen=True)
class TaskContract:
    task_id: str
    workload: str
    model: str
    hardware: str
    nodes: int
    gpus_per_node: int
    tokens_per_update: int
    seq_len: int
    precision_menu: tuple[str, ...]
    loss_relative_tolerance: float
    eval_window: tuple[int, int]
    memory_cap_gib: float
    eval_tolerance: float = 0.03
    noise_floor: float = 0.0004
    frozen_files: Mapping[str, str] = dataclasses.field(default_factory=dict)
    test_commands: tuple[tuple[str, int], ...] = ()

    @property
    def world_size(self) -> int:
        return self.nodes * self.gpus_per_node

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["schema"] = SCHEMA_TASK
        out["precision_menu"] = list(self.precision_menu)
        out["eval_window"] = list(self.eval_window)
        out["test_commands"] = [list(item) for item in self.test_commands]
        return out

    @property
    def task_digest(self) -> str:
        return digest(self.to_dict())


def load_contract(path: str | os.PathLike[str]) -> TaskContract:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return TaskContract(
        task_id=raw["task_id"],
        workload=raw["workload"],
        model=raw["model"],
        hardware=raw["hardware"],
        nodes=int(raw.get("nodes", 1)),
        gpus_per_node=int(raw.get("gpus_per_node", 8)),
        tokens_per_update=int(raw["tokens_per_update"]),
        seq_len=int(raw["seq_len"]),
        precision_menu=tuple(raw.get("precision_menu", ["bf16"])),
        loss_relative_tolerance=float(raw.get("loss_relative_tolerance", 0.03)),
        eval_window=tuple(raw.get("eval_window", [11, 30])),
        memory_cap_gib=float(raw["memory_cap_gib"]),
        eval_tolerance=float(raw.get("eval_tolerance", 0.03)),
        noise_floor=float(raw.get("noise_floor", 0.0004)),
        frozen_files=dict(raw.get("frozen_files", {})),
        test_commands=tuple((str(cmd), int(code)) for cmd, code in raw.get("test_commands", [])),
    )


class ReceiptSigner:
    """HMAC-SHA256 over the canonical receipt, excluding the signature field."""

    def __init__(self, key: bytes | None = None) -> None:
        self.key = key or secrets.token_bytes(32)
        self.key_id = hashlib.sha256(self.key).hexdigest()[:16]

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], create: bool = True) -> "ReceiptSigner":
        path = Path(path)
        if path.exists():
            return cls(path.read_bytes())
        if not create:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        path.write_bytes(key)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return cls(key)

    def sign(self, receipt: Mapping[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in receipt.items() if k != "harness_signature"}
        mac = hmac.new(self.key, canonical_json(body), hashlib.sha256).hexdigest()
        signed = dict(receipt)
        signed["harness_signature"] = {"alg": "HMAC-SHA256", "key_id": self.key_id, "mac": mac}
        return signed

    def verify(self, receipt: Mapping[str, Any]) -> bool:
        signature = receipt.get("harness_signature")
        if not isinstance(signature, Mapping) or signature.get("alg") != "HMAC-SHA256":
            return False
        if signature.get("key_id") != self.key_id:
            return False
        body = {k: v for k, v in receipt.items() if k != "harness_signature"}
        expected = hmac.new(self.key, canonical_json(body), hashlib.sha256).hexdigest()
        return hmac.compare_digest(str(signature.get("mac", "")), expected)


__all__ = [
    "SCHEMA_RECEIPT",
    "SCHEMA_TASK",
    "ReceiptSigner",
    "TaskContract",
    "canonical_json",
    "digest",
    "file_digest",
    "load_contract",
    "new_attempt_id",
    "tree_digest",
    "utc_now",
]
