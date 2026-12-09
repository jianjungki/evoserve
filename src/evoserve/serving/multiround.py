"""Multi-round QA load generator.

Reimplements the semantics of vLLM Production Stack's ``multi-round-qa.py`` so
the same workload can run against this harness and produce a signed receipt:

* ``num_users`` independent conversations, each with
* ``num_rounds`` turns,
* a system prompt shared by every user (prefix-cacheable once),
* a per-user context block (prefix-cacheable per user, reused across turns),
* a growing dialogue history so turn N+1 re-prefixes turn N's tokens.

The shared system prompt is what makes prefix caching worth anything: the first
request pays for it, every later request hits the cache. The per-user context
is the second reuse tier. A turn's TTFT therefore decomposes into
``new_tokens_prefill`` only, which is the number that matters for chat.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


def _words(count: int, tag: str) -> str:
    return " ".join(f"{tag}{index}" for index in range(count))


@dataclass
class TurnResult:
    user: int
    round: int
    ttft_s: float
    e2el_s: float
    completion_tokens: int
    ok: bool


@dataclass
class MultiRoundReport:
    turns: list[TurnResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        ok = [turn for turn in self.turns if turn.ok]
        by_round: dict[int, list[float]] = {}
        for turn in ok:
            by_round.setdefault(turn.round, []).append(turn.ttft_s)
        return {
            "schema": "evoserve-multiround-v1",
            "num_turns": len(self.turns),
            "num_ok": len(ok),
            "num_failed": len(self.turns) - len(ok),
            "ttft_mean_s": statistics.fmean(t.ttft_s for t in ok) if ok else None,
            "ttft_p50_s": statistics.median([t.ttft_s for t in ok]) if ok else None,
            "ttft_p95_s": (
                sorted(t.ttft_s for t in ok)[int(0.95 * (len(ok) - 1))] if ok else None
            ),
            "e2el_mean_s": statistics.fmean(t.e2el_s for t in ok) if ok else None,
            "completion_tokens": sum(t.completion_tokens for t in ok),
            "ttft_by_round_s": {
                str(round_index): statistics.fmean(values)
                for round_index, values in sorted(by_round.items())
            },
            "turns": [turn.__dict__ for turn in self.turns],
        }


def _post_stream(base_url: str, payload: dict, timeout: float) -> tuple[float, float, int]:
    """POST a streaming completion and return ``(ttft_s, e2el_s, tokens)``.

    TTFT is the arrival time of the first SSE chunk carrying a token. Measuring
    the whole response instead would hide exactly the number multi-turn traffic
    is about: how much prefill the prefix cache saved.
    """

    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps({**payload, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    ttft: float | None = None
    tokens = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[len("data:") :].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text") or ""
            if text and ttft is None:
                ttft = time.monotonic() - started
            tokens += 1
    elapsed = time.monotonic() - started
    return (ttft if ttft is not None else elapsed), elapsed, tokens


def run(
    *,
    base_url: str,
    model: str,
    num_users: int,
    num_rounds: int,
    system_tokens: int,
    history_tokens: int,
    answer_len: int,
    qps: float | None = None,
    timeout: float = 1800.0,
) -> MultiRoundReport:
    report = MultiRoundReport()
    lock = threading.Lock()
    throttle = 1.0 / qps if qps else 0.0
    start = time.monotonic()
    issued = 0

    def worker(user: int) -> None:
        nonlocal issued
        system = _words(system_tokens, "system") + "\n"
        user_context = _words(history_tokens, f"user{user}ctx") + "\n"
        dialogue: list[str] = []
        for round_index in range(num_rounds):
            dialogue.append(f"User: what about point {round_index}?\nAssistant: ")
            prompt = system + user_context + "".join(dialogue)
            if throttle:
                with lock:
                    target = start + issued * throttle
                    issued += 1
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            started = time.monotonic()
            try:
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": answer_len,
                    "temperature": 0.0,
                    "ignore_eos": True,
                }
                ttft, elapsed, tokens = _post_stream(base_url, payload, timeout)
                result = TurnResult(
                    user=user,
                    round=round_index,
                    ttft_s=ttft,
                    e2el_s=elapsed,
                    completion_tokens=tokens,
                    ok=tokens > 0,
                )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                result = TurnResult(user, round_index, 0.0, 0.0, 0, False)
                print(f"user {user} round {round_index} failed: {exc}")
            with lock:
                report.turns.append(result)

    threads = [
        threading.Thread(target=worker, args=(user,), daemon=True)
        for user in range(num_users)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--num-users", type=int, default=8)
    parser.add_argument("--num-rounds", type=int, default=4)
    parser.add_argument("--shared-system-prompt", type=int, default=1000)
    parser.add_argument("--user-history-prompt", type=int, default=2000)
    parser.add_argument("--answer-len", type=int, default=128)
    parser.add_argument("--qps", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    report = run(
        base_url=args.base_url,
        model=args.model,
        num_users=args.num_users,
        num_rounds=args.num_rounds,
        system_tokens=args.shared_system_prompt,
        history_tokens=args.user_history_prompt,
        answer_len=args.answer_len,
        qps=args.qps,
        timeout=args.timeout,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.to_dict().items() if k != "turns"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
