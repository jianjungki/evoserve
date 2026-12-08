"""Turn a promoted candidate's receipt into the next round's baseline.

A round can only stack orthogonal gains if the winner becomes the next round's
frozen baseline. The receipts in ``evolve_campaign.json`` already carry the
knobs, benchmark, invariants and HMAC signature, so the promotion is a copy of
one receipt -- not a new measurement. Nothing is edited, which keeps the
signature valid and keeps the baseline honest.

Usage:
    promote_baseline.py CAMPAIGN.json CANDIDATE_ID OUT.json

``CANDIDATE_ID`` accepts the search-time id (``manual-seed-max-num-seqs-2``),
``final-retest`` for the fresh-process retest, or ``baseline`` for the current
baseline (useful to re-root a round on an already-promoted config).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    campaign_path = Path(argv[1])
    wanted = argv[2]
    out_path = Path(argv[3])
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))

    if wanted == "baseline":
        receipt = campaign["baseline"]
    elif wanted == "final-retest":
        retest = campaign.get("final_retest") or {}
        receipts = retest.get("receipts") or []
        if not receipts:
            print("this campaign has no final retest", file=sys.stderr)
            return 1
        receipt = receipts[0]
    else:
        matches = [
            row
            for row in campaign.get("candidates") or []
            if row["candidate"]["id"] == wanted
        ]
        if not matches:
            known = [row["candidate"]["id"] for row in campaign.get("candidates") or []]
            print(f"unknown candidate {wanted!r}; known: {known}", file=sys.stderr)
            return 1
        row = matches[0]
        if not row.get("verified"):
            print(f"{wanted} was not verified; refusing to promote it", file=sys.stderr)
            return 1
        if not (row.get("decision") or {}).get("promote"):
            print(
                f"{wanted} did not clear the noise gate; refusing to promote it",
                file=sys.stderr,
            )
            return 1
        receipt = (row.get("receipts") or [None])[0]
        if receipt is None:
            print(f"{wanted} has no receipts", file=sys.stderr)
            return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    bench = receipt.get("benchmark") or {}
    print(
        f"wrote {out_path} from {wanted}: "
        f"{bench.get('output_throughput', 0):.2f} tok/s, "
        f"TTFT {bench.get('mean_ttft_ms', 0):.0f} ms, "
        f"TPOT {bench.get('mean_tpot_ms', 0):.2f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
