import json
import sys

p = json.load(open(sys.argv[1]))
print("schema       ", p["schema"])
print("backend      ", p["backend"], "| promotion_authorized", p["promotion_authorized"])
print("promoted     ", p["promoted"], "|", p["promotion_reason"])
print("papers       ", p["papers"])
print("config       ", json.dumps(p["config"], sort_keys=True))
print()


def row(name, r):
    b = r.get("benchmark") or {}
    print(
        f"  {name:<24} tpot={b.get('mean_tpot_ms', 0):8.2f}ms "
        f"ttft={b.get('mean_ttft_ms', 0):9.1f}ms "
        f"out={b.get('output_throughput', 0):7.2f}tok/s "
        f"ok={b.get('completed', 0)}/{b.get('completed', 0) + b.get('failed', 0)}"
    )


print("baseline:")
row("baseline", p["baseline"])
print("\ncandidates:")
for c in p["candidates"]:
    cand = c["candidate"]
    print(f"[{cand['id']}] origin={cand['origin']}")
    print(f"  knobs={json.dumps(cand['knobs'], sort_keys=True)}")
    print(f"  verified={c['verified']} | {c['decision'].get('reason')}")
    if "relative_gain" in c["decision"]:
        print(f"  relative_gain={c['decision']['relative_gain']:.2%}")
    for i, r in enumerate(c.get("receipts") or []):
        row(f"run{i + 1}", r)
    if c.get("error"):
        print(f"  error={c['error'][:160]}")
    print()

if p.get("final_retest"):
    f = p["final_retest"]
    print(f"final retest of {f['candidate_id']} (fresh_process={f['fresh_process']}):")
    print(f"  verified={f['verified']} | {f['decision'].get('reason')}")
    if "relative_gain" in f["decision"]:
        print(f"  relative_gain={f['decision']['relative_gain']:.2%}")
    for i, r in enumerate(f.get("receipts") or []):
        row(f"retest{i + 1}", r)
else:
    print("final retest: none")

print("\ntime model:", json.dumps(p["time_model"], sort_keys=True)[:300])
print("experience:", p["experience"])
