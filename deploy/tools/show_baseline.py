import json
import sys

receipt = json.load(open(sys.argv[1]))
bench = receipt["benchmark"]
print("backend      ", receipt["backend"])
print("knobs        ", json.dumps(receipt["knobs"], sort_keys=True))
print("startup_s    ", round(receipt["startup_s"], 1))
print("completed    ", bench["completed"], "failed", bench["failed"])
print("output tok/s ", round(bench["output_throughput"], 2))
print("req/s        ", round(bench["request_throughput"], 3))
print("mean TTFT ms ", round(bench["mean_ttft_ms"], 1))
print("mean TPOT ms ", round(bench["mean_tpot_ms"], 3))
print("E2EL ms      ", round(bench["mean_e2el_ms"], 1))
print("total tok    ", bench["total_input_tokens"], "in /", bench["total_output_tokens"], "out")
