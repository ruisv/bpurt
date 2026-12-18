"""Time every tile of a bpurt::ops kernel pack on the board, and write the times into its manifest.

    python3 time_pack.py <dir>/gemm_<march>.json [--iters N]

Runs `bpurt-run perf` (one run at a time, random inputs) on each graph and stores the median in
the graph's "ms": the dispatcher's estimates come from these numbers. Take the board's timing
lock first if other work may be using the BPU, and run it in performance mode.
"""
import json
import re
import subprocess
import sys
import time


def main():
    path = sys.argv[1]
    iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 100
    lines = open(path).read().splitlines()
    head = json.load(open(path))
    hbm = path[: -len(".json")] + ".hbm"
    board = subprocess.run(["bpurt-run", "info", hbm], capture_output=True, text=True).stdout
    m = re.search(r"^board: (.*)$", board, re.M)
    out = []
    for line in lines:
        s = line.strip().rstrip(",")
        if s.startswith('{"graph"'):
            g = json.loads(s)
            r = subprocess.run(["bpurt-run", "perf", hbm, "--graph", g["graph"], "--iters", str(iters),
                                "--warmup", "10"], capture_output=True, text=True)
            med = re.search(r"latency\s+ms: min ([0-9.]+)\s+median ([0-9.]+)", r.stdout + r.stderr)
            if not med:
                raise SystemExit(f"{g['graph']}: no timing in\n{r.stdout}{r.stderr}")
            g["ms"] = float(med.group(2))
            print(g["graph"], g["ms"], flush=True)
            line = line[: len(line) - len(line.lstrip())] + json.dumps(g) + ("," if line.rstrip().endswith(",") else "")
        elif s.startswith('"graphs"') and '"timed_on"' not in open(path).read():
            out.append(f' "timed_on": {json.dumps((m.group(1) if m else "?") + ", " + time.strftime("%Y-%m-%d"))},')
        out.append(line)
    open(path, "w").write("\n".join(out) + "\n")
    json.load(open(path))
    print("wrote", path, "for", head["march"])


if __name__ == "__main__":
    main()
