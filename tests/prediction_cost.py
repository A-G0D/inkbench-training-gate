"""Compare trusted before/after trees on one pinned CPU and the exact same banks."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

# Both versions execute their own gate code. Only trusted, fixed inputs
# enter the timed function. The complete package is verified separately.
DRIVER = """
from inkbench.dataset import SAMPLE, digest, read
from inkbench.gate import measure
import json, numpy as np, sys, zipfile

ds = read(SAMPLE.read_bytes())
with zipfile.ZipFile(sys.argv[1]) as z:
    raw = z.read("run.json")
    if digest(raw) != "acbd5cd0f8b4e84d089ec462bd268309a16906b401b82bb8915938c8679a2622":
        raise ValueError("Unexpected evaluation record")
    report = json.loads(raw)
    if ds.identity != report["dataset"]:
        raise ValueError("Wrong dataset")
    params = {}
    for key in ["expanded", "cover"]:
        bank = z.read(key+".u16")
        if digest(bank) != report["models"][key]["sha256"]:
            raise ValueError("Wrong bank")
        params[key] = np.frombuffer(bank, "<u2").reshape(-1, 65).copy()
result = measure(ds, report, params)
print(json.dumps(dict(timing=result["timing"], failures=result["failures"],
                      verdict=result["verdict"])))
"""


def benchmark(before, package):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 1:
        raise ValueError("Pin one CPU with taskset")
    roots = {"before": before, "after": Path(__file__).resolve().parents[1]}
    gate_hash = "3297e5bdce37524a7f59f0f371f0e488901eea7a0e4dc1e14b6e9f94be524c5a"
    versions = {}
    for name, root in roots.items():
        if hashlib.sha256((root/"inkbench/gate.py").read_bytes()).hexdigest() != gate_hash:
            raise ValueError("Gate changed")
        versions[name] = hashlib.sha256((root/"inkbench/experiment.py").read_bytes()).hexdigest()
    if versions["before"] != "92318c792dc7775954be12773612507f351b218039b26e510383e7a809f4edda":
        raise ValueError("Wrong baseline")
    runs = []
    for i in range(10):
        row = {}
        for name in list(roots)[::(-1 if i % 2 else 1)]:
            text = subprocess.check_output([sys.executable, "-c", DRIVER, package],
                                           cwd=roots[name], text=True)
            row[name] = json.loads(text)
            print(i, name, row[name]["timing"]["median_ratio"], row[name]["verdict"],
                  file=sys.stderr, flush=True)
        runs.append(row)
    summary = {}
    for name in roots:
        timing = [r[name]["timing"] for r in runs]
        ratios = sorted(t["median_ratio"] for t in timing)
        summary[name] = dict(passes=sum(r[name]["verdict"] == "pass" for r in runs),
                             ratio_median=median(ratios), ratio_range=[min(ratios), max(ratios)])
        for j, bank in enumerate(("rotation", "cover")):
            values = sorted(pair[j] for t in timing for pair in t["pairs_ns"])
            summary[name][bank] = dict(p50_ns=median(values),
                                       p95_ns=values[(len(values)*95-1)//100])
    return dict(cpu=cpus[0], gate_sha256=gate_hash, experiment_sha256=versions,
                runs=runs, summary=summary)


if __name__ == "__main__":
    print(json.dumps(benchmark(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()),
                     indent=2))
