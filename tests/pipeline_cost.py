"""Measure both CLI pipelines in alternating order on Linux. Use trusted source trees only."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

# Time from just before application import through return from CLI main.
# Excludes interpreter startup, process teardown, profile output and temp cleanup.
DRIVER = """
import resource, sys, time
t = time.perf_counter_ns()
from inkbench.__main__ import main
folder = sys.argv[1]
for stage in ["cold", "warm"]:
    if stage == "warm":
        t = time.perf_counter_ns()
    sys.argv = ["inkbench", "run", "--quarantine", "-o", folder+"/"+stage+".zip"]
    status = main() or 0
    elapsed = time.perf_counter_ns() - t
    assert status in (0,1)
    print("SAMPLE",stage,elapsed,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status)
"""


def profile(original, pairs=5):
    roots = {"original": original, "integrated": Path(__file__).resolve().parents[1]}
    samples = []
    for i in range(pairs):
        names = list(roots)
        if i % 2:
            names.reverse()
        for name in names:
            with tempfile.TemporaryDirectory() as temp:
                stdout = subprocess.check_output([sys.executable, "-c", DRIVER, temp],
                                                 cwd=roots[name], text=True)
                hashes = [x.split()[-1] for x in stdout.splitlines() if x.startswith("Package SHA-256 ")]
                if name == "original":
                    assert hashes == ["1209dbd55714f61210610f8ba854e9b452f8723599a069c66182a8fa378f8a23"] * 2
                readings = [x.split() for x in stdout.splitlines() if x.startswith("SAMPLE ")]
                assert len(readings) == 2
                for (_, stage, ns, rss, status), sha in zip(readings, hashes, strict=True):
                    samples.append(dict(pair=i, pipeline=name, stage=stage, ns=int(ns),
                                        peak_kib=int(rss), exit=int(status), package=sha))
                    print(name, stage, ns, rss, status, file=sys.stderr, flush=True)
    summary = {}
    for name in roots:
        summary[name] = {}
        for stage in ("cold", "warm"):
            rows = [r for r in samples if r["pipeline"] == name and r["stage"] == stage]
            times = [r["ns"] for r in rows]
            summary[name][stage] = dict(p50_ns=statistics.median(times),
                                        p95_ns=sorted(times)[(95*len(times)-1)//100],
                                        peak_kib=max(r["peak_kib"] for r in rows))
    return dict(summary=summary, samples=samples)


if __name__ == "__main__":
    print(json.dumps(profile(Path(sys.argv[1]).resolve()), indent=2))
