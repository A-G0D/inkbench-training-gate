"""Run paired matcher comparisons in fresh Linux processes."""
from collections import Counter
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

from inkbench import framecheck, regions
from inkbench.dataset import RADIUS
from tests.frozen_crops import workload
import PIL
from PIL import Image
import numpy as np

FROZEN = "86f5a9e2a964b8cf81255004d0d8a8525dfca12028399f60ac9d31a19baa8bba"


def metrics(pairs, truth, size):
    positives = Counter(row["stratum"] for row in truth)
    rows = {k:dict(tp=0,fp=0,fn=count) for k,count in positives.items()}
    for i,j in pairs:
        if i < size <= j:
            item = truth[j-size]
            row = rows[item["stratum"]]
            if i == item["parent"]:
                row["tp"] += 1
                row["fn"] -= 1
            else:
                row["fp"] += 1
    rows["all"] = {k:sum(x[k] for x in rows.values()) for k in ("tp","fp","fn")}
    for r in rows.values():
        r["recall"] = r["tp"]/(r["tp"]+r["fn"])
        n = r["tp"]+r["fp"]
        r["precision"] = r["tp"]/n if n else None
    return rows


def measure(mode, profile=False):
    pixels, truth, key = workload()
    assert key == FROZEN
    size = len(pixels)-len(truth)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if profile:
        tracemalloc.start()
    start = time.perf_counter()
    desc = [framecheck.describe(Image.fromarray(x)) for x in pixels]
    matches, _ = framecheck.crop_lookup(desc,RADIUS)
    info = {}
    if mode == "regions":
        extra, info = regions.search(pixels,matches)
        matches.update(extra)
    elapsed = time.perf_counter()-start
    if profile:
        peak_bytes = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return dict(traced_peak_bytes=peak_bytes, metrics=metrics(matches, truth, size))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(seconds=elapsed, peak_kib=peak, prior_peak_kib=before,
                search=info, metrics=metrics(matches, truth, size))


def compare():
    result = dict(frozen=FROZEN, python=platform.python_version(), pillow=PIL.__version__,
                  numpy=np.__version__, gallery=846, queries=600, negatives=600*845)
    modes = ["legacy", "regions"]
    for k in modes:
        result[k] = dict(measurements=[])
    for i in range(3):
        for mode in (modes if i%2==0 else modes[::-1]):
            raw = subprocess.check_output([sys.executable,"-m","tests.benchmark",mode])
            row = json.loads(raw)
            for key in ("metrics","search"):
                value = row.pop(key)
                assert result[mode].setdefault(key,value)==value
            result[mode]["measurements"].append(row)
    for k in modes:
        trace = json.loads(subprocess.check_output([sys.executable,"-m","tests.benchmark",k,"memory"]))
        assert trace["metrics"] == result[k]["metrics"]
        result[k]["traced_peak_bytes"] = trace["traced_peak_bytes"]
        runs = result[k]["measurements"]
        result[k]["median_seconds"] = statistics.median(x["seconds"] for x in runs)
        result[k]["median_peak_kib"] = statistics.median(x["peak_kib"] for x in runs)
    return result


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1], len(sys.argv)>2) if len(sys.argv)>1 else compare(), indent=2))
