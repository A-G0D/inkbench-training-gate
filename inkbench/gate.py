"""Paired predictions and policy adapted from Holdfast, MIT. See notices/."""
from fractions import Fraction
import platform
from statistics import median
from time import perf_counter_ns

from .dataset import digest, encoded, require
from .experiment import VIEWS, pool, predict

SAMPLE_PIN = "74af731d872ae7e6343e4c7b2d4035803061d4a6dcc1129140fbeb2136a968bc"
REFERENCE_PIN = "6f1f0b0fcc4fbabdc5cdf98ceb30da661a91b03d03df72d473e45bab0884070c"
PAIRS, BATCH = 17, 256
POLICY = dict(id="ink-gate-1", dataset=SAMPLE_PIN, reference=REFERENCE_PIN,
              accuracy_floor_pp=94, max_loss_pp=1, max_recall_loss_pp=5,
              max_stress_loss_pp=1, aggregate_loss_pp=0, max_ratio=1.5,
              pairs=PAIRS, batch=BATCH, warmups=3)


def latency(x, a, b):
    models = [a, b]
    batch = min(BATCH, len(x))
    for _ in range(POLICY["warmups"]):
        for bank in models:
            predict(bank, x[:batch])
    observations = []
    for i in range(PAIRS):
        start = (i * batch) % (len(x) - batch + 1)
        window = x[start:start + batch]
        times = [0, 0]
        for j in (i % 2, 1 - i % 2):
            t = perf_counter_ns()
            predict(models[j], window)
            times[j] = perf_counter_ns() - t
        require(min(times) > 0, "Timer failed")
        observations.append(times)
    return observations


def decide(report, pairs, runtime):
    """Recalculate every threshold from rebuilt predictions and raw paired timings."""
    name = report["selected"]
    result = dict(policy=POLICY, run_sha256=digest(encoded(report)), selected=name,
                  runtime=runtime, reference="expanded", verdict="block")
    if name is None:
        return dict(**result, failures=["validation.missing"], timing=None)
    require(type(pairs) is list and len(pairs) == PAIRS and all(
        type(p) is list and len(p) == 2 and all(type(x) is int and 0 < x < 2**63
                                               for x in p) for p in pairs), "Invalid latency pairs")
    failures = []
    if report["dataset"] != SAMPLE_PIN or report["models"]["expanded"]["sha256"] != REFERENCE_PIN:
        failures.append("reference.unverified")
    rows = report["results"]
    n = len(report["test"])
    a, b = rows["clean"]["expanded"], rows["clean"][name]
    if b["correct"] * 100 < POLICY["accuracy_floor_pp"] * n:
        failures.append("accuracy.floor")
    if (a["correct"] - b["correct"]) * 100 > POLICY["max_loss_pp"] * n:
        failures.append("accuracy.loss")
    for i, (left, right) in enumerate(zip(a["matrix"], b["matrix"], strict=True)):
        if (left[i] - right[i]) * 100 > POLICY["max_recall_loss_pp"] * sum(right):
            failures.append(f"recall.{i}")
    delta = {v: rows[v][name]["correct"] - rows[v]["expanded"]["correct"] for v in VIEWS}
    for view in VIEWS[1:]:
        if -delta[view] * 100 > POLICY["max_stress_loss_pp"] * n:
            failures.append("stress." + view)
    if sum(delta[v] for v in VIEWS[1:]) < 0:
        failures.append("stress.aggregate")
    ratio = median(Fraction(y, x) for x, y in pairs)
    if ratio > POLICY["max_ratio"]:
        failures.append("latency.ratio")
    result.update(verdict="block" if failures else "pass", failures=failures,
                  delta_correct=delta,
                  timing=dict(median_ratio=float(ratio), pairs_ns=pairs, batch=min(n, BATCH),
                              reference_ns=median(p[0] for p in pairs),
                              candidate_ns=median(p[1] for p in pairs)))
    return result


def measure(ds, report, params):
    winner = report["selected"]
    pairs = None
    if winner:
        queries = pool(ds.pixels[ds.indices("test")])
        pairs = latency(queries, params["expanded"], params[winner])
    return decide(report, pairs, dict(python=platform.python_version(),
                                      system=platform.system(), machine=platform.machine()))
