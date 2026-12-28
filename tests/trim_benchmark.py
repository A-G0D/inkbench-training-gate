"""Compare the complete loopback import path of two trusted source trees."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from .trim_inputs import frozen

FROZEN = "7ae140aa89eda6244ead1ef29c3cac23f4a5ef9a7f203823aa7b96d1d39b8b25"
BASE = "c2bb6fb0e04d66f9f58c64fe68d6d5999a076d4a"


@contextmanager
def service(path):
    proc = subprocess.Popen([sys.executable,"-m","inkbench","serve","--port","0"],
                            cwd=path,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    try:
        endpoint = proc.stdout.readline().strip()
        assert endpoint.startswith("http://127.0.0.1:")
        yield endpoint+"/import"
    finally:
        proc.terminate()
        proc.wait()


def send(url, body):
    req = Request(url,body,{"X-Inkbench":"1"})
    start = time.perf_counter_ns()
    with urlopen(req,timeout=90) as response:
        data = json.load(response)
    ms = (time.perf_counter_ns()-start)/1e6
    return data["audit"],ms


def report(issues, ids, truth):
    rows = {s:dict(tp=0,fp=0,fn=0) for s in (19,20,21,22,23,26,"target","all")}
    edges = set()
    for link in issues:
        if link["a"] in ids and link["b"].startswith("test/"):
            q = int(link["b"].split("/")[1])
            edges.add((ids[link["a"]],q))
    for q,item in enumerate(truth):
        hit = (item["parent"],q) in edges
        fp = sum(i!=item["parent"] and j==q for i,j in edges)
        side = item["side"]
        for key in ([side,"all","target"] if 20<=side<=23 else [side,"all"]):
            rows[key]["tp"] += int(hit)
            rows[key]["fn"] += int(not hit)
            rows[key]["fp"] += fp
    for r in rows.values():
        r["recall"] = r["tp"]/(r["tp"]+r["fn"])
        n = r["tp"]+r["fp"]
        r["precision"] = r["tp"]/n if n else None
    return rows,edges


def compare(path, prior):
    key,complete,batches = frozen(path)
    assert key == FROZEN
    assert hashlib.sha256((prior/"inkbench/dataset.py").read_bytes()).hexdigest() == (
        "20b202ec45c06a7d7c3c088bcbba7a1ad072472b2f0eeab93357c625078f10c5")
    result = dict(base=BASE, frozen=key, gallery=943, queries=800, negatives=942*800,
                  batch_gallery=96, batch_queries=20)
    with service(prior) as old,service(Path.cwd()) as new:
        urls = {"before":old,"after":new}
        edges = {}
        for name,url in urls.items():
            body, ids, truth = complete
            audit, ms = send(url,body)
            scores,edges[name] = report(audit["issues"],ids,truth)
            result[name] = dict(scores=scores, full_ms=ms, samples_ms=[],
                                fallback=audit["regions"].get("large_trim"))
        assert edges["before"] <= edges["after"]
        for j,(body,ids,truth) in enumerate(batches):
            for name in (["before","after"] if j%2==0 else ["after","before"]):
                audit, ms = send(urls[name],body)
                assert audit["counts"]["test"]["kept"] == 20
                result[name]["samples_ms"].append(ms)
    for name in urls:
        times = result[name]["samples_ms"]
        result[name]["median_ms"] = statistics.median(times)
        result[name]["p95_ms"] = sorted(times)[math.ceil(.95*len(times))-1]
    old,new = result["before"],result["after"]
    result["passed"] = (new["scores"]["target"]["tp"]>old["scores"]["target"]["tp"]
                        and new["scores"]["all"]["fp"]==old["scores"]["all"]["fp"]
                        and new["p95_ms"]<=old["p95_ms"]*1.25)
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
