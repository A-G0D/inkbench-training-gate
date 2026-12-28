"""Real sample checks. Run with python -m tests.acceptance RUN.zip."""
import hashlib
import json
from fractions import Fraction
from statistics import median
import sys
import zipfile
from collections import Counter
from pathlib import Path

from inkbench.dataset import SAMPLE, RADIUS, read
from inkbench import framecheck as fc, regions
from PIL import Image
import numpy as np


def crop_probes(ds):
    # Controlled pairs from validation, independent of the test cases and the search index.
    originals = [Image.fromarray(ds.pixels[i]) for i in ds.indices("val")[:100]]
    source = [fc.describe(x) for x in originals]
    out = {}
    for label,box in [("center",(3,3,29,29)), ("asymmetric",(1,4,27,30))]:
        queries = [fc.describe(x.crop(box).resize((32,32), Image.Resampling.LANCZOS))
                   for x in originals]
        full, bank = Counter(), Counter()
        hits, _ = fc.crop_lookup(source+queries, RADIUS)
        for i,(parent,windows) in enumerate(source):
            for j,(q,crops) in enumerate(queries):
                k = "same_row" if i==j else "other_row"
                d = (q ^ parent).bit_count()
                full[k] += int(d <= RADIUS)
                best = min([d]+[(q^p).bit_count() for p in windows]+
                            [(parent^p).bit_count() for p in crops])
                bank[k] += int(best <= RADIUS)
                assert ((i,100+j) in hits) == (best <= RADIUS)
        extra, _ = regions.search(np.stack([np.asarray(x) for x in originals] + [
            np.asarray(x.crop(box).resize((32,32), Image.Resampling.LANCZOS))
            for x in originals]), hits)
        improved = bank.copy()
        for i,j in extra:
            if i < 100 <= j:
                improved["same_row" if i == j-100 else "other_row"] += 1
        out[label] = dict(whole=dict(full), crop=dict(bank), regions=dict(improved))
    return out


def compare_original(package, original):
    assert hashlib.sha256(original.read_bytes()).hexdigest() == (
        "1209dbd55714f61210610f8ba854e9b452f8723599a069c66182a8fa378f8a23")
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(package) as new:
        for member in ("plain.u16", "expanded.u16", "dataset.json"):
            assert old.read(member) == new.read(member)
        a = json.loads(new.read("audit.json"))
        assert a.pop("constant") == [] and a == json.loads(old.read("audit.json"))
        before, after = (json.loads(z.read("run.json")) for z in (old, new))
        for field in ("train", "val", "test", "labels"):
            assert before[field] == after[field]
        for name in ("plain", "expanded"):
            assert before["models"][name]["validation"] == after["models"][name]["validation"]
        for v, row in before["results"].items():
            for name in ("plain", "expanded", "paired"):
                assert row[name] == after["results"][v][name]


def verify(path):
    ds = read(SAMPLE.read_bytes())
    with zipfile.ZipFile(path) as z:
        assert z.read("dataset.json") == ds.document
        a = json.loads(z.read("audit.json"))
        r = json.loads(z.read("run.json"))
        y = ds.labels[-1797:]
        assert r["test"] == [f"test/{i}" for i in range(1797)] and y.tolist() == r["labels"]
        assert len(set(a["excluded"])) == 68
        assert len(r["train"]) == 1880 and len(r["val"]) == 932
        assert not set(a["excluded"]).intersection(r["train"]+r["val"]+r["test"])
        assert r["train"] == [f"train/{i}" for i in range(1934) if f"train/{i}" not in a["excluded"]]
        assert r["selected"] == r["selection"]["selected"] == "cover"
        selection = r["selection"]
        assert selection["train"] == r["train"] and selection["val"] == r["val"]
        assert selection["labels"] == ds.labels[ds.indices("val", a["excluded"])].tolist()
        validation = {}
        for key, model in selection["models"].items():
            assert model["vectors"] <= 7520
            correct = {v:sum(x == t for x, t in zip(rec["predictions"], selection["labels"], strict=True))
                       for v, rec in model["views"].items()}
            assert correct["clean"] == model["validation"]["correct"]
            assert sum(correct.values()) - correct["clean"] == model["stress_correct"]
            validation[key] = correct
        assert max(selection["order"], key=lambda k:selection["models"][k]["stress_correct"]) == "cover"
        gate = json.loads(z.read("gate.json"))
        assert gate["run_sha256"] == hashlib.sha256(z.read("run.json")).hexdigest()
        times = gate["timing"]["pairs_ns"]
        assert len(times) == 17 and all(min(pair)>0 for pair in times)
        ratio = median(Fraction(b,a) for a,b in times)
        assert float(ratio) == gate["timing"]["median_ratio"]
        # All other thresholds are independently satisfied on this fixed sample.
        assert gate["failures"] == ([] if ratio <= 1.5 else ["latency.ratio"])
        assert gate["verdict"] == ("pass" if ratio <= 1.5 else "block")
        train = ds.pixels[ds.indices("train", a["excluded"])].copy()
        train[:,13:19,13:19] = 0
        stored = np.frombuffer(z.read("cover.u16"), dtype="<u2").reshape(-1, 65)
        assert stored[:5640].tobytes() == z.read("expanded.u16")
        assert np.array_equal(stored[5640:,0], stored[:1880,0])
        assert np.array_equal(stored[5640:,1:], train.reshape(1880,8,4,8,4).sum((2,4)).reshape(-1,64))
        stats = {}
        for v, expected in {"clean":[1743,1744,1742],"tilt12":[1672,1735,1733],"tilt24":[1297,1736,1736],
                            "mask":[1405,1372,1719]}.items():
            row = r["results"][v]
            stats[v] = dict(paired=row["paired"])
            for model,correct in zip(["plain","expanded","cover"],expected,strict=True):
                scores = row[model]
                pred = scores["predictions"]
                table = np.zeros((10,10), int)
                for target, guess in zip(y,pred,strict=True):
                    table[target,guess] += 1
                assert table.tolist() == scores["matrix"]
                assert correct == np.trace(table) == scores["correct"]
                assert scores["accuracy"] == correct/1797
                stats[v][model] = correct
                # Brute-force integer oracle for sampled test rows against the exported model.
                stored = np.frombuffer(z.read(model+".u16"),dtype="<u2").reshape(-1,65)
                for i in range(0,1797,53):
                    x = ds.pixels[-1797+i].copy()
                    if v=="mask":
                        x[12:20,12:20] = 0
                    elif v.startswith("tilt"):
                        x = np.asarray(Image.fromarray(x).rotate((-1)**i * int(v[4:]),
                                                               resample=Image.Resampling.BILINEAR))
                    q = np.array([int(x[a:a+4,b:b+4].sum()) for a in range(0,32,4) for b in range(0,32,4)])
                    nn = ((q-stored[:,1:])**2).sum(1).argmin()
                    assert nn == scores["nearest"][i] and pred[i] == stored[nn,0]
            assert row["paired"]["gained"]-row["paired"]["lost"] == expected[1]-expected[0]
            l = np.array(row["expanded"]["predictions"]) == y
            c = np.array(row["cover"]["predictions"]) == y
            changes = dict(gained=int((c & ~l).sum()), lost=int((l & ~c).sum()))
            assert row["vs_reference"] == changes
            assert changes["gained"] - changes["lost"] == gate["delta_correct"][v]
            stats[v]["vs_reference"] = changes
            if v == "clean":
                for digit in range(10):
                    m = y == digit
                    assert (l[m].sum()-c[m].sum())*100 <= 5*m.sum()
    return dict(test_correct=stats, controlled_crops=crop_probes(ds), dataset=ds.identity,
                validation=validation, gate=gate, package=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) > 2:
        compare_original(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,sort_keys=True))
