"""Optional provenance audit. Reads four exact ZIPs as data, executes no imported code."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from inkbench.dataset import SAMPLE, audit, read
from inkbench.experiment import run
from inkbench.pack import archive, files, replay
from tools.prepare import convert


def verify(folder):
    archives = {}
    for name in ["framecheck-crop-source.zip","Stroke-source.zip","visionbench-source.zip","uci.zip"]:
        path = folder/name
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        label = name if name != "uci.zip" else "UCI 80 original ZIP"
        assert label + " — " + found in Path("NOTICE.md").read_text()
        archives[name] = ZipFile(path)
        assert archives[name].testzip() is None
    fc = archives["framecheck-crop-source.zip"]
    assert fc.read("framecheck/LICENSE") == Path("notices/Framecheck-MIT.txt").read_bytes()
    original = fc.read("framecheck/framecheck/audit.py")
    excerpt = Path("inkbench/framecheck.py").read_bytes().split(b"RADIUS = ")[1]
    assert b"RADIUS = " + excerpt in original
    print("Framecheck excerpt and MIT notice matched")
    assert convert(folder/"uci.zip") == read(SAMPLE.read_bytes()).document
    stroke = archives["Stroke-source.zip"].read("stroke/stroke/data.py")
    for part in ("tra", "cv", "windep"):
        member = archives["uci.zip"].read("optdigits-orig."+part+".Z")
        sha = hashlib.sha256(subprocess.check_output(["gzip","-dc"], input=member)).hexdigest()
        assert sha.encode() in stroke
        print(part,sha)
    vb = archives["visionbench-source.zip"]
    raw = vb.read("visionbench/data/optdigits.json")
    ds = read(raw)
    assert ds.identity.encode() in vb.read("visionbench/data/SHA256SUMS")
    for split, ext in [("train","tra"),("test","tes")]:
        expected = archives["uci.zip"].read("optdigits."+ext).splitlines()
        for line, (label, pixels) in zip(expected, json.loads(raw)[split], strict=True):
            *counts, digit = map(int,line.split(b","))
            assert label == digit and bytes(round(255*n/16) for n in counts).hex() == pixels
    a = audit(ds)
    r, params = run(ds,a,True)
    data = archive(files(ds,a,r,params))
    assert replay(data) == r
    print("Visionbench vb-1 digest, rows, replay verified",ds.identity)
    print("Rebuilt package",hashlib.sha256(data).hexdigest())
    for view,scores in r["results"].items():
        print(view,scores["plain"]["correct"],scores["expanded"]["correct"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
