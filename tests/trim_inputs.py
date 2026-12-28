"""Freeze audit inputs from the unused 32px UCI wdep partition."""
import hashlib
import random
import subprocess
import sys
import zipfile
from pathlib import Path

from inkbench.dataset import SAMPLE, encoded, read
from tools.prepare import EXPECTED
from PIL import Image


def gallery(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED
    with zipfile.ZipFile(path) as z:
        raw = subprocess.check_output(["gzip","-dc"],input=z.read("optdigits-orig.wdep.Z"))
    assert hashlib.sha256(raw).hexdigest() == "c2fb3a4024490dc12f07eea2ee4b51c39110ad16c1f908e616ba5c7adce1239c"
    lines = raw.splitlines()[21:]
    rows = []
    for i in range(0,len(lines),33):
        px = b"".join(lines[i:i+32]).replace(b"0",b"\x00").replace(b"1",b"\xff")
        rows.append([int(lines[i+32]),px.hex()])
    originals = {row[1] for row in rows}
    assert len(originals) == len(rows) == 943
    assert originals.isdisjoint(x.tobytes().hex() for x in read(SAMPLE.read_bytes()).pixels)
    return rows


def document(rows, selected, queries):
    # Assign the gallery across two schema fields. Only the audit endpoint is used.
    val = [next(i for i in selected if rows[i][0] == digit) for digit in range(10)]
    train = [i for i in selected if i not in val]
    meta = read_meta()
    content = encoded(dict(meta,train=[rows[i] for i in train],val=[rows[i] for i in val],
                           test=[row for row,item in queries]))
    return content, {**{f"train/{n}":i for n,i in enumerate(train)},
                     **{f"val/{n}":i for n,i in enumerate(val)}}, [item for row,item in queries]


def read_meta():
    return dict(schema="ink-1",name="Large trim QA",side=32,license="CC-BY-4.0",
                source="https://doi.org/10.24432/C50P49",
                split="Audit only. All images from wdep. Never use for training or recognition scores.",
                credit="E. Alpaydin and C. Kaynak (1998), UCI Optical Recognition of Handwritten Digits. Binary pixels scaled and cropped. https://creativecommons.org/licenses/by/4.0/")


def frozen(path):
    rows = gallery(path)
    rng = random.Random(614309)
    by_digit = [[i for i,r in enumerate(rows) if r[0]==d] for d in range(10)]
    for ids in by_digit:
        rng.shuffle(ids)
    batches, all_queries = [], []
    for repeat in range(40):
        parents = [ids[2*repeat+k] for ids in by_digit for k in range(2)]
        rng.shuffle(parents)
        queries = []
        for j,i in enumerate(parents):
            side = 20+j%4 if j<16 else (26 if j<18 else 19)
            mode = ("LANCZOS","BICUBIC","BILINEAR")[(repeat+j)%3]
            x,y = [rng.randrange(33-side) for _ in range(2)]
            box = [x,y,x+side,y+side]
            label,raw = rows[i]
            source = Image.frombytes("L",(32,32),bytes.fromhex(raw))
            query = source.crop(box).resize((32,32),Image.Resampling[mode])
            queries.append(([label,query.tobytes().hex()],dict(parent=i,box=box,side=side,mode=mode)))
        others = [i for i in range(len(rows)) if i not in parents]
        selected = parents + rng.sample(others,76)
        rng.shuffle(selected)
        batches.append(document(rows,selected,queries))
        all_queries.extend(queries)
    assert len({t["parent"] for _,t in all_queries}) == 800
    complete = document(rows,range(len(rows)),all_queries)
    key = hashlib.sha256()
    for body,ids,truth in [complete]+batches:
        key.update(body)
        key.update(encoded([ids,truth]))
    return key.hexdigest(),complete,batches


if __name__ == "__main__":
    print(frozen(Path(sys.argv[1]))[0])
