"""A frozen validation-only workload. No classifier data are changed."""
import hashlib
import json
import random

from inkbench.dataset import SAMPLE, read
import numpy as np
from PIL import Image


def workload():
    ds = read(SAMPLE.read_bytes())
    assert ds.identity == "74af731d872ae7e6343e4c7b2d4035803061d4a6dcc1129140fbeb2136a968bc"
    # First 100 reserved for the old regression only. Use the remaining validation
    # images as same-collection distractors. Random disjoint parents for each stratum.
    gallery = ds.pixels[ds.indices("val")[100:]]
    rng = random.Random(173429)
    parents = rng.sample(range(len(gallery)), 600)
    groups = ["shifted","corner","rectangular","bilinear","outside","control"]
    queries, truth = [], []
    for j,i in enumerate(parents):
        kind = groups[j//100]
        mode = Image.Resampling.LANCZOS
        if kind == "control":
            box = (3,3,29,29)
        else:
            w = rng.randint(24,30)
            h = w
            if kind == "rectangular":
                h = w + (2 if w < 26 else -2)
            if kind == "outside":
                w = h = rng.randint(20,23)
            if kind == "bilinear":
                mode = Image.Resampling.BILINEAR
            while True:
                x,y = rng.randint(0,32-w),rng.randint(0,32-h)
                if kind == "corner":
                    x,y = rng.choice([0,32-w]),rng.choice([0,32-h])
                box = (x,y,x+w,y+h)
                if (x*2 != 32-w or y*2 != 32-h) and box != (1,4,27,30):
                    break
        im = Image.fromarray(gallery[i]).crop(box).resize((32,32),mode)
        queries.append(np.asarray(im))
        truth.append(dict(parent=i, stratum=kind, box=list(box), filter=mode.name))
    pixels = np.concatenate([gallery,queries])
    key = hashlib.sha256(pixels.tobytes()+json.dumps(truth,sort_keys=True).encode()).hexdigest()
    return pixels,truth,key


if __name__ == "__main__":
    print(workload()[2])
