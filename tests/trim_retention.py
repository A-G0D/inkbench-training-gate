"""Replay both earlier crop suites without changing the frozen matcher baselines."""
import json
from inkbench import framecheck, regions, large_trim
from inkbench.dataset import RADIUS, SAMPLE, read
from tests.benchmark import metrics, FROZEN
from tests.frozen_crops import workload
from PIL import Image
import numpy as np


def compare(pixels, truth, size):
    descriptors = [framecheck.describe(Image.fromarray(x)) for x in pixels]
    hashes,_ = framecheck.crop_lookup(descriptors,RADIUS)
    regional,_ = regions.search(pixels,hashes)
    fallback,_ = large_trim.search(pixels,hashes,regional)
    before = set(hashes) | set(regional)
    assert not before.intersection(fallback)
    old = metrics(before,truth,size)
    new = metrics(before.union(fallback),truth,size)
    assert old["all"]["fp"] == new["all"]["fp"] == 0
    return dict(before=old,after=new)


def replay():
    pixels, truth, key = workload()
    assert key == FROZEN
    previous = compare(pixels,truth,846)
    assert previous["before"]["all"]["tp"] == 460
    ds = read(SAMPLE.read_bytes())
    parents = ds.pixels[ds.indices("val")[:100]]
    queries = np.stack([np.asarray(Image.fromarray(p).crop((1,4,27,30)).resize(
        (32,32),Image.Resampling.LANCZOS)) for p in parents])
    old = compare(np.concatenate([parents,queries]),
                  [dict(parent=i,stratum="asymmetric") for i in range(100)],100)
    assert old["before"]["all"]["tp"] == old["after"]["all"]["tp"] == 98
    return dict(frozen600=previous, asymmetric100=old)


if __name__ == "__main__":
    print(json.dumps(replay(),indent=2))
