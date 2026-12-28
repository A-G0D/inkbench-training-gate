"""Conservative second pass for interpolated squares cut from binary digits."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image

from .regions import FILTERS

SIDES = (20,21,22,23)
MAX_BUCKET = 8
MAX_PROPOSALS = 12


@lru_cache(maxsize=1)
def placements():
    # Even at 20px and maximum translation, [12:20,12:20] is still present.
    samples, boxes = [], []
    for side in SIDES:
        for y in range(33-side):
            for x in range(33-side):
                ys = ((np.arange(12,20)-y+.5)*32/side).astype(int)
                xs = ((np.arange(12,20)-x+.5)*32/side).astype(int)
                samples.append(ys[:,None]*32+xs[None,:])
                boxes.append((x,y,x+side,y+side))
    coords = np.asarray(samples,dtype=np.uint16)
    coords.setflags(write=False)
    return coords,tuple(boxes)


def anchors(blocks):
    bits = (blocks >= 128).reshape(-1,64)
    return np.packbits(bits,axis=1).view("<u8").ravel().tolist()


def search(pixels, existing, regional):
    """Only unmatched interpolated targets. Require pixel-exact forward rendering."""
    stats = dict(sides=SIDES, queries=0, verified=0, added=0, capped=0,
                 max_proposals=MAX_PROPOSALS, max_bucket=MAX_BUCKET)
    found = {}
    if pixels.shape[1:] != (32,32):
        return found,stats
    binary = ((pixels==0)|(pixels==255)).all(axis=(1,2))
    if binary.all() or not binary.any():
        return found,stats
    resolved = {i+j-hit["source"] for (i,j),hit in regional.items()}
    coords, boxes = placements()
    index = defaultdict(list)
    for i,code in enumerate(anchors(pixels[:,12:20,12:20])):
        if binary[i] and 0 < code.bit_count() < 64:
            bucket = index[code]
            if len(bucket) <= MAX_BUCKET:
                bucket.append(i)
    index = {k:v for k,v in index.items() if len(v) <= MAX_BUCKET}
    for q in np.flatnonzero(~binary).tolist():
        if q in resolved:
            continue
        stats["queries"] += 1
        keys = anchors(pixels[q].ravel()[coords])
        proposals = ((i,n) for n,key in enumerate(keys) for i in index.get(key,()))
        target = pixels[q].tobytes()
        checked = 0
        for i,n in proposals:
            pair = min(i,q),max(i,q)
            if pair in existing or pair in regional or pair in found:
                continue
            if checked >= MAX_PROPOSALS:
                stats["capped"] += 1
                break
            checked += 1
            stats["verified"] += 1
            x,y,r,b = boxes[n]
            patch = Image.fromarray(pixels[i,y:b,x:r])
            for mode in FILTERS:
                if patch.resize((32,32),mode).tobytes() == target:
                    found[pair] = dict(method="large-trim",source=i,box=boxes[n],
                                       filter=mode.name,mae=0.0)
                    break
    stats["added"] = len(found)
    return found,stats
