"""Bounded inverse crop search for interpolated 32px digit images."""
from collections import defaultdict

import numpy as np
from PIL import Image

SHAPES = tuple((w,h) for w in range(24,31) for h in range(24,31)
               if abs(w-h) in (0,2))
BUCKET = 8
LIMIT = 24
MAX_MAE = 3
FILTERS = (Image.Resampling.LANCZOS, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC)


def plan():
    # Under every supported translation the central 16px square survives.
    # Sample each original pixel center at its nearest resized coordinate.
    coords, boxes = [], []
    for w,h in SHAPES:
        for y in range(33-h):
            for x in range(33-w):
                ys = ((np.arange(8,24)-y+.5)*32/h).astype(int)
                xs = ((np.arange(8,24)-x+.5)*32/w).astype(int)
                coords.append(ys[:,None]*32+xs[None,:])
                boxes.append((x,y,x+w,y+h))
    return np.array(coords), boxes


def quadrants(patches):
    """Encode TL, TR, BL, BR as four independent 64-bit anchors."""
    blocks = (patches >= 128).reshape(-1,2,8,2,8).transpose(0,1,3,2,4)
    return np.packbits(blocks.reshape(-1,4,64), axis=-1).view("<u8").reshape(-1,4)


def candidates(query, coords, index):
    votes = defaultdict(int)
    keys = quadrants(query.ravel()[coords])
    for n,row in enumerate(keys.tolist()):
        for corner,code in enumerate(row):
            for source in index.get((corner,code),()):
                votes[(source,n)] += 1
    return sorted(((-v,i,n) for (i,n),v in votes.items() if v>=2))[:LIMIT]


def search(pixels, existing):
    """Return additional verified edges without overriding legacy evidence."""
    info = dict(shapes=len(SHAPES), positions=0, bucket=BUCKET, shortlist=LIMIT,
                max_mae=MAX_MAE, queries=0, verified=0, added=0)
    hits = {}
    if pixels.shape[1:] != (32,32):
        return hits, info
    queries = np.flatnonzero(((pixels>0) & (pixels<255)).any(axis=(1,2)))
    info["queries"] = len(queries)
    if not len(queries):
        return hits, info
    coords, boxes = plan()
    info["positions"] = len(boxes)
    index = defaultdict(list)
    for i,keys in enumerate(quadrants(pixels[:,8:24,8:24]).tolist()):
        for corner,code in enumerate(keys):
            if 4 <= code.bit_count() <= 60:
                ids = index[(corner,code)]
                if len(ids) <= BUCKET:
                    ids.append(i)
    index = {k:v for k,v in index.items() if len(v) <= BUCKET}
    for q in queries.tolist():
        target = pixels[q].astype(np.int16)
        for neg_votes,i,n in candidates(pixels[q],coords,index):
            pair = (min(i,q),max(i,q))
            if i == q or pair in existing:
                continue
            x,y,r,b = boxes[n]
            patch = Image.fromarray(pixels[i,y:b,x:r])
            info["verified"] += 1
            for mode in FILTERS:
                rendered = np.asarray(patch.resize((32,32),mode))
                error = int(np.abs(target-rendered).sum())
                if error <= MAX_MAE*1024:
                    hit = (error,neg_votes,i,n,mode.name)
                    hits[pair] = min(hit,hits.get(pair,hit))
                if error == 0:
                    break
    info["added"] = len(hits)
    return {pair:dict(mae=err/1024, votes=-votes, source=i, box=boxes[n], filter=mode)
            for pair,(err,votes,i,n,mode) in hits.items()}, info
