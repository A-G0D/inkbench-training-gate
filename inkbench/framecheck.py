"""Perceptual search excerpt from Framecheck audit.py. See notices/Framecheck-MIT.txt."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from PIL import Image

RADIUS = 6
SPLITS = ("train", "val", "test", "unsplit")
BASIS = np.cos(np.pi / 32 * np.outer(np.arange(8), np.arange(32) + 0.5))


def phash(im):
    gray = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = BASIS @ np.asarray(gray, dtype=float) @ BASIS.T
    # Remove floating noise on solids and repeated patterns.
    low = low.round(7)
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


# Insets as percentages of frame dimensions, ordered left, top, right, bottom.
# Six center trims and four diagonal translations at each of two scales.
WINDOWS = tuple((t, t, t, t) for t in (2.5, 5, 7.5, 10, 12.5, 15)) + tuple(
    (t + x, t + y, t - x, t - y) for t in (5, 10) for x in (-2, 2) for y in (-2, 2)
)


def describe(im):
    """Keep the original full-frame descriptor. Limit the cost of extra views."""
    full = phash(im)
    if min(im.size) < 32:
        return full, ()
    gray = im.convert("L")
    gray.thumbnail((320, 320), Image.Resampling.LANCZOS)
    w, h = gray.size
    if min(w, h) < 32:
        return full, ()
    views = []
    for l, t, r, b in WINDOWS:
        box = (
            round(w * l / 100),
            round(h * t / 100),
            w - round(w * r / 100),
            h - round(h * b / 100),
        )
        views.append(phash(gray.crop(box)))
    return full, tuple(views)


def bands(value, radius):
    for k in range(radius + 1):
        a, b = 64 * k // (radius + 1), 64 * (k + 1) // (radius + 1)
        yield k, (value >> a) & ((1 << (b - a)) - 1)


def crop_lookup(descriptors, radius=RADIUS):
    """Search full/full and both directions of full/window, never window/window.

    Prefer the full frame when it qualifies. For crop-only matches record the
    minimum distance with deterministic source and window tie-breaks.
    """
    full = [x[0] for x in descriptors]
    pairs, checks = lookup(full, radius)
    result = {
        pair: ((full[pair[0]] ^ full[pair[1]]).bit_count(), -1, -1) for pair in pairs
    }
    buckets = defaultdict(list)
    for j, value in enumerate(full):
        for key in bands(value, radius):
            buckets[key].append(j)
    for i, (_, views) in enumerate(descriptors):
        for n, value in enumerate(views):
            candidates = set()
            for key in bands(value, radius):
                candidates.update(buckets.get(key, ()))
            for j in candidates:
                if i == j:
                    continue
                pair = (i, j) if i < j else (j, i)
                if pair in pairs:
                    continue
                checks += 1
                d = (value ^ full[j]).bit_count()
                if d <= radius:
                    hit = (d, i, n)
                    result[pair] = min(result.get(pair, hit), hit)
    return result, checks


def brute(hashes, radius=RADIUS):
    return {
        (i, j)
        for i, j in combinations(range(len(hashes)), 2)
        if (hashes[i] ^ hashes[j]).bit_count() <= radius
    }


def lookup(hashes, radius=RADIUS):
    """At most r differing bits implies at least one unchanged band out of r+1."""
    buckets = defaultdict(list)
    pairs = set()
    checks = 0
    for i, value in enumerate(hashes):
        candidates = set()
        for key in bands(value, radius):
            bucket = buckets[key]
            candidates.update(bucket)
            bucket.append(i)
        checks += len(candidates)
        pairs.update(
            (j, i) for j in candidates if (hashes[j] ^ value).bit_count() <= radius
        )
    return pairs, checks


