"""Public digit manifests and deterministic split hygiene."""
import gzip
import hashlib
import io
import json
import re
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import framecheck as fc, regions, large_trim

SAMPLE = Path(__file__).resolve().parents[1] / "data/optdigits.json.gz"
LIMIT = 14_000_000
SPLITS = ("train", "val", "test")  # increasing priority for preservation
RADIUS = 2


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "Duplicate JSON key")
    return dict(pairs)


@dataclass(frozen=True)
class Dataset:
    meta: dict
    identity: str
    document: bytes
    ids: list
    pixels: np.ndarray
    labels: np.ndarray
    groups: dict

    def indices(self, split, excluded=()):
        skip = set(excluded)
        return [i for i, k in enumerate(self.ids) if k.startswith(split + "/") and k not in skip]


def read(raw):
    require(len(raw) <= LIMIT, "File too large")
    try:
        if raw.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                raw = f.read(LIMIT + 1)
        require(len(raw) <= LIMIT, "Expanded file too large")
        obj = json.loads(raw.decode("utf8"), object_pairs_hook=unique)
    except (OSError, zlib.error, EOFError, RecursionError, UnicodeError, json.JSONDecodeError) as e:
        raise ValueError("Invalid JSON or gzip") from e
    require(type(obj) is dict and obj.get("schema") in ("ink-1", "vb-1"), "Expected ink-1 or vb-1")
    native = obj["schema"] == "ink-1"
    splits = SPLITS if native else ("train", "test")
    lengths = dict(name=48, credit=450, source=300, split=220)
    fields = {"side", "schema", "license", *lengths, *splits}
    if native and "groups" in obj:
        fields.add("groups")
    require(set(obj) == fields, "Unexpected or missing manifest fields")
    for k, n in lengths.items():
        v = obj[k]
        require(type(v) is str and v.strip() and v.isprintable() and len(v) <= n, f"Invalid {k}")
    require(obj["license"] in ("CC-BY-4.0", "CC0-1.0"), "Use CC-BY-4.0 or CC0-1.0 data")
    side = obj["side"]
    require(type(side) is int and side in ((32,) if native else (8, 16)), "Unsupported side")
    ids, pixels, labels = [], [], []
    classes = None
    for s in splits:
        rows = obj[s]
        require(type(rows) is list and 2 <= len(rows) <= (5000 if s == "train" else 2000),
                f"Invalid {s} size")
        digits = set()
        for i, row in enumerate(rows):
            key = f"{s}/{i}"
            require(type(row) is list and len(row) == 2, f"Invalid row {key}")
            y, x = row
            require(type(y) is int and 0 <= y <= 9, f"Invalid digit {key}")
            require(type(x) is str and len(x) == 2 * side**2 and re.fullmatch("[0-9a-f]+", x),
                    f"Invalid pixels {key}")
            ids.append(key)
            pixels.append(bytes.fromhex(x))
            labels.append(y)
            digits.add(y)
        if classes is None:
            classes = digits
        require(digits == classes and len(digits) >= 2, "Need matching classes in every split")
    groups = obj.get("groups", {})
    require(type(groups) is dict and groups.keys() <= set(ids) and all(
        type(g) is str and g.isprintable() and g.strip() and len(g) <= 64 for g in groups.values()),
        "Invalid groups")
    doc = encoded(obj)
    require(len(doc) <= LIMIT, "Canonical file too large")
    meta = {k: obj[k] for k in fields if k not in (*SPLITS, "groups")}
    images = np.frombuffer(b"".join(pixels), dtype=np.uint8).reshape(-1, side, side)
    return Dataset(meta, digest(doc), doc, ids, images, np.array(labels), groups)


def audit(ds):
    """Protect held-out rows even if a related training example must be lost."""
    desc = [fc.describe(Image.fromarray(x)) for x in ds.pixels]
    # Avoid quadratic work for pathological, nearly uniform manifests.
    buckets = Counter(k for full, _ in desc for k in fc.bands(full, RADIUS))
    require(sum(n*n for n in buckets.values()) < 2_000_000, "Too many repeated frames")
    matches, _ = fc.crop_lookup(desc, RADIUS)
    additions, regional = regions.search(ds.pixels, matches)
    extra, regional["large_trim"] = large_trim.search(ds.pixels, matches, additions)
    additions.update(extra)
    regional["added"] = len(additions)
    for pair, hit in additions.items():
        matches[pair] = (None, hit["source"], -1)
    require(len(matches) <= 10000, "Too many similar frames to review")
    issues, exclude, conflicts = [], set(), []
    flat = [ds.ids[i] for i, x in enumerate(ds.pixels) if x.max() == x.min()]
    if flat:
        conflicts.append(f"Constant frames ({len(flat)}), first at {flat[0]}")
    by_group = {}
    for i, key in enumerate(ds.ids):
        if key in ds.groups:
            by_group.setdefault(ds.groups[key], []).append(i)
    # IDs are in ascending split priority. Connect each group to its last member.
    for group in sorted(by_group):
        members = by_group[group]
        for i in members[:-1]:
            matches.setdefault((i, members[-1]), (None, -1, -1))
    for (i, j), (distance, source, window) in sorted(matches.items()):
        a, b = ds.ids[i], ds.ids[j]
        cross = a.split("/")[0] != b.split("/")[0]
        exact = np.array_equal(ds.pixels[i], ds.pixels[j])
        group = a in ds.groups and ds.groups[a] == ds.groups.get(b)
        kind = ("exact" if exact else "crop" if source >= 0 else
                "group" if distance is None else "whole")
        if cross:
            exclude.add(a)
        elif exact and ds.labels[i] != ds.labels[j]:
            conflicts.append(f"Label conflict {a} and {b}")
        region = None
        insets = fc.WINDOWS[window] if window >= 0 else None
        if (i,j) in additions:
            region = additions[i,j].copy()
            del region["source"]
            l,t,r,bottom = region["box"]
            insets = tuple(px*100/32 for px in (l,t,32-r,32-bottom))
        issues.append(dict(a=a, b=b, kind=kind, distance=distance, group=group,
                           source=ds.ids[source] if source >= 0 else None,
                           insets=insets, region=region,
                           excluded=a if cross else None))
    counts = {}
    for s in SPLITS:
        original = ds.indices(s)
        if not original:
            continue
        keep = ds.indices(s, exclude)
        dist = np.bincount(ds.labels[keep], minlength=10).tolist()
        counts[s] = dict(total=len(original), kept=len(keep), histogram=dist)
        if set(ds.labels[original]) != set(ds.labels[keep]):
            conflicts.append(f"Quarantine removed a class from {s}")
    return dict(dataset=ds.identity, counts=counts, issues=issues, excluded=sorted(exclude),
                constant=flat, blockers=conflicts, regions=regional, radius=RADIUS, windows=len(desc[0][1]))
