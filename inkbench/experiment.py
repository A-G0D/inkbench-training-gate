"""Fit, perturb and score the exact same test rows under frozen recipes."""
import numpy as np
from PIL import Image

from .dataset import digest, encoded, require

# Each copy is (degrees, mask rule). "even" and "odd" denote two
# staggered offsets in the original, kept training order.
CLEAN = [(0, "none")]
ROTATED = CLEAN + [(-18, "none"), (18, "none")]
RECIPES = {
    "plain": CLEAN,
    "expanded": ROTATED,
    "shield": CLEAN + [(-18, "offset0"), (18, "offset2")],
    "cover": ROTATED + [(0, "all")],
}
VIEWS = ("clean", "tilt12", "tilt24", "mask")


def rotate(image, angle):
    return np.asarray(Image.fromarray(image).rotate(angle, resample=Image.Resampling.BILINEAR))


def transform(pixels, view):
    require(view in VIEWS, "Unknown condition")
    if view == "clean":
        return pixels
    if view == "mask":
        result = pixels.copy()
        edge = pixels.shape[1]
        start = (edge - edge // 4) // 2
        end = start + edge // 4
        result[:, start:end, start:end] = 0
        return result
    degrees = int(view[4:])
    return np.stack([rotate(x, degrees if i % 2 == 0 else -degrees)
                     for i, x in enumerate(pixels)])


def pool(pixels):
    """8 by 8 block sums. The largest block has 16 bytes, so uint16 suffices."""
    block = pixels.shape[1] // 8
    cells = pixels.reshape(len(pixels), 8, block, 8, block)
    return cells.sum((2, 4), dtype="<u2").reshape(-1, 64)


def training_copy(image, spec, row):
    angle, rule = spec
    result = rotate(image, angle) if angle else image
    erase = rule == "all" or rule == "offset" + str(row % 4)
    if erase:
        result = result.copy()
        result[13:19, 13:19] = 0
    return result, angle, erase


def fit(pixels, labels, copies):
    """Bank in copy-major order. Repeated clean controls would have identical neighbors."""
    require(1 <= len(copies) <= 4, "Training budget exceeded")
    matrices = [pool(np.stack([training_copy(x, spec, i)[0]
                               for i, x in enumerate(pixels)])) for spec in copies]
    return np.column_stack((np.tile(labels, len(copies)), np.vstack(matrices))).astype("<u2")


def _sparse_suffix(features):
    """Detect paired copies by content. Never assume a particular recipe or row order."""
    count, remainder = divmod(len(features), 4)
    if remainder or not count:
        return 0, None
    different = np.any(features[:count] != features[-count:], axis=0)
    if different.sum() > 4:
        return 0, None
    return count, np.flatnonzero(different)


def predict(model, query):
    # The fourth bank in Cover changes only four central pooled cells.
    # Reuse the first bank's dot products and norms for every unchanged cell.
    features = model[:, 1:]
    count, cols = _sparse_suffix(features)
    split = len(model) - count
    basis = features[:split].astype(float)
    norms = np.einsum("ij,ij->i", basis, basis)
    if count:
        before = basis[:count, cols]
        after = features[split:, cols].astype(float)
        delta = after - before
        norm_delta = np.sum(delta * (after + before), axis=1)

    # Pixel block sums are <= 4080. Products and signed sums stay integral
    # below 2**53, including the correction. Omit the common query norm.
    nearest = np.empty(len(query), dtype=np.intp)
    for i in range(0, len(query), 128):
        q = -2.0 * query[i:i+128]
        scores = q @ basis.T
        scores += norms
        best = np.argmin(scores, axis=1)
        if count:
            corrected = q[:, cols] @ delta.T
            corrected += norm_delta
            corrected += scores[:, :count]
            extra = np.argmin(corrected, axis=1)
            rows = np.arange(len(q))
            # Strict comparison preserves the earlier index on all ties.
            use_copy = corrected[rows, extra] < scores[rows, best]
            best[use_copy] = split + extra[use_copy]
        nearest[i:i+len(q)] = best
    return model[nearest, 0].astype(int), nearest


def score(y, pred):
    matrix = np.bincount(y * 10 + pred, minlength=100).reshape(10, 10)
    correct = int(np.trace(matrix))
    return dict(correct=correct, total=len(y), accuracy=correct / len(y), matrix=matrix.tolist())


def select(models):
    baseline = models["plain"]["validation"]
    n = baseline["total"]
    eligible = []
    for name, item in models.items():
        count = item["validation"]["correct"]
        item["eligible"] = (baseline["correct"] - count) * 100 <= n
        if item["eligible"]:
            eligible.append(name)
    return max(eligible, key=lambda k: (models[k]["stress_correct"],
                                        models[k]["validation"]["correct"],
                                        -models[k]["vectors"]))


def validate(ds, audit, acknowledge=False):
    """Construct the validation lock without any indexing into the held-out split."""
    require(audit["dataset"] == ds.identity, "Stale audit")
    require(not audit["blockers"], "Blocked by split audit")
    require(acknowledge or not audit["excluded"], "Confirm quarantine before training")
    train = ds.indices("train", audit["excluded"])
    val = ds.indices("val", audit["excluded"])
    recipes = RECIPES if val else {k: RECIPES[k] for k in ("plain", "expanded")}
    params = {k: fit(ds.pixels[train], ds.labels[train], copies)
              for k, copies in recipes.items()}
    models = {}
    for name, model in params.items():
        models[name] = dict(copies=[list(x) for x in recipes[name]], vectors=len(model),
                            sha256=digest(model.tobytes()), views={})
    if val:
        for view in VIEWS:
            query = pool(transform(ds.pixels[val], view))
            for name, model in params.items():
                pred, _ = predict(model, query)
                models[name]["views"][view] = dict(**score(ds.labels[val], pred),
                                                     predictions=pred.tolist())
        for item in models.values():
            item["validation"] = {k: v for k, v in item["views"]["clean"].items()
                                  if k != "predictions"}
            item["stress_correct"] = sum(item["views"][v]["correct"] for v in VIEWS[1:])
    return dict(schema="ink-selection-1", dataset=ds.identity, audit_sha256=digest(encoded(audit)),
                train=[ds.ids[i] for i in train], val=[ds.ids[i] for i in val],
                labels=ds.labels[val].tolist(), models=models, max_vectors=4 * len(train),
                selected=select(models) if val else None,
                order=list(models)), params


def paired(left, right):
    return dict(gained=int(np.sum(right & ~left)), lost=int(np.sum(left & ~right)))


def run(ds, audit, acknowledge=False, lock=None):
    selection, banks = validate(ds, audit, acknowledge)
    if lock is not None:
        require(encoded(selection) == lock, "Validation lock mismatch")
    winner = selection["selected"]
    names = list(dict.fromkeys(["plain", "expanded", winner or "expanded"]))
    params = {name: banks[name] for name in names}
    test = ds.indices("test")
    truth = ds.labels[test]
    outcomes = {}
    for view in VIEWS:
        query = pool(transform(ds.pixels[test], view))
        row = outcomes[view] = {}
        correct = {}
        for name, model in params.items():
            pred, nearest = predict(model, query)
            correct[name] = pred == truth
            row[name] = dict(**score(truth, pred), predictions=pred.tolist(),
                             nearest=nearest.tolist())
        row["paired"] = paired(correct["plain"], correct["expanded"])
        if winner:
            row["vs_reference"] = paired(correct["expanded"], correct[winner])
    return dict(schema="ink-run-2", dataset=ds.identity, train=selection["train"],
                val=selection["val"], test=[ds.ids[i] for i in test], labels=truth.tolist(),
                selection=selection, selected=winner, results=outcomes,
                models={name: selection["models"][name] for name in names}), params
