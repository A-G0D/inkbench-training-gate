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


def predict(model, query):
    # All squared distance intermediates are integers below 2**53, exact in float64.
    basis = model[:, 1:].astype(float)
    norms = np.sum(basis * basis, axis=1)
    indices = []
    for i in range(0, len(query), 128):
        q = query[i:i+128].astype(float)
        # Query norm is constant across neighbors. First index wins a tie.
        indices.extend(np.argmin(norms - 2 * (q @ basis.T), axis=1))
    return model[indices, 0].astype(int), np.array(indices)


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
