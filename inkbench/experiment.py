"""Fit, perturb and score the exact same test rows under frozen recipes."""
import numpy as np
from PIL import Image

from .dataset import digest, require

RECIPES = {"plain": [0], "expanded": [0, -18, 18]}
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


def fit(pixels, labels, angles):
    """Instance-based learning. Retain the training vectors in angle-major order."""
    matrices = [pool(pixels if not a else np.stack([rotate(x, a) for x in pixels]))
                for a in angles]
    return np.column_stack((np.tile(labels, len(angles)), np.vstack(matrices))).astype("<u2")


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


def run(ds, audit, acknowledge=False):
    require(audit["dataset"] == ds.identity, "Stale audit")
    require(not audit["blockers"], "Blocked by split audit")
    require(acknowledge or not audit["excluded"], "Confirm quarantine before training")
    train = ds.indices("train", audit["excluded"])
    val = ds.indices("val", audit["excluded"])
    test = ds.indices("test")
    params = {key: fit(ds.pixels[train], ds.labels[train], angles)
              for key, angles in RECIPES.items()}
    models = {}
    for name, model in params.items():
        models[name] = dict(angles=RECIPES[name], vectors=len(model), sha256=digest(model.tobytes()))
        if val:
            p, _ = predict(model, pool(ds.pixels[val]))
            models[name]["validation"] = score(ds.labels[val], p)
    truth = ds.labels[test]
    outcomes = {}
    for view in VIEWS:
        query = pool(transform(ds.pixels[test], view))
        outcomes[view] = {}
        correct = []
        for name, model in params.items():
            pred, nearest = predict(model, query)
            correct.append(pred == truth)
            outcomes[view][name] = dict(**score(truth, pred), predictions=pred.tolist(),
                                        nearest=nearest.tolist())
        outcomes[view]["paired"] = dict(gained=int(np.sum(correct[1] & ~correct[0])),
                                         lost=int(np.sum(correct[0] & ~correct[1])))
    ids = lambda rows: [ds.ids[i] for i in rows]
    return dict(schema="ink-run-1", dataset=ds.identity, train=ids(train), val=ids(val),
                test=ids(test), labels=truth.tolist(), models=models, results=outcomes), params
