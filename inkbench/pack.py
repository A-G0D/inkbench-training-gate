"""Self-contained deterministic data and evidence packages, no executable payload."""
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import PIL
import numpy as np

from .dataset import audit, digest, encoded, read, require
from .experiment import run


def files(ds, checks, report, params):
    here = Path(__file__).parent
    credit = ds.meta["credit"] + "\n" + ds.meta["source"] + "\n" + ds.meta["license"]
    terms = ("https://creativecommons.org/licenses/by/4.0/" if ds.meta["license"] == "CC-BY-4.0"
             else "https://creativecommons.org/publicdomain/zero/1.0/")
    credit += "\n" + terms + "\nChanges include split filtering, rotation, masks, pooling and predictions.\n"
    parts = {"dataset.json": ds.document, "audit.json": encoded(checks),
             "run.json": encoded(report), "DATA.txt": credit.encode()}
    for name, model in params.items():
        parts[name+".u16"] = model.tobytes()
    code = {name:digest((here/name).read_bytes()) for name in
            ("dataset.py", "framecheck.py", "regions.py", "large_trim.py", "experiment.py", "pack.py", "__init__.py")}
    meta = dict(schema="ink-pack-1", numpy=np.__version__, pillow=PIL.__version__,
                code=code, members={name:digest(raw) for name, raw in parts.items()})
    parts["manifest.json"] = encoded(meta)
    return parts


def archive(parts):
    target = BytesIO()
    with ZipFile(target, "w") as z:
        for name, raw in sorted(parts.items()):
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return target.getvalue()


def replay(raw):
    # Read bounded members only, rebuild from pixels, then compare every byte of every member.
    require(len(raw) <= 24_000_000, "Oversized run")
    with ZipFile(BytesIO(raw)) as z:
        require(len(z.infolist()) == 7 and len(set(z.namelist())) == 7 and
                "dataset.json" in z.namelist(), "Unexpected package members")
        with z.open("dataset.json") as f:
            ds = read(f.read(14_000_001))
        checks = audit(ds)
        report, params = run(ds, checks, acknowledge=True)
        expected = files(ds, checks, report, params)
        require(set(expected) == set(z.namelist()), "Unexpected package members")
        for name, data in expected.items():
            with z.open(name) as f:
                require(f.read(len(data)+1) == data, f"Replay mismatch in {name}")
        return report
