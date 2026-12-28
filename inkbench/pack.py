"""Self-contained deterministic data and evidence packages, no executable payload."""
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import json
import zlib

import PIL
import numpy as np

from .dataset import audit, digest, encoded, read, require
from .experiment import run
from .gate import decide, measure

LIMIT = 24_000_000


def files(ds, checks, report, params, decision=None):
    if decision is None:
        decision = measure(ds, report, params)
    here = Path(__file__).parent
    credit = ds.meta["credit"] + "\n" + ds.meta["source"] + "\n" + ds.meta["license"]
    terms = ("https://creativecommons.org/licenses/by/4.0/" if ds.meta["license"] == "CC-BY-4.0"
             else "https://creativecommons.org/publicdomain/zero/1.0/")
    credit += "\n" + terms + "\nChanges include split filtering, rotation, masks, pooling and predictions.\n"
    parts = {"dataset.json": ds.document, "audit.json": encoded(checks),
             "run.json": encoded(report), "gate.json": encoded(decision), "DATA.txt": credit.encode()}
    for name, model in params.items():
        parts[name+".u16"] = model.tobytes()
    code = {name:digest((here/name).read_bytes()) for name in
            ("dataset.py", "framecheck.py", "regions.py", "large_trim.py", "experiment.py", "gate.py", "pack.py", "__init__.py")}
    meta = dict(schema="ink-pack-2", numpy=np.__version__, pillow=PIL.__version__,
                code=code, members={name:digest(raw) for name, raw in parts.items()})
    parts["manifest.json"] = encoded(meta)
    return parts


def archive(parts):
    target = BytesIO()
    with ZipFile(target, "w") as z:
        for name, raw in sorted(parts.items()):
            z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return target.getvalue()


def verify(raw):
    """Rebuild every deterministic member. Never treat stored timings as authority."""
    require(len(raw) <= LIMIT, "Oversized run")
    try:
        with ZipFile(BytesIO(raw)) as z:
            members = set(z.namelist())
            require(len(z.infolist()) == len(members) and len(members) in (8, 9)
                    and {"dataset.json", "gate.json"} <= members and
                    all(i.compress_type == ZIP_DEFLATED and i.flag_bits == 0
                        and i.file_size <= 14_000_000 for i in z.infolist()),
                    "Unexpected package members")
            with z.open("dataset.json") as f:
                ds = read(f.read(14_000_001))
            with z.open("gate.json") as f:
                gate_raw = f.read(8193)
            require(len(gate_raw) <= 8192, "Oversized gate record")
            old = json.loads(gate_raw)
            require(type(old) is dict and type(old.get("runtime")) is dict
                    and set(old["runtime"]) == {"python", "system", "machine"}
                    and all(type(v) is str and len(v) <= 120 for v in old["runtime"].values()),
                    "Invalid runtime record")
            checks = audit(ds)
            report, params = run(ds, checks, acknowledge=True)
            timing = old.get("timing")
            pairs = timing.get("pairs_ns") if type(timing) is dict else None
            historical = decide(report, pairs, old["runtime"])
            expected = files(ds, checks, report, params, historical)
            require(set(expected) == members, "Unexpected package members")
            for name, data in expected.items():
                with z.open(name) as f:
                    require(f.read(len(data)+1) == data, f"Replay mismatch in {name}")
            require(archive(expected) == raw, "Noncanonical archive")
    except (zlib.error, RecursionError, OverflowError, NotImplementedError) as exc:
        raise ValueError("Invalid run archive") from exc
    return report, historical, measure(ds, report, params)


def replay(raw):
    return verify(raw)[0]
