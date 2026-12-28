import argparse
from pathlib import Path
from zipfile import BadZipFile

from .dataset import SAMPLE, LIMIT, read, audit, encoded, digest, require
from .experiment import run, validate
from .gate import measure
from .pack import files, archive, verify, LIMIT as PACKAGE_LIMIT


def bounded(path, size):
    with path.open("rb") as f:
        data = f.read(size + 1)
    require(len(data) <= size, "File too large")
    return data


def save(path, data):
    with path.open("xb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(prog="python -m inkbench")
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("audit", "validate", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("dataset", type=Path, nargs="?", default=SAMPLE)
        if name != "audit":
            sub.add_argument("--quarantine", action="store_true")
            sub.add_argument("-o", "--out", type=Path, required=True)
        if name == "run":
            sub.add_argument("--lock", type=Path, help="require this exact validation record")
    commands.add_parser("replay").add_argument("package", type=Path)
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    try:
        if args.command == "serve":
            from .server import serve
            return serve(args.port)
        if args.command == "replay":
            raw = bounded(args.package, PACKAGE_LIMIT)
            report, previous, decision = verify(raw)
            print("Verified archive. Recorded verdict", previous["verdict"])
        else:
            ds = read(bounded(args.dataset, LIMIT))
            checks = audit(ds)
            if args.command == "audit":
                print(encoded(checks).decode())
                return int(bool(checks["blockers"]))
            if args.command == "validate":
                selection, _ = validate(ds, checks, args.quarantine)
                require(selection["selected"], "Validation partition required")
                save(args.out, encoded(selection))
                print("Selected", selection["selected"], digest(encoded(selection)))
                return 0
            lock = bounded(args.lock, LIMIT) if args.lock else None
            report, params = run(ds, checks, args.quarantine, lock)
            decision = measure(ds, report, params)
            raw = archive(files(ds, checks, report, params, decision))
            save(args.out, raw)
        print("Package SHA-256", digest(raw))
        print("Dataset", report["dataset"])
        for view, scores in report["results"].items():
            print(view, *(f'{key} {scores[key]["accuracy"]:.2%}' for key in report["models"]))
        print(encoded(decision).decode())
        return int(decision["verdict"] != "pass")
    except (ValueError, OSError, BadZipFile, RuntimeError, EOFError) as e:
        p.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
