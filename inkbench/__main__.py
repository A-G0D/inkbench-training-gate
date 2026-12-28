import argparse
from pathlib import Path
from zipfile import BadZipFile

from .dataset import SAMPLE, LIMIT, read, audit, encoded, digest
from .experiment import run
from .pack import files, archive, replay


def main():
    p = argparse.ArgumentParser(prog="python -m inkbench")
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("audit", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("dataset", type=Path, nargs="?", default=SAMPLE)
        if name == "run":
            sub.add_argument("--quarantine", action="store_true")
            sub.add_argument("-o", "--out", type=Path, required=True)
    commands.add_parser("replay").add_argument("package", type=Path)
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    try:
        if args.command == "serve":
            from .server import serve
            return serve(args.port)
        if args.command == "replay":
            with args.package.open("rb") as f:
                report = replay(f.read(24_000_001))
            print("All seven members reproduced")
        else:
            with args.dataset.open("rb") as f:
                ds = read(f.read(LIMIT+1))
            checks = audit(ds)
            if args.command == "audit":
                print(encoded(checks).decode())
                return int(bool(checks["blockers"]))
            report, params = run(ds, checks, args.quarantine)
            raw = archive(files(ds, checks, report, params))
            with args.out.open("xb") as f:
                f.write(raw)
            print("Package SHA-256", digest(raw))
        print("Dataset", report["dataset"])
        for view, scores in report["results"].items():
            print(view, *(f'{key} {scores[key]["accuracy"]:.2%}' for key in report["models"]))
    except (ValueError, OSError, BadZipFile, RuntimeError, EOFError) as e:
        p.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
