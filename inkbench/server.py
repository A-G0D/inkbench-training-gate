"""A loopback-only, single-workspace API. Nothing is written to disk."""
import base64
import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import LIMIT, SAMPLE, audit, digest, encoded, read, require
from .experiment import run, transform, training_copy, validate
from .gate import measure
from .pack import files, archive

WEB = Path(__file__).parent / "web"
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js","text/javascript"),
          "/style.css": ("style.css","text/css")}


def image(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Lab:
    def __init__(self):
        self.ds = self.report = self.bundle = self.checks = None
        self.selection = self.lock = self.gate = None
        self.sample = SAMPLE.read_bytes()
        data = read(self.sample)
        self.preview = [image(data.pixels[np.flatnonzero(data.labels == y)[0]])
                        for y in range(10)]

    def state(self):
        return encoded(dict(preview=self.preview, meta=self.ds.meta if self.ds else None,
                            audit=self.checks, report=self.report, gate=self.gate,
                            selection=self.selection, lock=self.lock))

    def request(self, path, body):
        if path == "/state":
            return self.state()
        if path in ("/sample","/import"):
            ds = read(self.sample if path == "/sample" else body)
            checks = audit(ds)
            self.ds, self.checks = ds, checks
            self.index = {k:i for i,k in enumerate(ds.ids)}
            self.report = self.bundle = self.selection = self.lock = self.gate = None
            return self.state()
        parts = path.split("/")
        ds = self.ds
        require(ds and len(parts) >= 3 and parts[2] == ds.identity, "Dataset changed. Reload.")
        action = parts[1]
        if action == "validate" and len(parts) == 3:
            require(not self.selection, "Selection already locked. Reload.")
            selection, _ = validate(ds, self.checks, acknowledge=body == b"quarantine")
            self.selection = selection
            self.lock = digest(encoded(selection))
            return self.state()
        if action == "fit" and len(parts) == 3:
            require(self.selection and body == self.lock.encode(), "Validate and confirm the lock first")
            require(not self.report, "Holdout already evaluated. Reload.")
            report, params = run(ds, self.checks, True, encoded(self.selection))
            decision = measure(ds, report, params)
            bundle = archive(files(ds, self.checks, report, params, decision))
            views = {view:transform(ds.pixels[ds.indices("test")], view)
                     for view in report["results"]}
            self.bundle, self.report, self.gate, self.views = bundle, report, decision, views
            return self.state()
        if action == "pair" and len(parts) == 4:
            pos = int(parts[3])
            issues = self.checks["issues"]
            require(0 <= pos < len(issues), "Unknown match")
            pair = issues[pos]
            result = [dict(png=image(ds.pixels[i]), label=None if ds.ids[i].startswith("test/") else int(ds.labels[i]))
                      for i in (self.index[pair[s]] for s in ("a","b"))]
            if region := pair["region"]:
                original = Image.fromarray(ds.pixels[self.index[pair["source"]]])
                preview = original.crop(region["box"]).resize((32,32),Image.Resampling[region["filter"]])
                result.append(dict(png=image(np.asarray(preview))))
            return encoded(result)
        r = self.report
        require(r, "Run an experiment first")
        if action == "export" and len(parts) == 3:
            return self.bundle
        if action == "case" and len(parts) == 5:
            view, i = parts[3], int(parts[4])
            require(view in self.views and 0 <= i < len(r["test"]), "Unknown case")
            case = dict(clean=image(self.views["clean"][i]), view=image(self.views[view][i]))
            for name, model in r["models"].items():
                a, row = divmod(r["results"][view][name]["nearest"][i],len(r["train"]))
                key = r["train"][row]
                pixels = ds.pixels[self.index[key]]
                view_pixels, angle, masked = training_copy(pixels, model["copies"][a], row)
                case[name] = dict(key=key, angle=angle, masked=masked, png=image(view_pixels))
            return encoded(case)
        raise ValueError("Unknown operation")


class Handler(BaseHTTPRequestHandler):
    def send(self, payload, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        if kind == "application/zip":
            self.send_header("Content-Disposition", 'attachment; filename="inkbench-run.zip"')
        self.end_headers()
        self.wfile.write(payload)

    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (self.headers.get("Host") == host and
                self.headers.get("Origin", "http://"+host) == "http://"+host)

    def do_GET(self):
        if not self.allowed():
            return self.send(b"{}",status=403)
        if self.path in ASSETS:
            path, kind = ASSETS[self.path]
            return self.send((WEB/path).read_bytes(), kind+"; charset=utf-8")
        if self.path.startswith("/export/"):
            return self.dispatch(b"","application/zip")
        self.send(b"{}",status=404)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Inkbench") != "1":
            return self.send(b"{}",status=403)
        try:
            length = int(self.headers.get("Content-Length","0"))
            require(0 <= length <= LIMIT, "File too large")
            require(not self.path.startswith("/export/"), "Use GET")
        except ValueError:
            return self.send(encoded({"error":"Invalid request size or path"}),status=400)
        self.dispatch(self.rfile.read(length),"application/json")

    def dispatch(self, body, kind):
        try:
            with self.server.lock:
                payload = self.server.lab.request(self.path, body)
            self.send(payload,kind)
        except ValueError as e:
            self.send(encoded({"error":str(e)}),status=400)


def create(port):
    server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    server.lock = threading.Lock()
    server.lab = Lab()
    return server


def serve(port):
    with create(port) as server:
        print(f"http://127.0.0.1:{server.server_port}",flush=True)
        server.serve_forever()
