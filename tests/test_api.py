import json
from threading import Thread
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError

from inkbench.dataset import encoded
from inkbench.server import create
from tests.test_split import small


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.s = create(0)
        self.url = "http://127.0.0.1:"+str(self.s.server_port)
        self.t = Thread(target=self.s.serve_forever,daemon=True)
        self.t.start()

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()
        self.t.join()

    def post(self, path, body=b"", headers=None):
        req = Request(self.url+path, body, {"X-Inkbench":"1"} if headers is None else headers)
        with urlopen(req) as f:
            return json.load(f)

    def test_guard_and_state(self):
        for headers in [{},{"X-Inkbench":"1","Origin":"https://unrelated.invalid"},
                        {"X-Inkbench":"1","Host":"unrelated.invalid"}]:
            with self.assertRaises(HTTPError) as exc:
                self.post("/sample",headers=headers)
            self.assertEqual(exc.exception.code,403)
        m = small()
        m["train"][0] = m["test"][0]
        state = self.post("/import",encoded(m))
        key = state["audit"]["dataset"]
        for path,body in [("/import",b"{}"),("/fit/"+key,b""),("/fit/stale",b"quarantine")]:
            with self.assertRaises(HTTPError) as exc:
                self.post(path,body)
            self.assertEqual(exc.exception.code,400)
        self.assertEqual(self.post("/state"),state)
        with self.assertRaises(HTTPError):
            self.post("/fit/"+key, b"quarantine")
        validation = self.post("/validate/"+key, b"quarantine")
        self.assertIsNone(validation["report"])
        self.assertIsNone(validation["gate"])
        self.assertIsNone(self.post("/pair/"+key+"/0")[1]["label"])
        with self.assertRaises(HTTPError):
            self.post("/fit/"+key, b"stale")
        lock = validation["lock"].encode()
        result = self.post("/fit/"+key, lock)
        self.assertEqual(result["gate"]["verdict"], "block")
        with self.assertRaises(HTTPError):
            self.post("/fit/"+key, lock)
        report = result["report"]
        self.assertNotIn("train/0",report["train"])
        data = self.post("/case/"+key+"/tilt12/0")
        self.assertIn(data["expanded"]["key"], report["train"])
