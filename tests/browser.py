"""Exercise the installed CLI server in a clean Chromium profile against a CLI package."""
from pathlib import Path
import os
import json
from zipfile import ZipFile
from io import BytesIO
import tempfile
import subprocess
import sys
from playwright.sync_api import sync_playwright, expect

expect.set_options(timeout=60000)
root = Path(__file__).resolve().parents[1]
baseline = Path(sys.argv[1]).read_bytes()
server = subprocess.Popen([os.environ.get("INK_PYTHON",sys.executable), "-m", "inkbench", "serve", "--port", "0"],
                          cwd=root, stdout=subprocess.PIPE, text=True)
try:
    url = server.stdout.readline().strip()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM", "/usr/bin/chromium"))
        p = browser.new_page()
        p.set_default_timeout(60000)
        errors = []
        p.on("pageerror", lambda e:errors.append(str(e)))
        p.goto(url)
        expect(p.locator("#digits img")).to_have_count(10)
        p.set_input_files("#file", {"name":"bad.json","mimeType":"application/json","buffer":b"{"})
        expect(p.locator("#error")).to_contain_text("Invalid JSON")
        expect(p.locator("#runTab")).to_be_disabled()
        p.set_input_files("#file", root / "data/optdigits.json.gz")
        expect(p.locator("#pairs canvas")).to_have_count(1)
        expect(p.locator("#pairNo")).to_have_text("1 / 84")
        p.click("#nextPair")
        expect(p.locator("#pairNo")).to_have_text("2 / 84")
        p.select_option("#match","crop")
        expect(p.locator("#pairNo")).to_have_text("1 / 93")
        p.click("#train")
        expect(p.locator("#winner")).to_have_text("Cover selected")
        expect(p.locator("#ranking tr.winner")).to_contain_text("2736 / 2796")
        expect(p.locator("#runTab")).to_be_disabled()
        p.reload()
        expect(p.locator("#evaluate")).to_be_visible()
        p.click("#evaluate")
        expect(p.locator("#verdict")).to_contain_text("Cover vs Rotation")
        expect(p.locator("#timing")).to_contain_text("17 pairs of 256")
        p.locator("#scores button").nth(3).click()
        p.select_option("#filter","gains")
        expect(p.locator("#caseNo")).to_have_text("1 / 365")
        expect(p.locator("#cases img")).to_have_count(4)
        expect(p.locator("#cases figure").last).to_contain_text("mask")
        p.select_option("#contrast","control")
        expect(p.locator("#caseNo")).to_have_text("1 / 54")
        p.locator("#scores button").nth(2).click()
        expect(p.locator("#caseNo")).to_have_text("1 / 500")
        p.locator("#matrix button.miss").first.click()
        expect(p.locator("#caseNo")).to_have_text("1 / 1")
        p.select_option("#model","expanded")
        expect(p.locator("#caseNo")).to_have_text("1 / 61")
        p.select_option("#filter","gains")
        expect(p.locator("#caseNo")).to_have_text("1 / 450")
        p.click("#nextCase")
        expect(p.locator("#cases img")).to_have_count(4)
        with p.expect_download() as event:
            p.click("#csv")
        rows = event.value.path().read_text().splitlines()
        assert len(rows) == 451
        for line in rows[1:]:
            _,view,_,y,b,a = line.split(",")
            assert view == "tilt24" and y == a and y != b
        p.set_viewport_size({"width":390,"height":820})
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        p.reload()
        expect(p.locator("#cases img")).to_have_count(4)
        with p.expect_download() as event:
            p.click("#export")
        downloaded = event.value.path().read_bytes()
        with ZipFile(BytesIO(downloaded)) as web, ZipFile(BytesIO(baseline)) as cli:
            assert set(web.namelist()) == set(cli.namelist())
            for name in set(web.namelist()) - {"gate.json", "manifest.json"}:
                assert web.read(name) == cli.read(name), name
            decision = json.loads(web.read("gate.json"))
            expect(p.locator("#verdict")).to_contain_text(decision["verdict"].upper())
            print("Browser decision", json.dumps(decision))
        result = subprocess.run([os.environ.get("INK_PYTHON",sys.executable), "-m","inkbench","replay",
                                 str(event.value.path())], cwd=root)
        assert result.returncode in (0, 1)
        if os.environ.get("INK_CAPTURE"):
            with Path(os.environ["INK_CAPTURE"]).open("xb") as out:
                out.write(downloaded)
        p.click("#dataTab")
        with tempfile.TemporaryDirectory() as td:
            python = os.environ.get("INK_PYTHON",sys.executable)
            fixture = Path(td) / "qa.json"
            subprocess.check_call([python,"-m","tests.region_fixture",str(fixture)],cwd=root)
            p.set_input_files("#file",fixture)
            expect(p.locator("#kind")).to_have_text("REGION · 4/4")
            p.select_option("#match","regions")
            expect(p.locator("#pairs figure")).to_have_count(3)
            expect(p.locator("#explain")).to_contain_text("1, 4, 27, 30")
            expect(p.locator("#explain")).to_contain_text("0.00 / 255")
            assert p.locator("#pairs img").evaluate_all("(imgs)=>imgs[0].src===imgs[1].src")
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.click("#train")
            p.click("#evaluate")
            expect(p.locator("#verdict")).to_contain_text("BLOCK")
            expect(p.locator("#reasons")).to_contain_text("reference.unverified")
            expect(p.locator("#export")).to_be_visible()
            with p.expect_download() as event:
                p.click("#export")
            assert subprocess.call([python,"-m","inkbench","replay",str(event.value.path())],cwd=root) == 1
            p.click("#dataTab")
            trim = Path(td) / "large.json"
            subprocess.check_call([python,"-m","tests.region_fixture",str(trim),"--large"],cwd=root)
            p.set_input_files("#file",trim)
            expect(p.locator("#kind")).to_have_text("LARGE TRIM · EXACT RENDER")
            p.select_option("#match","trim")
            expect(p.locator("#pairs figure")).to_have_count(3)
            expect(p.locator("#explain")).to_contain_text("0, 12, 20, 32")
            assert p.locator("#pairs img").evaluate_all("(imgs)=>imgs[0].src===imgs[1].src")
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.click("#train")
            p.click("#evaluate")
            expect(p.locator("#verdict")).to_contain_text("BLOCK")
            expect(p.locator("#reasons")).to_contain_text("reference.unverified")
            expect(p.locator("#export")).to_be_visible()
            with p.expect_download() as event:
                p.click("#export")
            assert subprocess.call([python,"-m","inkbench","replay",str(event.value.path())],cwd=root) == 1
        assert not errors, errors
        print("Chromium passed: corrupt input, import, audit, lock, gate, 365 + 450 fixes, CSV, mobile, refresh, CLI parity and blocked fixtures")
        browser.close()
finally:
    server.terminate()
    server.wait()
