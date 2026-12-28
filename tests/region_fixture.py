"""Build a small UI exercise from validation only. Never use for reporting accuracy."""
from pathlib import Path
import json
import sys

from inkbench.dataset import SAMPLE, encoded, read
from PIL import Image


def fixture(large=False):
    source = json.loads(read(SAMPLE.read_bytes()).document)
    by_label = [[row for row in source["val"] if row[0] == digit] for digit in range(10)]
    source.update(name="Crop review fixture", split="QA only. Validation rows plus a planted asymmetric crop. No benchmark use.")
    for k,s in enumerate(["train","val","test"]):
        source[s] = [r for group in by_label for r in group[k*3:k*3+3]]
    y,raw = source["val"][0]
    box = (0,12,20,32) if large else (1,4,27,30)
    patch = Image.frombytes("L",(32,32),bytes.fromhex(raw)).crop(box)
    source["train"].append([y,patch.resize((32,32),Image.Resampling.LANCZOS).tobytes().hex()])
    source["credit"] += " Validation subset with one resized crop."
    return encoded(source)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("xb") as out:
        out.write(fixture("--large" in sys.argv[2:]))
