"""Convert a verified local UCI 80 archive to the Inkbench interchange file."""
import gzip
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED = '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0'


def convert(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Expected the documented UCI 80 archive")
    result = dict(schema='ink-1', side=32, name='Optdigits 32',
                  split='Original tra / cv / windep in source order. Writer-dependent set omitted.',
                  license='CC-BY-4.0', source='https://doi.org/10.24432/C50P49',
                  credit='E. Alpaydin & C. Kaynak (1998). Optical Recognition of Handwritten Digits. UCI Machine Learning Repository. Binary pixels mapped to bytes. https://creativecommons.org/licenses/by/4.0/')
    with zipfile.ZipFile(path) as archive:
        for split, suffix, expected in [('train','tra',1934),('val','cv',946),('test','windep',1797)]:
            raw = archive.read(f'optdigits-orig.{suffix}.Z')
            lines = subprocess.check_output(['gzip','-dc'], input=raw).splitlines()
            rows = []
            for i in range(len(lines) - 33 * expected, len(lines), 33):
                pixels = b''.join(lines[i:i+32])
                if len(pixels) != 1024 or set(pixels) != {48,49}:
                    raise ValueError('Unexpected bitmap')
                rows.append([int(lines[i+32]),pixels.replace(b'0',b'\x00').replace(b'1',b'\xff').hex()])
            result[split] = rows
    return json.dumps(result, separators=(',',':'), sort_keys=True).encode()


if __name__ == '__main__':
    Path(sys.argv[2]).write_bytes(gzip.compress(convert(Path(sys.argv[1])), mtime=0))
