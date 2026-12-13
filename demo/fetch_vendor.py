"""Download the onnxruntime-web files the bench page needs.

    python demo/fetch_vendor.py

They are not committed: the wasm binary alone is 11 MB. This fetches the pinned
version into demo/vendor/ort/, which is what index.html loads.
"""

from __future__ import annotations

import io
import sys
import tarfile
import urllib.request
from pathlib import Path

VERSION = "1.20.1"
FILES = [
    "package/dist/ort.wasm.min.js",
    "package/dist/ort-wasm-simd-threaded.mjs",
    "package/dist/ort-wasm-simd-threaded.wasm",
]
DEST = Path(__file__).resolve().parent / "vendor" / "ort"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{VERSION}.tgz"
    print(f"fetching onnxruntime-web {VERSION} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()

    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in FILES:
            src = tar.extractfile(member)
            if src is None:
                raise SystemExit(f"{member} missing from the tarball")
            out = DEST / Path(member).name
            out.write_bytes(src.read())
            print(f"  {out.relative_to(DEST.parent.parent)}  {out.stat().st_size/1e6:.1f} MB")

    print(f"\nthen: python -m http.server 8000 --directory demo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
