#!/usr/bin/env python
"""Download the official MovieLens-1M archive into data/raw."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
REQUIRED = ("ratings.dat", "movies.dat", "users.dat")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=str(ROOT / "data" / "raw"))
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if all((out / name).is_file() for name in REQUIRED):
        print(f"DATA_READY={out}")
        return
    with tempfile.TemporaryDirectory(prefix="ml1m-") as tmp:
        archive = Path(tmp) / "ml-1m.zip"
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with zipfile.ZipFile(archive) as zf:
            for name in REQUIRED:
                member = f"ml-1m/{name}"
                with zf.open(member) as src, (out / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"DATA_ARCHIVE_SHA256={digest}")
    print(f"DATA_READY={out}")


if __name__ == "__main__":
    main()
