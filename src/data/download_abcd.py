"""Download ABCD from the official ASAPP Research repository."""

from __future__ import annotations

import argparse
import gzip
import shutil
import ssl
import urllib.request
from pathlib import Path

SAMPLE_URL = "https://raw.githubusercontent.com/asappresearch/abcd/master/data/abcd_sample.json"
FULL_URL = "https://raw.githubusercontent.com/asappresearch/abcd/master/data/abcd_v1.1.json.gz"


def download(output_dir: Path, sample: bool = False, force: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / ("abcd_sample.json" if sample else "abcd_v1.1.json")
    if destination.exists() and not force:
        return destination
    url = SAMPLE_URL if sample else FULL_URL
    request = urllib.request.Request(url, headers={"User-Agent": "enterprise-llm-workbench/0.1"})
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    if sample:
        with urllib.request.urlopen(request, timeout=120, context=context) as response, destination.open("wb") as target:
            shutil.copyfileobj(response, target)
    else:
        archive = output_dir / "abcd_v1.1.json.gz"
        with urllib.request.urlopen(request, timeout=300, context=context) as response, archive.open("wb") as target:
            shutil.copyfileobj(response, target)
        with gzip.open(archive, "rb") as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(download(args.output_dir, sample=args.sample, force=args.force))


if __name__ == "__main__":
    main()
