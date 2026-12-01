"""Fetch and verify the processed Hao et al. 3-prime PBMC data from GEO."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text())
    for record in manifest:
        target = directory / record["file"]
        if target.exists() and sha256(target) == record["sha256"]:
            continue
        temp = target.with_suffix(target.suffix + ".download")
        for attempt in range(3):
            try:
                with (
                    urlopen(record["url"], timeout=120) as response,
                    temp.open("wb") as out,
                ):
                    copyfileobj(response, out, length=1024**2)
                if (
                    temp.stat().st_size != record["bytes"]
                    or sha256(temp) != record["sha256"]
                ):
                    raise ValueError(f"Checksum mismatch for {target.name}")
                temp.replace(target)
                print("Verified", target.name, flush=True)
                break
            except (OSError, URLError, ValueError):
                if attempt == 2:
                    raise
                sleep(2**attempt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    fetch(cli.parse_args().directory)
