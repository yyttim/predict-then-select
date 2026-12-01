"""Download the five public Nawaz et al. blood acquisitions used in this study."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ARTICLE = "https://api.figshare.com/v2/articles/11302595/versions/3"
FILE_IDS = (22214475, 22214478, 22214481, 22214484, 22214469)


def download_one(item, dest):
    path = dest / item["name"]
    size = item["size"]
    digest = item["computed_md5"]
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with requests.get(
            item["download_url"] + "?download=complete", stream=True, timeout=(15, 100)
        ) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(4 << 20):
                    f.write(chunk)
        if tmp.stat().st_size != size:
            raise ValueError(f"{path.name}: incomplete transfer")
        with tmp.open("rb") as f:
            assert hashlib.file_digest(f, "md5").hexdigest() == digest
        tmp.replace(path)
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == digest
    print(f"{path.name}: {size:,} bytes verified", flush=True)


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    record = requests.get(ARTICLE, timeout=30).json()
    files = [v for v in record["files"] if v["id"] in FILE_IDS]
    assert len(files) == len(FILE_IDS) and record["license"]["name"] == "CC0"
    (dest / "figshare.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(len(files)) as pool:
        list(pool.map(lambda f: download_one(f, dest), files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    main(p.parse_args().dest)
