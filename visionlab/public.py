"""Small, immutable downloads. Never execute code obtained from dataset URLs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen

import cv2


def fetch(path, digest):
    cache = Path(".cv-data")
    cache.mkdir(exist_ok=True)
    file = cache / digest
    if file.exists() and sha256(file.read_bytes()).hexdigest() == digest:
        return file
    url = "https://raw.githubusercontent.com/" + quote(path)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            break
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Cannot download {url}. Check Internet access."
                ) from exc
            sleep(2**attempt)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {url}. Refusing download.")
    file.write_bytes(data)
    return file


def load_samples(root, manifest):
    def load(row):
        digest, path = row.split(" ", 1)
        image = cv2.imread(str(fetch(root + path, digest)))
        if image is None:
            raise ValueError(path)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with ThreadPoolExecutor(max_workers=5) as workers:
        return list(workers.map(load, manifest.strip().splitlines()))
