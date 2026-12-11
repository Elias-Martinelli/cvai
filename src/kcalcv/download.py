"""Download the overhead RGB-D part of Nutrition5k from its public Google Cloud bucket.

Only metadata, splits and the overhead ``rgb.png`` / ``depth_raw.png`` files are fetched
(about 2.1 GB). The side-angle videos (about 178 GB) are skipped. Data license: CC BY 4.0,
cite Thames et al., CVPR 2021.
"""

import json
import logging
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)

BUCKET = "nutrition5k_dataset"
ROOT_PREFIX = "nutrition5k_dataset/"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
OVERHEAD_FILES = ("rgb.png", "depth_raw.png")
SMALL_PREFIXES = ("metadata/", "dish_ids/")


def list_objects(prefix: str) -> list[tuple[str, int]]:
    """List all objects under a bucket prefix.

    Args:
        prefix: Object name prefix inside the bucket.

    Returns:
        Pairs of (object name, size in bytes).
    """
    objects: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        query = {"prefix": prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(f"{LIST_URL}?{urllib.parse.urlencode(query)}") as resp:
            page = json.load(resp)
        objects += [(item["name"], int(item["size"])) for item in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            return objects


def wanted(name: str) -> bool:
    """Return True for bucket objects this project needs.

    Args:
        name: Full object name in the bucket.

    Returns:
        Whether to download the object.
    """
    rel = name.removeprefix(ROOT_PREFIX)
    if rel.startswith(SMALL_PREFIXES):
        return True
    return rel.startswith("imagery/realsense_overhead/") and rel.endswith(OVERHEAD_FILES)


def _fetch(name: str, size: int, dest_root: Path) -> int:
    dest = dest_root / name.removeprefix(ROOT_PREFIX)
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = FILE_URL + urllib.parse.quote(name)
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:
        fh.write(resp.read())
    tmp.rename(dest)
    return size


def download(dest_root: Path, workers: int = 16, limit: int | None = None) -> None:
    """Download metadata, splits and overhead RGB-D images (resumable).

    Args:
        dest_root: Target directory, e.g. ``data/n5k``.
        workers: Number of parallel downloads.
        limit: Only fetch the first ``limit`` image files (for a quick test).
    """
    objects = [
        o
        for p in ("metadata/", "dish_ids/", "imagery/realsense_overhead/")
        for o in list_objects(ROOT_PREFIX + p)
        if wanted(o[0])
    ]
    images = [o for o in objects if "/imagery/" in o[0]]
    small = [o for o in objects if "/imagery/" not in o[0]]
    if limit is not None:
        images = images[:limit]
    todo = small + images
    total = sum(s for _, s in todo)
    logger.info("%d files, %.2f GB to check", len(todo), total / 1e9)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch, n, s, dest_root) for n, s in todo]
        for i, fut in enumerate(futures, 1):
            done += fut.result()
            if i % 500 == 0 or i == len(futures):
                logger.info("%d/%d files, %.2f GB new", i, len(futures), done / 1e9)
