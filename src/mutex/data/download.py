"""Fetch the raw K50 dataset from Zenodo.

The dataset is Tsuboyama et al. (2023), "Mega-scale experimental analysis of
protein folding stability in biology and design", Nature 620:434-444.  The
processed datasets are distributed as a zip archive on Zenodo; this module
downloads it once and extracts the single CSV the pipeline needs.
"""

from __future__ import annotations

import logging
import shutil
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)

ZENODO_API = "https://zenodo.org/api/records/{record}"
USER_AGENT = "mutex-pipeline/1.0"
CHUNK = 1 << 20  # 1 MiB


def _http_get(url: str):
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def _download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")

    log.info("Downloading %s", url)
    with _http_get(url) as response, open(partial, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            handle.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()

    partial.rename(destination)
    return destination


def _find_in_record(record: str, filename_hint: str) -> Optional[str]:
    """Return the download URL of the archive or CSV we need."""
    import json

    with _http_get(ZENODO_API.format(record=record)) as response:
        payload = json.loads(response.read().decode())

    files = payload.get("files", [])
    # Prefer an exact CSV match, then any archive that plausibly contains it.
    for entry in files:
        if entry.get("key", "").lower() == filename_hint.lower():
            return entry["links"]["self"]
    for entry in files:
        key = entry.get("key", "").lower()
        if key.endswith(".zip") and "processed" in key:
            return entry["links"]["self"]
    for entry in files:
        if entry.get("key", "").lower().endswith(".zip"):
            return entry["links"]["self"]
    return None


def _extract_csv(archive: Path, filename: str, target_dir: Path) -> Optional[Path]:
    """Pull one named CSV out of a zip archive, flattening its path."""
    with zipfile.ZipFile(archive) as zf:
        match = next(
            (n for n in zf.namelist() if Path(n).name.lower() == filename.lower()),
            None,
        )
        if match is None:
            log.warning("%s not found inside %s", filename, archive.name)
            return None

        target_dir.mkdir(parents=True, exist_ok=True)
        destination = target_dir / filename
        with zf.open(match) as source, open(destination, "wb") as handle:
            shutil.copyfileobj(source, handle)
        return destination


def download_k50(
    record: str,
    filename: str,
    raw_dir: Path,
    force: bool = False,
) -> Path:
    """Ensure ``raw_dir/filename`` exists, downloading it if necessary."""
    raw_dir = Path(raw_dir)
    destination = raw_dir / filename

    if destination.exists() and not force:
        log.info("%s already present, skipping download", destination)
        return destination

    url = _find_in_record(record, filename)
    if url is None:
        raise RuntimeError(
            f"Could not locate {filename} in Zenodo record {record}. "
            "Download it manually and place it in " + str(raw_dir)
        )

    local_name = url.rstrip("/").split("/")[-1]
    archive = _download_file(url, raw_dir / local_name)

    if archive.suffix.lower() == ".zip":
        extracted = _extract_csv(archive, filename, raw_dir)
        if extracted is None:
            raise RuntimeError(
                f"{filename} was not inside {archive.name}. "
                f"Extract it manually into {raw_dir}."
            )
        return extracted

    if archive.name != filename:
        archive.rename(destination)
    return destination
