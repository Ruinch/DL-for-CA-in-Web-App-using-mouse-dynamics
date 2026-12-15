"""Download one pinned original archive and verify its published LFS SHA-256."""

import time
import urllib.request
import zipfile
from pathlib import Path

from .common import ROOT, save_json, sha256


REVISION = "ab4a10050a2a5c3a9b36c126a409f1898a589059"
EXPECTED_SHA256 = "7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a"
URL = ("https://huggingface.co/datasets/Mireu-Lab/CIC-IDS/resolve/"
       f"{REVISION}/ZIP/GeneratedLabelledFlows.zip?download=true")


def download_dataset():
    directory = ROOT / "data" / "raw"
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "GeneratedLabelledFlows.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        for attempt in range(3):
            try:
                request = urllib.request.Request(URL, headers={"User-Agent": "DLC-assignment/1"})
                with urllib.request.urlopen(request, timeout=120) as source, open(temporary, "wb") as target:
                    while block := source.read(1024 * 1024):
                        target.write(block)
                if sha256(temporary) != EXPECTED_SHA256:
                    raise ValueError("Archive SHA-256 differs from the pinned source.")
                temporary.replace(archive)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    actual_hash = sha256(archive)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError("Existing archive has a different SHA-256. Check its provenance.")
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            if item.is_dir() or not item.filename.lower().endswith(".csv"):
                continue
            # Use just the filename so archive paths cannot escape data/raw.
            destination = directory / Path(item.filename).name
            if not destination.exists() or destination.stat().st_size != item.file_size:
                with source.open(item) as incoming, open(destination, "wb") as outgoing:
                    while block := incoming.read(1024 * 1024):
                        outgoing.write(block)
    save_json(directory / "source.json", {
        "publisher": "Canadian Institute for Cybersecurity, UNB",
        "official_page": "https://www.unb.ca/cic/datasets/ids-2017.html",
        "mirror_url": URL, "mirror_revision": REVISION,
        "archive_sha256": actual_hash, "archive_bytes": archive.stat().st_size,
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print("Verified and extracted", archive.name, flush=True)
