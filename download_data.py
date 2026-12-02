"""Download and verify the exact catalog supplied with this project."""
import hashlib
from pathlib import Path
from urllib.request import urlopen, Request

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
EXPECTED = "b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd"
DEST = Path(__file__).resolve().parent / "data.csv"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def download():
    if DEST.exists() and digest(DEST) == EXPECTED:
        print("Catalog verified")
        return
    tmp = DEST.with_suffix(".tmp")
    try:
        with urlopen(Request(URL, headers={"User-Agent": "Musik/1.0"}), timeout=120) as response, tmp.open("wb") as out:
            for chunk in iter(lambda: response.read(65536), b""):
                out.write(chunk)
        if digest(tmp) != EXPECTED:
            raise ValueError("Dataset SHA-256 mismatch")
        tmp.replace(DEST)
        print("Catalog downloaded and verified")
    finally:
        tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    download()
    from indian import download_catalog
    download_catalog()
