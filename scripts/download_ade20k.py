"""Download the public ADE20K Scene Parsing Benchmark archive."""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


ARCHIVE_URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"


def download_archive(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": "Surface-Intelligence dataset setup"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        with destination.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(
                        f"\rDownloaded {downloaded / total:.1%}",
                        end="",
                        flush=True,
                    )
    print()


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.filename}")
        zipped.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/ADEChallengeData2016")
    parser.add_argument("--url", default=ARCHIVE_URL)
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    expected = (
        output / "images" / "training",
        output / "images" / "validation",
        output / "annotations" / "training",
        output / "annotations" / "validation",
    )
    if all(path.is_dir() for path in expected):
        print(f"ADE20K is already present at {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    archive = output.parent / "ADEChallengeData2016.zip"
    if not archive.is_file():
        print(f"Downloading ADE20K from {args.url}")
        download_archive(args.url, archive)

    if not zipfile.is_zipfile(archive):
        archive.unlink(missing_ok=True)
        raise SystemExit("The downloaded file is not a valid ZIP archive.")

    safe_extract(archive, output.parent)
    missing = [str(path) for path in expected if not path.is_dir()]
    if missing:
        raise SystemExit(
            "Archive extraction completed, but expected directories are missing: "
            + ", ".join(missing)
        )

    if not args.keep_archive:
        archive.unlink(missing_ok=True)
    print(f"ADE20K extracted to {output}")


if __name__ == "__main__":
    main()
