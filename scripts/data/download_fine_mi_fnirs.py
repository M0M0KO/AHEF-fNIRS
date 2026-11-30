#!/usr/bin/env python3
"""Download only the fNIRS subset of the public FineMI Figshare archive."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.exceptions import HTTPError
from urllib3.util.retry import Retry

try:
    from remotezip import RemoteIOError, RemoteZip
except ImportError:  # Download-only dependency; parsing helpers remain importable.
    RemoteZip = None

    class RemoteIOError(Exception):
        pass


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTICLE_ID = 24123303
ARTICLE_VERSION = 3
ARCHIVE_FILE_ID = 42320127
ARCHIVE_NAME = "FineMI.zip"
ARCHIVE_MD5 = "854cadf931906493849e62a9c71f1ac2"
ARCHIVE_URL = f"https://ndownloader.figshare.com/files/{ARCHIVE_FILE_ID}"
ARTICLE_API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
DOI = "10.6084/m9.figshare.24123303.v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "fine_mi_fjmi",
    )
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--subject", type=int, choices=range(1, 19), default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def is_selected_member(filename: str, *, subject: int | None = None) -> bool:
    """Return whether a FineMI ZIP member is required for fNIRS analysis."""

    path = PurePosixPath(filename)
    if not path.parts or path.parts[0] != "FineMI" or path.name == "":
        return False
    if path.as_posix() == "FineMI/channel_location_64_neuroscan.locs":
        return subject is None
    if len(path.parts) < 4 or path.parts[2] != "fNIRS":
        return False
    if subject is None:
        return path.parts[1] in {f"subject{index}" for index in range(1, 19)}
    return path.parts[1] == f"subject{subject}"


def selected_infos(infos: Iterable[Any], *, subject: int | None = None) -> list[Any]:
    return [info for info in infos if not info.is_dir() and is_selected_member(info.filename, subject=subject)]


def safe_relative_path(filename: str) -> Path:
    path = PurePosixPath(filename)
    if not path.parts or path.parts[0] != "FineMI":
        raise ValueError(f"unexpected FineMI archive member: {filename}")
    relative_parts = path.parts[1:]
    if not relative_parts or any(part in {"", ".", ".."} for part in relative_parts):
        raise ValueError(f"unsafe FineMI archive member: {filename}")
    return Path(*relative_parts)


def request_article_metadata() -> dict[str, Any]:
    response = requests.get(ARTICLE_API_URL, timeout=60)
    response.raise_for_status()
    metadata = response.json()
    if int(metadata.get("id", -1)) != ARTICLE_ID or int(metadata.get("version", -1)) != ARTICLE_VERSION:
        raise RuntimeError("FineMI Figshare article id/version changed")
    archive = next((item for item in metadata.get("files", []) if int(item.get("id", -1)) == ARCHIVE_FILE_ID), None)
    if archive is None:
        raise RuntimeError(f"FineMI archive file {ARCHIVE_FILE_ID} is missing from Figshare metadata")
    if archive.get("name") != ARCHIVE_NAME or archive.get("computed_md5") != ARCHIVE_MD5:
        raise RuntimeError("FineMI archive name or MD5 changed")
    return metadata


def resilient_session() -> requests.Session:
    retry = Retry(
        total=12,
        connect=12,
        read=12,
        status=12,
        backoff_factor=1.0,
        status_forcelist=(408, 429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
    session = requests.Session()
    session.mount("https://", adapter)
    return session


def extract_member(
    archive: RemoteZip,
    info: Any,
    destination: Path,
    *,
    overwrite: bool,
    retries: int = 8,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == info.file_size and not overwrite:
        return "existing"
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        partial.unlink(missing_ok=True)
        try:
            with archive.open(info) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            if partial.stat().st_size != info.file_size:
                raise IOError(
                    f"FineMI member size mismatch for {info.filename}: "
                    f"{partial.stat().st_size} != {info.file_size}"
                )
            partial.replace(destination)
            return "downloaded"
        except (HTTPError, RemoteIOError, requests.RequestException, OSError, EOFError) as exc:
            last_error = exc
            partial.unlink(missing_ok=True)
            if attempt == retries:
                break
            print(f"retry FineMI member {info.filename}: attempt={attempt}/{retries} error={exc}")
            time.sleep(min(2**attempt, 30))
    assert last_error is not None
    raise RuntimeError(f"failed to download FineMI member after {retries} attempts: {info.filename}") from last_error


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    if RemoteZip is None:
        raise RuntimeError(
            "FineMI download requires remotezip; install it with "
            "`python -m pip install -r requirements.txt`."
        )
    args = parse_args()
    output_dir = args.output_dir.resolve()
    source_dir = output_dir / "_source"
    metadata = request_article_metadata()
    write_json(source_dir / "figshare_article.json", metadata)

    with resilient_session() as session, RemoteZip(ARCHIVE_URL, session=session, timeout=120) as archive:
        infos = selected_infos(archive.infolist(), subject=args.subject)
        if not infos:
            raise RuntimeError("FineMI archive selection produced no files")
        records = [
            {
                "archive_path": info.filename,
                "local_path": safe_relative_path(info.filename).as_posix(),
                "size_bytes": int(info.file_size),
                "compressed_size_bytes": int(info.compress_size),
                "crc32": f"{int(info.CRC):08x}",
            }
            for info in infos
        ]
        selection = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_key": "fine_mi_fjmi",
            "title": "FineMI EEG-fNIRS motor imagery of multiple unilateral upper-limb joints",
            "doi": DOI,
            "figshare_article_id": ARTICLE_ID,
            "figshare_article_version": ARTICLE_VERSION,
            "archive_file_id": ARCHIVE_FILE_ID,
            "archive_name": ARCHIVE_NAME,
            "archive_md5": ARCHIVE_MD5,
            "selection": "FineMI/subject*/fNIRS/** plus the repository channel-location file",
            "subject_filter": args.subject,
            "selected_file_count": len(records),
            "selected_size_bytes": sum(item["size_bytes"] for item in records),
            "selected_compressed_size_bytes": sum(item["compressed_size_bytes"] for item in records),
            "members": records,
        }
        write_json(source_dir / "fnirs_selection_manifest.json", selection)
        if args.manifest_only:
            print(
                f"FineMI fNIRS manifest: files={len(records)} "
                f"compressed={selection['selected_compressed_size_bytes'] / 1024**2:.1f} MiB "
                f"uncompressed={selection['selected_size_bytes'] / 1024**2:.1f} MiB"
            )
            return 0

        counts = {"downloaded": 0, "existing": 0}
        for info in tqdm(infos, desc="FineMI fNIRS members", unit="file"):
            status = extract_member(
                archive,
                info,
                output_dir / safe_relative_path(info.filename),
                overwrite=args.overwrite,
            )
            counts[status] += 1

    subjects = sorted(path.name for path in output_dir.glob("subject*") if path.is_dir())
    status = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "downloaded_files": counts["downloaded"],
        "existing_files": counts["existing"],
        "selected_files": len(records),
        "subjects_present": subjects,
        "complete_subject_count": len(subjects),
        "subject_filter": args.subject,
    }
    write_json(source_dir / "download_status.json", status)
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
