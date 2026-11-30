#!/usr/bin/env python3
"""Extract only FineMI label vectors from the tails of official Figshare MAT files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTICLE_ID = 24123303
ARTICLE_VERSION = 3
ARTICLE_API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
DOI = "10.6084/m9.figshare.24123303.v3"
TAIL_BYTES = 8192
LABEL_FILE_PATTERN = re.compile(r"^subject(?P<subject>\d+)_data_label\.mat$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "fine_mi_fjmi" / "_source" / "official_labels.json",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "raw"
        / "fine_mi_fjmi"
        / "_source"
        / "figshare_article.json",
    )
    return parser.parse_args()


def parse_matlab_label_tail(fragment: bytes) -> list[int]:
    """Parse the terminal uncompressed MATLAB v5 matrix named ``label``."""

    candidates: list[list[int]] = []
    for offset in range(0, len(fragment) - 8):
        element_type, size = struct.unpack_from("<II", fragment, offset)
        if element_type != 14 or offset + 8 + size != len(fragment):
            continue
        matrix = memoryview(fragment)[offset + 8 :]
        try:
            labels = _parse_label_matrix(matrix)
        except ValueError:
            continue
        candidates.append(labels)
    if len(candidates) != 1:
        raise ValueError(f"expected one terminal MATLAB label matrix, found {len(candidates)}")
    return candidates[0]


def _parse_label_matrix(matrix: memoryview) -> list[int]:
    cursor = 0
    array_flags, cursor = _read_element(matrix, cursor, expected_type=6)
    if len(array_flags) != 8 or (struct.unpack_from("<I", array_flags, 0)[0] & 0xFF) != 14:
        raise ValueError("label matrix is not MATLAB int64")
    dimensions, cursor = _read_element(matrix, cursor, expected_type=5)
    if len(dimensions) != 8 or struct.unpack("<ii", dimensions) != (1, 320):
        raise ValueError("label matrix dimensions are not 1 x 320")
    name, cursor = _read_element(matrix, cursor, expected_type=1)
    if bytes(name) != b"label":
        raise ValueError("terminal MATLAB matrix is not named label")
    values, cursor = _read_element(matrix, cursor, expected_type=12)
    if cursor != len(matrix) or len(values) != 320 * 8:
        raise ValueError("label matrix payload size is invalid")
    labels = list(struct.unpack("<320q", values))
    if sorted(set(labels)) != list(range(1, 9)) or any(labels.count(label) != 40 for label in range(1, 9)):
        raise ValueError("FineMI label vector is not balanced 8 x 40")
    return [int(value) for value in labels]


def _read_element(matrix: memoryview, cursor: int, *, expected_type: int) -> tuple[memoryview, int]:
    if cursor + 8 > len(matrix):
        raise ValueError("truncated MATLAB element tag")
    element_type, size = struct.unpack_from("<II", matrix, cursor)
    if element_type != expected_type:
        raise ValueError(f"unexpected MATLAB element type {element_type}; expected {expected_type}")
    start = cursor + 8
    end = start + size
    padded_end = end + (-size % 8)
    if padded_end > len(matrix):
        raise ValueError("truncated MATLAB element payload")
    return matrix[start:end], padded_end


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
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=2, pool_maxsize=2))
    return session


def request_metadata(
    session: requests.Session,
    *,
    metadata_path: Path,
) -> tuple[dict[str, Any], list[tuple[int, dict[str, Any]]]]:
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        response = session.get(ARTICLE_API_URL, timeout=60)
        response.raise_for_status()
        metadata = response.json()
    if int(metadata.get("id", -1)) != ARTICLE_ID or int(metadata.get("version", -1)) != ARTICLE_VERSION:
        raise RuntimeError("FineMI Figshare article id/version changed")
    records = []
    for item in metadata.get("files", []):
        match = LABEL_FILE_PATTERN.fullmatch(str(item.get("name", "")))
        if match:
            records.append((int(match.group("subject")), item))
    records.sort(key=lambda pair: pair[0])
    if [subject for subject, _ in records] != list(range(1, 19)):
        raise RuntimeError("FineMI Figshare metadata does not contain all 18 label files")
    return metadata, records


def fetch_tail(
    session: requests.Session,
    item: dict[str, Any],
    *,
    attempts: int = 8,
) -> tuple[bytes, str]:
    expected_size = int(item["size"])
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(
                str(item["download_url"]),
                headers={"Range": f"bytes=-{TAIL_BYTES}"},
                timeout=120,
            )
            if response.status_code != 206 or len(response.content) != TAIL_BYTES:
                raise RuntimeError(
                    f"range request returned status={response.status_code} bytes={len(response.content)}"
                )
            expected_range = f"bytes {expected_size - TAIL_BYTES}-{expected_size - 1}/{expected_size}"
            observed_range = response.headers.get("Content-Range")
            if observed_range != expected_range:
                raise RuntimeError(f"unexpected Content-Range: {observed_range}")
            return response.content, observed_range
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if attempt == attempts:
                break
            print(f"retry FineMI labels {item['name']}: attempt={attempt}/{attempts} error={exc}")
            time.sleep(min(2**attempt, 30))
    assert last_error is not None
    raise RuntimeError(f"failed FineMI label range request: {item['name']}") from last_error


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    subjects = []
    with resilient_session() as session:
        _, files = request_metadata(session, metadata_path=args.metadata)
        for subject, item in files:
            tail, content_range = fetch_tail(session, item)
            labels = parse_matlab_label_tail(tail)
            subjects.append(
                {
                    "subject": subject,
                    "labels": labels,
                    "label_counts": {str(label): labels.count(label) for label in range(1, 9)},
                    "source_file_id": int(item["id"]),
                    "source_file_name": item["name"],
                    "source_file_size": int(item["size"]),
                    "source_file_md5_from_figshare": item["computed_md5"],
                    "download_url": item["download_url"],
                    "content_range": content_range,
                    "tail_sha256": hashlib.sha256(tail).hexdigest(),
                    "matrix_location": "terminal MATLAB v5 matrix named label",
                }
            )
            print(f"FineMI subject {subject}: labels=320 balanced=8x40")
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_key": "fine_mi_fjmi",
        "doi": DOI,
        "figshare_article_id": ARTICLE_ID,
        "figshare_article_version": ARTICLE_VERSION,
        "extraction": (
            "HTTP byte-range request for the final 8192 bytes of each official subject*_data_label.mat; "
            "only the terminal uncompressed MATLAB v5 int64 matrix named label is retained"
        ),
        "source_md5_scope": "Figshare metadata only; full EEG MAT payload was intentionally not downloaded",
        "subjects": subjects,
    }
    write_json(args.output, payload)
    print(f"Wrote FineMI official labels: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
