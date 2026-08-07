from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

DEFAULT_TOKEN_URL = "https://auth.cmegroup.com/as/token.oauth2"
DEFAULT_LIST_URL = "https://datamine.new.cmegroup.com/api/list_entitlements_files"
DEFAULT_DOWNLOAD_URL = "https://datamine.new.cmegroup.com/cme/api/v2/download"
DEFAULT_DATASET_CODE = "BASPLS_CBOT"
USER_AGENT = "AICrops-CME-Downloader/1.0"
MAX_RETRIES = 5
TIMEOUT = (30, 300)


class CMEError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_json(response: requests.Response) -> dict[str, Any]:
    try:
        payload = response.json()
        return payload if isinstance(payload, dict) else {}
    except ValueError:
        return {}


def request_with_retries(session: requests.Session, method: str, url: str, **kwargs: Any) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = session.request(method, url, timeout=TIMEOUT, allow_redirects=True, **kwargs)
            if response.status_code == 200:
                return response
            if response.status_code in {429, 500, 502, 503, 504}:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt
                time.sleep(min(delay, 30))
                continue
            payload = safe_json(response)
            raise CMEError(
                f"HTTP {response.status_code} from CME at {urlparse(url).path}: "
                f"{payload.get('error', 'unknown_error')}: "
                f"{payload.get('error_description', 'No description provided.')}"
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            if attempt == MAX_RETRIES - 1:
                break
            time.sleep(min(2 ** attempt, 30))
    raise CMEError(f"CME request failed after retries: {last_error}")


def get_access_token(session: requests.Session, token_url: str, api_id: str, api_password: str) -> str:
    response = request_with_retries(
        session,
        "POST",
        token_url,
        data={"grant_type": "client_credentials"},
        auth=(api_id, api_password),
    )
    token = safe_json(response).get("access_token")
    if not token:
        raise CMEError("OAuth succeeded but CME returned no access_token.")
    return str(token)


def list_all_entitled_files(session: requests.Session, list_url: str, dataset_code: str) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    next_url: str | None = list_url
    params: dict[str, Any] | None = {"dataset_code": dataset_code, "limit": 1000, "offset": 0}

    while next_url:
        response = request_with_retries(session, "GET", next_url, params=params)
        payload = safe_json(response)
        for dataset in payload.get("data", []):
            if dataset.get("dataset_code") != dataset_code:
                continue
            for item in dataset.get("files", []):
                row = dict(item)
                row["dataset_code"] = dataset.get("dataset_code")
                row["dataset_name"] = dataset.get("dataset_name")
                row["period_date"] = dataset.get("period_date")
                files.append(row)
        paging = payload.get("paging") or {}
        next_value = paging.get("next")
        next_url = str(next_value) if next_value else None
        params = None

    unique: dict[str, dict[str, Any]] = {}
    for item in files:
        file_id = str(item.get("file_id", ""))
        if file_id:
            unique[file_id] = item
    return sorted(unique.values(), key=lambda item: (str(item.get("period_date", "")), str(item.get("file_name", ""))))


def validate_download(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise CMEError(f"Downloaded file is empty: {path}")
    with path.open("rb") as handle:
        prefix = handle.read(512).lstrip().lower()
    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html"):
        raise CMEError(f"CME returned HTML instead of market data: {path.name}")


def download_one(
    session: requests.Session,
    download_url: str,
    item: dict[str, Any],
    raw_root: Path,
) -> dict[str, Any]:
    file_id = str(item["file_id"])
    file_name = str(item.get("file_name") or f"{file_id}.bin")
    period_date = str(item.get("period_date") or "unknown")

    if len(period_date) == 8 and period_date.isdigit():
        destination_dir = raw_root / period_date[0:4] / period_date[4:6] / period_date[6:8]
    else:
        destination_dir = raw_root / "unknown_date"

    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / file_name
    metadata_path = destination.with_suffix(destination.suffix + ".metadata.json")

    if destination.exists() and metadata_path.exists():
        existing_hash = sha256_file(destination)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sha256") == existing_hash:
            return {
                "status": "skipped",
                "file_id": file_id,
                "file_name": file_name,
                "period_date": period_date,
                "local_path": str(destination),
                "size_bytes": destination.stat().st_size,
                "sha256": existing_hash,
                "downloaded_at_utc": metadata.get("downloaded_at_utc", ""),
                "error": "",
            }
        raise CMEError(f"Existing file hash mismatch: {destination}")

    api_download_link = item.get("api_download_link")
    url = str(api_download_link) if api_download_link else download_url
    params = None if api_download_link else {"fid": file_id}

    with tempfile.NamedTemporaryFile(mode="wb", delete=False, dir=destination_dir, prefix=".cme_", suffix=".part") as temp_handle:
        temp_path = Path(temp_handle.name)

    try:
        with session.get(url, params=params, timeout=TIMEOUT, stream=True, allow_redirects=True) as response:
            if response.status_code != 200:
                payload = safe_json(response)
                raise CMEError(
                    f"Download failed for {file_name}: HTTP {response.status_code}, "
                    f"{payload.get('error', 'unknown_error')}"
                )
            content_type = response.headers.get("Content-Type", "")
            with temp_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)

        validate_download(temp_path)
        temp_path.replace(destination)
        digest = sha256_file(destination)
        downloaded_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "dataset_code": item.get("dataset_code"),
            "dataset_name": item.get("dataset_name"),
            "period_date": period_date,
            "file_id": file_id,
            "original_filename": file_name,
            "downloaded_at_utc": downloaded_at,
            "source_url": url,
            "content_type": content_type,
            "size_bytes": destination.stat().st_size,
            "sha256": digest,
            "raw_file_modified": False,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {
            "status": "downloaded",
            "file_id": file_id,
            "file_name": file_name,
            "period_date": period_date,
            "local_path": str(destination),
            "size_bytes": destination.stat().st_size,
            "sha256": digest,
            "downloaded_at_utc": downloaded_at,
            "error": "",
        }
    finally:
        temp_path.unlink(missing_ok=True)


def write_manifest(rows: list[dict[str, Any]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "status",
        "file_id",
        "file_name",
        "period_date",
        "local_path",
        "size_bytes",
        "sha256",
        "downloaded_at_utc",
        "error",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    load_dotenv()
    api_id = os.getenv("CME_API_ID")
    api_password = os.getenv("CME_API_PASSWORD")
    dataset_code = os.getenv("CME_DATASET_CODE", DEFAULT_DATASET_CODE)
    token_url = os.getenv("CME_OAUTH_TOKEN_URL", DEFAULT_TOKEN_URL)
    list_url = os.getenv("CME_LIST_API_URL", DEFAULT_LIST_URL)
    download_url = os.getenv("CME_DOWNLOAD_API_URL", DEFAULT_DOWNLOAD_URL)
    raw_root = Path(os.getenv("AICROPS_CME_DATA_ROOT", "data/raw/cme/cbot_settlements"))
    manifest_path = Path(os.getenv("AICROPS_CME_MANIFEST", "data/manifests/cme_cbot_settlements.csv"))

    if not api_id or not api_password:
        print("ERROR: CME_API_ID or CME_API_PASSWORD is missing from .env.", file=sys.stderr)
        return 2

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        token = get_access_token(session, token_url, api_id, api_password)
        session.headers.update({"Authorization": f"Bearer {token}"})
        files = list_all_entitled_files(session, list_url, dataset_code)
        if not files:
            print(f"No accessible files found for {dataset_code}.")
            return 3

        print(f"Accessible files found: {len(files)}")
        rows: list[dict[str, Any]] = []
        for index, item in enumerate(files, start=1):
            name = item.get("file_name", item.get("file_id", "unknown"))
            print(f"[{index}/{len(files)}] {name}")
            try:
                rows.append(download_one(session, download_url, item, raw_root))
            except Exception as exc:
                rows.append({
                    "status": "failed",
                    "file_id": str(item.get("file_id", "")),
                    "file_name": str(item.get("file_name", "")),
                    "period_date": str(item.get("period_date", "")),
                    "local_path": "",
                    "size_bytes": "",
                    "sha256": "",
                    "downloaded_at_utc": "",
                    "error": str(exc),
                })

        write_manifest(rows, manifest_path)
        downloaded = sum(row["status"] == "downloaded" for row in rows)
        skipped = sum(row["status"] == "skipped" for row in rows)
        failed = sum(row["status"] == "failed" for row in rows)
        dates = sorted(row["period_date"] for row in rows if str(row.get("period_date", "")).isdigit())

        print("\nCME download complete")
        print(f"Downloaded: {downloaded}")
        print(f"Skipped:    {skipped}")
        print(f"Failed:     {failed}")
        if dates:
            print(f"Date range: {dates[0]} to {dates[-1]}")
        print(f"Raw files:  {raw_root}")
        print(f"Manifest:   {manifest_path}")
        return 1 if failed else 0
    except CMEError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())