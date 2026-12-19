"""Lossless, bounded source-packet storage; raw identity is independent of gzip."""

import gzip
import hashlib
import io
from pathlib import Path, PureWindowsPath


class SourceArchiveError(ValueError):
    """Archived source bytes do not satisfy the declared raw identity or bounds."""


def pack_response(raw: bytes) -> bytes:
    stream = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=6, mtime=0) as handle:
        handle.write(raw)
    return stream.getvalue()


def unpack_response(packed: bytes, *, raw_sha256: str, raw_bytes: int, max_raw_bytes: int) -> bytes:
    if (
        type(raw_bytes) is not int
        or type(max_raw_bytes) is not int
        or not 0 <= raw_bytes <= max_raw_bytes
    ):
        raise SourceArchiveError("invalid raw response bounds")
    if (
        not isinstance(raw_sha256, str)
        or len(raw_sha256) != 64
        or any(c not in "0123456789abcdef" for c in raw_sha256)
    ):
        raise SourceArchiveError("canonical raw SHA256 required")
    if len(packed) > max_raw_bytes + 65536:
        raise SourceArchiveError("encoded response exceeds bounded envelope")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(packed), mode="rb") as handle:
            raw = handle.read(raw_bytes + 1)
    except (OSError, EOFError) as error:
        raise SourceArchiveError("invalid or truncated gzip source") from error
    if len(raw) != raw_bytes or hashlib.sha256(raw).hexdigest() != raw_sha256:
        raise SourceArchiveError("restored source size or raw SHA256 differs")
    return raw


def read_retained_response(folder: Path, receipt: dict, *, max_raw_bytes: int) -> bytes:
    """Validate storage identity, restore original HTTP bytes, preserve raw accounting."""
    name = receipt["file"].replace("\\", "/")
    if PureWindowsPath(name).drive:
        raise SourceArchiveError("retained source path must be relative")
    path = (folder / name).resolve()
    try:
        path.relative_to(folder.resolve())
    except ValueError as error:
        raise SourceArchiveError("retained source path leaves its root") from error
    mode = receipt.get("storage_format", "raw")
    if mode not in ["raw", "gzip"]:
        raise SourceArchiveError("unknown source storage encoding")
    limit = max_raw_bytes + (65536 if mode == "gzip" else 0)
    with path.open("rb") as handle:
        stored = handle.read(limit + 1)
    if len(stored) > limit or len(stored) != receipt.get("retained_bytes", receipt.get("bytes")):
        raise SourceArchiveError("retained response size differs from its receipt")
    if hashlib.sha256(stored).hexdigest() != receipt["sha256"]:
        raise SourceArchiveError("retained response SHA256 differs")
    if mode == "gzip":
        raw = unpack_response(
            stored,
            raw_sha256=receipt["raw_response_sha256"],
            raw_bytes=receipt["raw_response_bytes"],
            max_raw_bytes=max_raw_bytes,
        )
    else:
        raw = stored
    if len(raw) != receipt.get("charged_payload_bytes", receipt.get("bytes")):
        raise SourceArchiveError("original payload accounting differs from restored bytes")
    return raw
