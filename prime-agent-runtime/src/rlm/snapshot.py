"""Versioned durable storage for Python kernel namespace snapshots.

The legacy reader/writer stays in :mod:`rlm.repl`. This module implements the
explicitly opted-in CAS v2 representation. It never guesses whether a Python
value changed: callers serialize every eligible name on the kernel thread.
"""

from __future__ import annotations

import contextlib
import datetime
import decimal
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from typing import Any

from .snapshot_serializer import SnapshotPathMetrics, SnapshotSerializationMetrics, dump_snapshot_value
from .snapshot_restore import prepare_restored_values
from .snapshot_safety import load_snapshot_value

CAS_FORMAT = "prime-agent-kernel-snapshot-cas"
CAS_VERSION = 2
CAS_FORMAT_MARKER = b"prime-agent-kernel-snapshot-cas-v2\n"
FORMAT_FILENAME = "FORMAT"
CURRENT_FILENAME = "CURRENT.json"
BLOBS_DIRNAME = "blobs"
GENERATIONS_DIRNAME = "generations"
MAX_POINTER_BYTES = 16 * 1024
MAX_GENERATION_BYTES = 512 * 1024 * 1024
DEFAULT_SNAPSHOT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES = 16 * 1024 * 1024
MAX_GC_ENTRIES = 4096
MAX_GC_DELETIONS = 128
# Per-root ceiling for cached reusable blobs (A5). Mirrors the default aggregate
# snapshot cap so a full default-sized namespace can be reused between saves.
MAX_SNAPSHOT_CACHE_BYTES = 256 * 1024 * 1024
# Digests whose on-disk blob this process already wrote or verified (A5). Bounds
# unbounded growth of the trust set across a long-lived kernel.
MAX_VERIFIED_DIGESTS = 4096
# Share of a snapshot time budget spent serializing; the rest is reserved for
# the durable write phase so a partial result still commits before the host's
# hard execution timeout aborts the request (A6).
SNAPSHOT_BUDGET_SERIALIZATION_SHARE = 0.75
# Bounded dropped-name list in the wire result; the generation keeps the full list.
DROPPED_NAMES_RESULT_LIMIT = 8

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_GENERATION_RE = re.compile(r"^[0-9a-f]{32}$")
_ACTIVE_RESTORE_LOCK = threading.RLock()
_ACTIVE_RESTORE_BLOBS: dict[str, dict[str, int]] = {}


class SnapshotStoreError(Exception):
    """A visible snapshot format, integrity, or persistence failure."""


class SnapshotSizeLimitExceeded(Exception):
    pass


class CappedWriter:
    def __init__(self, sink: Any, limit: int) -> None:
        self._sink = sink
        self._limit = limit
        self.written = 0

    def write(self, chunk: Any) -> int:
        size = len(chunk)
        if self.written + size > self._limit:
            raise SnapshotSizeLimitExceeded()
        self._sink.write(chunk)
        self.written += size
        return size

    def write_segments(self, segments: tuple[memoryview | bytes, ...]) -> int:
        size = sum(len(segment) for segment in segments)
        if self.written + size > self._limit:
            raise SnapshotSizeLimitExceeded()
        for segment in segments:
            self.write(segment)
        return size


class _NullWriter:
    def write(self, chunk: Any) -> int:
        return len(chunk)


def cas_state_present(root: str) -> bool:
    """True for any filesystem entry at the v2 root, including broken links."""
    return os.path.lexists(_os_path(root))


def cas_root_for_legacy_path(path: str) -> str:
    """Derive the v2 sibling used when an older host supplies only `path`."""
    return f"{path[:-len('.dill')]}.v2" if path.endswith(".dill") else f"{path}.v2"


def manifest_path_for_legacy_path(path: str) -> str:
    """Derive the legacy manifest sibling from a payload path.

    Restore requests carry only the payload path; the writer commits the
    manifest next to it with the same basename and a `.json` extension.
    """
    return f"{path[:-len('.dill')]}.json" if path.endswith(".dill") else f"{path}.json"


def _thread_cpu_ns() -> int | None:
    clock = getattr(time, "thread_time_ns", None)
    return clock() if clock is not None else None


def _elapsed_ms(start: int | None, end: int | None) -> float | None:
    if start is None or end is None or end < start:
        return None
    return (end - start) / 1_000_000


def _safe_str(error: BaseException) -> str:
    try:
        return str(error)
    except BaseException:
        return "<exception str() failed>"


# Classic Windows APIs reject long paths: directory creation fails from 248
# characters (MAX_PATH - 12) and other file operations from 260. The
# extended-length marker opts absolute paths into the Unicode APIs that accept
# long paths; stored and logged paths stay plain.
_WINDOWS_LONG_PATH_THRESHOLD = 248


def _os_path(path: str, *, extra_length: int = 0) -> str:
    """Path to hand to the operating system, extended-length on Windows."""
    if os.name != "nt" or not os.path.isabs(path) or path.startswith("\\\\?\\"):
        return path
    if len(path) + extra_length < _WINDOWS_LONG_PATH_THRESHOLD:
        return path
    normalized = os.path.abspath(path)
    if normalized.startswith("\\\\.\\"):
        return normalized
    if normalized.startswith("\\\\"):
        return "\\\\?\\UNC\\" + normalized[2:]
    return "\\\\?\\" + normalized


def _plain_path(path: str) -> str:
    """Remove an extended-length prefix applied by `_os_path`."""
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _real_path(path: str) -> str:
    return _plain_path(os.path.realpath(_os_path(path)))


def _is_reparse(info: os.stat_result) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & reparse_flag)


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _require_absolute_root(root: str) -> str:
    if not isinstance(root, str) or not os.path.isabs(root):
        raise SnapshotStoreError("CAS root must be an absolute path")
    return os.path.abspath(root)


def _require_directory(path: str) -> os.stat_result:
    try:
        info = os.lstat(_os_path(path))
    except OSError as error:
        raise SnapshotStoreError(f"snapshot directory unavailable: {_safe_str(error)}") from error
    if _is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise SnapshotStoreError("snapshot directory is not a plain directory")
    return info


def _owned_path(root: str, *parts: str) -> str:
    candidate = os.path.abspath(os.path.join(root, *parts))
    try:
        if os.path.commonpath((root, candidate)) != root:
            raise SnapshotStoreError("snapshot path escapes CAS root")
    except ValueError as error:
        raise SnapshotStoreError("snapshot path is on a different volume") from error
    return candidate


def _require_owned_parent(root: str, path: str) -> None:
    parent = os.path.dirname(path)
    _require_directory(root)
    _require_directory(parent)
    root_real = _real_path(root)
    parent_real = _real_path(parent)
    try:
        if os.path.commonpath((root_real, parent_real)) != root_real:
            raise SnapshotStoreError("snapshot parent escapes CAS root")
    except ValueError as error:
        raise SnapshotStoreError("snapshot parent is on a different volume") from error


def _read_regular_file(path: str, *, max_bytes: int, expected_size: int | None = None) -> bytes:
    try:
        before = os.lstat(_os_path(path))
    except OSError as error:
        raise SnapshotStoreError(f"snapshot file missing: {os.path.basename(path)}") from error
    if _is_reparse(before) or not stat.S_ISREG(before.st_mode):
        raise SnapshotStoreError(f"snapshot file is not a plain file: {os.path.basename(path)}")
    if before.st_size > max_bytes:
        raise SnapshotStoreError(f"snapshot file exceeds metadata limit: {os.path.basename(path)}")
    if expected_size is not None and before.st_size != expected_size:
        raise SnapshotStoreError(f"snapshot file size mismatch: {os.path.basename(path)}")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(_os_path(path), flags)
    except OSError as error:
        raise SnapshotStoreError(f"snapshot file open failed: {os.path.basename(path)}") from error
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or not _same_file(before, opened):
            raise SnapshotStoreError(f"snapshot file changed while opening: {os.path.basename(path)}")
        chunks: list[bytes] = []
        remaining = opened.st_size
        while remaining:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                raise SnapshotStoreError(f"snapshot file ended early: {os.path.basename(path)}")
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)

    try:
        after = os.lstat(_os_path(path))
    except OSError as error:
        raise SnapshotStoreError(f"snapshot file disappeared: {os.path.basename(path)}") from error
    if _is_reparse(after) or not _same_file(opened, after) or after.st_size != len(data):
        raise SnapshotStoreError(f"snapshot file changed while reading: {os.path.basename(path)}")
    return data


def _read_json_file(path: str, *, max_bytes: int, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _read_regular_file(
        path,
        max_bytes=max_bytes,
        expected_size=expected.get("size") if expected is not None else None,
    )
    if expected is not None and hashlib.sha256(data).hexdigest() != expected.get("sha256"):
        raise SnapshotStoreError(f"snapshot metadata hash mismatch: {os.path.basename(path)}")
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SnapshotStoreError(f"invalid snapshot JSON: {os.path.basename(path)}") from error
    if not isinstance(value, dict):
        raise SnapshotStoreError(f"snapshot JSON is not an object: {os.path.basename(path)}")
    return value


def _encode_json(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _directory_fsync_unsupported(error: OSError) -> bool:
    if error.errno in {errno.EINVAL, errno.ENOTSUP, errno.EBADF}:
        return True
    return os.name == "nt" and error.errno in {errno.EACCES, errno.EPERM}


def _fsync_directory(path: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(_os_path(path), flags)
    except OSError as error:
        if _directory_fsync_unsupported(error):
            return
        raise
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if not _directory_fsync_unsupported(error):
                raise
    finally:
        os.close(fd)


def _atomic_write_bytes(path: str, data: bytes, written: list[int]) -> None:
    parent = os.path.dirname(path)
    temp_dir = _os_path(parent, extra_length=len(os.path.basename(path)) + 14)
    fd, temp_path = tempfile.mkstemp(dir=temp_dir, prefix=os.path.basename(path) + ".", suffix=".tmp")
    temp_path = _plain_path(temp_path)
    try:
        view = memoryview(data)
        while view:
            count = os.write(fd, view)
            if count <= 0:
                raise OSError("short snapshot write")
            written[0] += count
            view = view[count:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(_os_path(temp_path), _os_path(path))
        _fsync_directory(parent)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.remove(_os_path(temp_path))
        except OSError:
            pass


def _validate_format(root: str) -> None:
    marker_path = _owned_path(root, FORMAT_FILENAME)
    _require_owned_parent(root, marker_path)
    marker = _read_regular_file(marker_path, max_bytes=128)
    if marker != CAS_FORMAT_MARKER:
        raise SnapshotStoreError("unsupported or corrupt CAS FORMAT marker")


def _initialize_for_write(root: str, written: list[int]) -> None:
    root = _require_absolute_root(root)
    parent = os.path.dirname(root)
    _require_directory(parent)
    if not os.path.lexists(_os_path(root)):
        os.mkdir(_os_path(root))
        _fsync_directory(parent)
    _require_directory(root)

    marker_path = _owned_path(root, FORMAT_FILENAME)
    if os.path.lexists(_os_path(marker_path)):
        _validate_format(root)
    else:
        with os.scandir(_os_path(root)) as entries:
            if next(entries, None) is not None:
                raise SnapshotStoreError("CAS root has state but its FORMAT marker is missing")
        _atomic_write_bytes(marker_path, CAS_FORMAT_MARKER, written)
        _validate_format(root)

    for dirname in (BLOBS_DIRNAME, GENERATIONS_DIRNAME):
        path = _owned_path(root, dirname)
        if not os.path.lexists(_os_path(path)):
            os.mkdir(_os_path(path))
            _fsync_directory(root)
        _require_directory(path)


def _validate_reference(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SnapshotStoreError(f"CURRENT {field} reference is invalid")
    generation = value.get("generation")
    digest = value.get("sha256")
    size = value.get("size")
    if not isinstance(generation, str) or not _GENERATION_RE.fullmatch(generation):
        raise SnapshotStoreError(f"CURRENT {field} generation is invalid")
    if not isinstance(digest, str) or not _HASH_RE.fullmatch(digest):
        raise SnapshotStoreError(f"CURRENT {field} hash is invalid")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size > MAX_GENERATION_BYTES:
        raise SnapshotStoreError(f"CURRENT {field} size is invalid")
    return {"generation": generation, "sha256": digest, "size": size}


def _read_pointer(root: str, *, required: bool) -> dict[str, Any] | None:
    current_path = _owned_path(root, CURRENT_FILENAME)
    _require_owned_parent(root, current_path)
    if not os.path.lexists(_os_path(current_path)):
        if required:
            raise SnapshotStoreError("CAS FORMAT exists but CURRENT.json is missing")
        return None
    pointer = _read_json_file(current_path, max_bytes=MAX_POINTER_BYTES)
    if pointer.get("format") != CAS_FORMAT or pointer.get("version") != CAS_VERSION:
        raise SnapshotStoreError("CURRENT.json format/version is invalid")
    current = _validate_reference(pointer.get("current"), "current")
    previous_value = pointer.get("previous")
    previous = None if previous_value is None else _validate_reference(previous_value, "previous")
    return {"format": CAS_FORMAT, "version": CAS_VERSION, "current": current, "previous": previous}


def _validate_reason_list(value: Any, field: str) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise SnapshotStoreError(f"generation {field} is invalid")
    result: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("reason"), str):
            raise SnapshotStoreError(f"generation {field} entry is invalid")
        result.append({"name": item["name"], "reason": item["reason"]})
    return result


def _validate_string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SnapshotStoreError(f"generation {field} is invalid")
    if len(set(value)) != len(value):
        raise SnapshotStoreError(f"generation {field} contains duplicates")
    return list(value)


def _read_generation(
    root: str,
    reference: dict[str, Any],
    *,
    max_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES,
    max_variable_bytes: int = DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES,
) -> dict[str, Any]:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise SnapshotStoreError("restore aggregate size cap is invalid")
    if (
        isinstance(max_variable_bytes, bool)
        or not isinstance(max_variable_bytes, int)
        or max_variable_bytes < 0
    ):
        raise SnapshotStoreError("restore per-variable size cap is invalid")
    generation = reference["generation"]
    path = _owned_path(root, GENERATIONS_DIRNAME, f"{generation}.json")
    _require_owned_parent(root, path)
    value = _read_json_file(path, max_bytes=MAX_GENERATION_BYTES, expected=reference)
    if value.get("format") != CAS_FORMAT or value.get("version") != CAS_VERSION:
        raise SnapshotStoreError("generation format/version is invalid")
    if value.get("generation") != generation:
        raise SnapshotStoreError("generation identity does not match CURRENT")

    declared_max_bytes = value.get("maxBytes")
    declared_max_variable_bytes = value.get("maxVariableBytes")
    if (
        isinstance(declared_max_bytes, bool)
        or not isinstance(declared_max_bytes, int)
        or declared_max_bytes < 0
    ):
        raise SnapshotStoreError("generation aggregate size cap is invalid")
    if (
        isinstance(declared_max_variable_bytes, bool)
        or not isinstance(declared_max_variable_bytes, int)
        or declared_max_variable_bytes < 0
    ):
        raise SnapshotStoreError("generation per-variable size cap is invalid")

    entries_value = value.get("entries")
    if not isinstance(entries_value, list):
        raise SnapshotStoreError("generation entries are invalid")
    entries: list[dict[str, Any]] = []
    names: set[str] = set()
    logical_bytes = 0
    for item in entries_value:
        if not isinstance(item, dict):
            raise SnapshotStoreError("generation entry is invalid")
        name = item.get("name")
        digest = item.get("sha256")
        size = item.get("size")
        if not isinstance(name, str) or name in names:
            raise SnapshotStoreError("generation entry name is invalid or duplicated")
        if not isinstance(digest, str) or not _HASH_RE.fullmatch(digest):
            raise SnapshotStoreError("generation blob hash is invalid")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise SnapshotStoreError("generation blob size is invalid")
        if size > declared_max_variable_bytes or size > max_variable_bytes:
            raise SnapshotStoreError(f"generation entry exceeds per-variable restore cap: {name}")
        names.add(name)
        logical_bytes += size
        if logical_bytes > declared_max_bytes or logical_bytes > max_bytes:
            raise SnapshotStoreError("generation entries exceed aggregate restore cap")
        entries.append({"name": name, "sha256": digest, "size": size})

    saved_names = _validate_string_list(value.get("savedNames"), "savedNames")
    if saved_names != sorted(names):
        raise SnapshotStoreError("generation savedNames do not match entries")
    skipped = _validate_reason_list(value.get("skipped"), "skipped")
    pruned = _validate_string_list(value.get("pruned"), "pruned")
    if pruned != sorted(pruned):
        raise SnapshotStoreError("generation pruned names are not sorted")
    dropped_names = _validate_string_list(value.get("dropped", []), "dropped")
    if dropped_names != sorted(dropped_names):
        raise SnapshotStoreError("generation dropped names are not sorted")
    if value.get("logicalSerializedBytes") != logical_bytes:
        raise SnapshotStoreError("generation logical byte count is invalid")
    envelope_bytes = value.get("legacyEnvelopeBytes")
    if isinstance(envelope_bytes, bool) or not isinstance(envelope_bytes, int) or envelope_bytes < 0:
        raise SnapshotStoreError("generation legacy envelope byte count is invalid")
    if envelope_bytes < logical_bytes:
        raise SnapshotStoreError("generation legacy envelope is smaller than its logical blobs")
    if envelope_bytes > declared_max_bytes or envelope_bytes > max_bytes:
        raise SnapshotStoreError("generation exceeds aggregate restore cap")

    return {
        **value,
        "entries": entries,
        "savedNames": saved_names,
        "skipped": skipped,
        "pruned": pruned,
        "dropped": dropped_names,
        "logicalSerializedBytes": logical_bytes,
        "legacyEnvelopeBytes": envelope_bytes,
        "maxBytes": declared_max_bytes,
        "maxVariableBytes": declared_max_variable_bytes,
    }


def _active_root_key(root: str) -> str:
    return os.path.normcase(_real_path(root))


def _register_active(root: str, digests: set[str]) -> None:
    key = _active_root_key(root)
    with _ACTIVE_RESTORE_LOCK:
        active = _ACTIVE_RESTORE_BLOBS.setdefault(key, {})
        for digest in digests:
            active[digest] = active.get(digest, 0) + 1


def _unregister_active(root: str, digests: set[str]) -> None:
    key = _active_root_key(root)
    with _ACTIVE_RESTORE_LOCK:
        active = _ACTIVE_RESTORE_BLOBS.get(key)
        if active is None:
            return
        for digest in digests:
            remaining = active.get(digest, 0) - 1
            if remaining > 0:
                active[digest] = remaining
            else:
                active.pop(digest, None)
        if not active:
            _ACTIVE_RESTORE_BLOBS.pop(key, None)


def _active_digests(root: str) -> set[str]:
    key = _active_root_key(root)
    with _ACTIVE_RESTORE_LOCK:
        return set(_ACTIVE_RESTORE_BLOBS.get(key, {}))


@contextlib.contextmanager
def open_cas_generation(
    root: str,
    source: str = "current",
    *,
    max_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES,
    max_variable_bytes: int = DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES,
) -> Iterator[tuple[dict[str, Any], dict[str, bytes]]]:
    """Validate and pin one committed generation through the caller's use."""
    root = _require_absolute_root(root)
    digests: set[str] = set()
    # Registration and GC share this lock. A supported restore therefore owns
    # the full pointer/manifest validation-to-use window, not only blob reads.
    with _ACTIVE_RESTORE_LOCK:
        _require_directory(root)
        _validate_format(root)
        pointer = _read_pointer(root, required=True)
        assert pointer is not None
        if source == "current":
            reference = pointer["current"]
        elif source == "previous":
            reference = pointer["previous"]
            if reference is None:
                raise SnapshotStoreError("no previous CAS generation is retained")
        else:
            raise SnapshotStoreError("CAS restore source must be current or previous")
        generation = _read_generation(
            root,
            reference,
            max_bytes=max_bytes,
            max_variable_bytes=max_variable_bytes,
        )
        digests = {entry["sha256"] for entry in generation["entries"]}
        _register_active(root, digests)

    try:
        blobs: dict[str, bytes] = {}
        for entry in generation["entries"]:
            digest = entry["sha256"]
            path = _owned_path(root, BLOBS_DIRNAME, f"{digest}.blob")
            _require_owned_parent(root, path)
            data = _read_regular_file(path, max_bytes=entry["size"], expected_size=entry["size"])
            if hashlib.sha256(data).hexdigest() != digest:
                raise SnapshotStoreError(f"blob hash mismatch for {digest}")
            blobs[entry["name"]] = data
        yield generation, blobs
    finally:
        _unregister_active(root, digests)


def _count_envelope(
    dill: Any, payload: dict[str, bytes], limit: int,
    metrics: dict[str, float | int] | None = None,
) -> int | None:
    writer = CappedWriter(_NullWriter(), limit)
    started = time.monotonic_ns()
    try:
        # Keep exact dill framing and custom dispatch: native envelope byte
        # parity is not implied by native per-variable restore parity.
        dill.dump(payload, writer)
    except SnapshotSizeLimitExceeded:
        return None
    finally:
        if metrics is not None:
            metrics["serialization_envelope_count_calls"] += 1
            metrics["serialization_envelope_count_ms"] += (time.monotonic_ns() - started) / 1_000_000
    return writer.written


# Exact immutable types whose pickled form cannot change while the object
# identity is unchanged. Anything else (mutable containers, arrays, DataFrames,
# closures, modules, ...) is re-serialized on every save: an in-place mutation
# must never be hidden by a cached blob (see test_snapshot_v2.py round-trips).
_IMMUTABLE_VALUE_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        datetime.date,
        datetime.datetime,
        datetime.time,
        datetime.timedelta,
        datetime.timezone,
        decimal.Decimal,
    }
)


class _ReusableBlob:
    """One name's cached serialization of an immutable value (A5)."""

    __slots__ = ("value", "kind", "blob", "digest", "size")

    def __init__(self, value: Any, blob: bytes, digest: str) -> None:
        self.value = value
        self.kind = type(value)
        self.blob = blob
        self.digest = digest
        self.size = len(blob)


class _PersistedLegacyCheckpoint:
    """Identity of the legacy files this process last saw committed (A skip).

    Recorded only after a fully committed legacy write (payload and manifest
    both replaced) or after a restore validated the on-disk pair, so a digest
    match plus matching file size and mtime proves the durable state already
    equals the outcome the next save would produce.
    """

    __slots__ = (
        "digest",
        "payload_size",
        "payload_mtime_ns",
        "manifest_size",
        "manifest_mtime_ns",
    )

    def __init__(
        self,
        digest: str,
        payload_size: int,
        payload_mtime_ns: int,
        manifest_size: int,
        manifest_mtime_ns: int,
    ) -> None:
        self.digest = digest
        self.payload_size = payload_size
        self.payload_mtime_ns = payload_mtime_ns
        self.manifest_size = manifest_size
        self.manifest_mtime_ns = manifest_mtime_ns


class _RootHistory:
    """Per-root snapshot history shared by the CAS v2 and legacy writers.

    ``durations_ms`` feeds the budget-aware fast-names-first ordering (A6);
    ``reusable`` and ``verified_digests`` feed per-variable change detection and
    write dedupe (A5); ``legacy_checkpoints`` feeds the unchanged-outcome write
    skip for the single-file legacy representation. Only content-free data
    leaves this object through metrics.
    """

    __slots__ = (
        "durations_ms",
        "reusable",
        "verified_digests",
        "cached_blob_bytes",
        "legacy_checkpoints",
    )

    def __init__(self) -> None:
        self.durations_ms: dict[str, float] = {}
        self.reusable: dict[str, _ReusableBlob] = {}
        self.verified_digests: set[str] = set()
        self.cached_blob_bytes = 0
        self.legacy_checkpoints: dict[str, _PersistedLegacyCheckpoint] = {}


_ROOT_HISTORY_LOCK = threading.Lock()
_ROOT_HISTORIES: dict[str, _RootHistory] = {}


def _history_key(root: str) -> str:
    return os.path.normcase(os.path.abspath(root))


def snapshot_history_for_root(root: str) -> _RootHistory:
    """Return (creating if needed) the per-root snapshot history."""
    key = _history_key(root)
    with _ROOT_HISTORY_LOCK:
        return _ROOT_HISTORIES.setdefault(key, _RootHistory())


def _forget_missing_names(history: _RootHistory, names: Iterable[str]) -> None:
    """Drop cached blobs and durations for names no longer in the namespace."""
    live = {name for name in names if isinstance(name, str)}
    for name in list(history.reusable):
        if name not in live:
            history.cached_blob_bytes -= history.reusable.pop(name).size
    for name in list(history.durations_ms):
        if name not in live:
            del history.durations_ms[name]


def _remember_reusable_blob(history: _RootHistory, name: str, value: Any, blob: bytes, digest: str, budget: int) -> None:
    """Cache one fresh immutable serialization, respecting the memory budget."""
    if type(value) not in _IMMUTABLE_VALUE_TYPES:
        return
    previous = history.reusable.pop(name, None)
    if previous is not None:
        history.cached_blob_bytes -= previous.size
    if history.cached_blob_bytes + len(blob) > budget:
        return
    history.reusable[name] = _ReusableBlob(value, blob, digest)
    history.cached_blob_bytes += len(blob)


def order_names_by_serialization_cost(names: Iterable[str], history: _RootHistory) -> list[str]:
    """Fast names first, slow names last (A6 two-phase ordering).

    Names without history use the median observed duration so a single new
    huge variable neither runs first nor is permanently starved.
    """
    candidates = [name for name in names if isinstance(name, str)]
    durations = history.durations_ms
    if not durations or len(candidates) <= 1:
        return candidates
    known = sorted(durations.values())
    fallback = known[len(known) // 2]
    return sorted(candidates, key=lambda name: (durations.get(name, fallback), name))


def snapshot_deadline_ns(budget_ms: int | None) -> int | None:
    """Serialization deadline for a budget; the remainder is write-phase time."""
    if budget_ms is None:
        return None
    budget_ns = max(0, int(budget_ms)) * 1_000_000
    return time.monotonic_ns() + int(budget_ns * SNAPSHOT_BUDGET_SERIALIZATION_SHARE)


def _record_duration(history: _RootHistory, name: str, elapsed_ns: int) -> None:
    if isinstance(name, str):
        history.durations_ms[name] = elapsed_ns / 1_000_000


# ---------------------------------------------------------------------------
# Unchanged-outcome write skip
# ---------------------------------------------------------------------------


def _canonical_outcome_digest(
    payload_digests: Iterable[tuple[str, str]],
    skipped: Iterable[dict[str, str]],
    pruned: Iterable[str],
    dropped: Iterable[str],
) -> str:
    """Digest of one snapshot's full persisted outcome.

    Covers the serialized payload (per-name blob hashes, so in-place mutations
    of lists/dicts/objects change it) plus the saved/skipped/pruned/dropped
    metadata a save commits alongside. Any difference means the next save must
    write; size caps are deliberately excluded because they only decide which
    names make it into the payload, which the payload digest already reflects.
    """
    canonical = {
        "payload": sorted((name, digest) for name, digest in payload_digests),
        "skipped": sorted(
            ({"name": entry["name"], "reason": entry["reason"]} for entry in skipped),
            key=lambda entry: (entry["name"], entry["reason"]),
        ),
        "pruned": sorted(pruned),
        "dropped": sorted(dropped),
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def legacy_outcome_digest(
    payload: dict[str, bytes],
    skipped: list[dict[str, str]],
    pruned: list[str],
    dropped: list[str],
) -> str:
    """Outcome digest for the single-file legacy representation."""
    return _canonical_outcome_digest(
        ((name, hashlib.sha256(blob).hexdigest()) for name, blob in payload.items()),
        skipped,
        pruned,
        dropped,
    )


def _generation_outcome_digest(generation: dict[str, Any]) -> str:
    """Outcome digest of one committed CAS generation."""
    return _canonical_outcome_digest(
        ((entry["name"], entry["sha256"]) for entry in generation["entries"]),
        generation["skipped"],
        generation["pruned"],
        generation["dropped"],
    )


def _file_identity(path: str) -> tuple[int, int] | None:
    """Size and mtime of a plain regular file, or None when it is not one."""
    try:
        info = os.lstat(_os_path(path))
    except OSError:
        return None
    if _is_reparse(info) or not stat.S_ISREG(info.st_mode):
        return None
    return info.st_size, info.st_mtime_ns


def remember_legacy_checkpoint(
    history: _RootHistory,
    path: str,
    manifest_path: str,
    digest: str,
) -> None:
    """Record the legacy pair this process just committed or validated.

    Best-effort: a stat failure drops the record so the next save writes.
    """
    payload_identity = _file_identity(path)
    manifest_identity = _file_identity(manifest_path)
    if payload_identity is None or manifest_identity is None:
        history.legacy_checkpoints.pop(_history_key(path), None)
        return
    history.legacy_checkpoints[_history_key(path)] = _PersistedLegacyCheckpoint(
        digest,
        payload_identity[0],
        payload_identity[1],
        manifest_identity[0],
        manifest_identity[1],
    )


def unchanged_legacy_checkpoint(
    history: _RootHistory,
    path: str,
    manifest_path: str,
    digest: str,
) -> bool:
    """True when the durable legacy files still hold exactly the recorded outcome.

    The size+mtime re-check proves nothing replaced the files since this
    process last committed them (a rewrite always moves the mtime), so the
    digest match means the bytes on disk already equal the next save's result.
    """
    checkpoint = history.legacy_checkpoints.get(_history_key(path))
    if checkpoint is None or checkpoint.digest != digest:
        return False
    payload_identity = _file_identity(path)
    manifest_identity = _file_identity(manifest_path)
    if payload_identity is None or manifest_identity is None:
        return False
    return payload_identity == (
        checkpoint.payload_size,
        checkpoint.payload_mtime_ns,
    ) and manifest_identity == (checkpoint.manifest_size, checkpoint.manifest_mtime_ns)


def forget_legacy_checkpoint(history: _RootHistory, path: str) -> None:
    """Drop the recorded legacy outcome (e.g. the target moved to CAS v2)."""
    history.legacy_checkpoints.pop(_history_key(path), None)


def remember_restored_legacy_checkpoint(
    history: _RootHistory,
    path: str,
    manifest_path: str,
    payload: dict[str, Any],
) -> None:
    """Seed the skip record from a legacy payload just read off disk.

    The manifest (small, written alongside the payload) supplies the exact
    skipped/pruned/dropped metadata of the last commit; when it is missing or
    disagrees with the payload, no record is made and the next save writes.
    """
    try:
        with open(_os_path(manifest_path), encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return
    if not isinstance(manifest, dict) or manifest.get("savedNames") != sorted(payload):
        return
    skipped = manifest.get("skipped", [])
    pruned = manifest.get("pruned", [])
    dropped = manifest.get("dropped", [])
    if not isinstance(skipped, list) or not isinstance(pruned, list) or not isinstance(dropped, list):
        return
    if not all(
        isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("reason"), str)
        for entry in skipped
    ):
        return
    if not all(isinstance(name, str) for name in pruned) or not all(
        isinstance(name, str) for name in dropped
    ):
        return
    # A legacy payload written by anything other than this writer (foreign or
    # hand-made files) has no per-name blob layout; record nothing for it.
    if not all(isinstance(blob, (bytes, bytearray)) for blob in payload.values()):
        return
    remember_legacy_checkpoint(
        history,
        path,
        manifest_path,
        legacy_outcome_digest(payload, skipped, pruned, dropped),
    )


def _cas_generation_for_unchanged_outcome(
    root: str,
    pointer: dict[str, Any],
    payload: dict[str, bytes],
    skipped: list[dict[str, str]],
    pruned: list[str],
    dropped: list[str],
    *,
    max_bytes: int,
    max_variable_bytes: int,
    repairable_digests: set[str] | None = None,
) -> dict[str, Any] | None:
    """The committed current generation when it already equals this outcome.

    Reads the pointer and generation fresh from disk (never memory), so the
    comparison cannot go stale across process restarts or external writes.
    Returns None when anything differs or cannot be validated; the caller then
    runs the normal write path with its own full validation and error surface.
    Same-size blob hash mismatches are collected in ``repairable_digests`` so
    the writer can restore their expected bytes before validating the current
    generation. Other damage keeps the normal write path's error behavior.
    """
    try:
        _validate_format(root)
        generation = _read_generation(
            root,
            pointer["current"],
            max_bytes=max_bytes,
            max_variable_bytes=max_variable_bytes,
        )
    except SnapshotStoreError:
        return None
    if _generation_outcome_digest(generation) != legacy_outcome_digest(payload, skipped, pruned, dropped):
        return None
    for entry in generation["entries"]:
        digest = entry["sha256"]
        path = _owned_path(root, BLOBS_DIRNAME, f"{digest}.blob")
        try:
            existing = _read_regular_file(path, max_bytes=entry["size"], expected_size=entry["size"])
        except SnapshotStoreError:
            return None
        if hashlib.sha256(existing).hexdigest() != digest:
            if repairable_digests is None:
                return None
            repairable_digests.add(digest)
    if repairable_digests:
        return None
    return generation


def _serialize_namespace(
    ns: dict[str, Any],
    *,
    max_bytes: int,
    max_variable_bytes: int,
    prune_oversized: bool,
    always_skip: set[str],
    handle_type: type[Any],
    history: _RootHistory | None = None,
    budget_ms: int | None = None,
) -> tuple[
    dict[str, bytes],
    dict[str, str],
    list[dict[str, str]],
    list[str],
    list[str],
    int,
    int,
    dict[str, float | int | None],
]:
    try:
        import dill
    except Exception as error:
        raise SnapshotStoreError(f"dill unavailable: {_safe_str(error)}") from error
    dill.settings["recurse"] = True

    wall_start = time.monotonic_ns()
    cpu_start = _thread_cpu_ns()
    payload: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    skipped: list[dict[str, str]] = []
    oversized: list[str] = []
    dropped: list[str] = []
    reused_names = 0
    total = 0
    variable_metrics = SnapshotSerializationMetrics()
    missing = object()
    cache_budget = min(max_bytes, MAX_SNAPSHOT_CACHE_BYTES)
    names = list(ns.keys())
    if history is not None:
        _forget_missing_names(history, names)
        if budget_ms is not None:
            names = order_names_by_serialization_cost(names, history)
    deadline = snapshot_deadline_ns(budget_ms)
    deadline_hit = False
    for name in names:
        if not isinstance(name, str) or name.startswith("_") or name in always_skip:
            continue
        value = ns.get(name, missing)
        if value is missing:
            skipped.append({"name": name, "reason": "deleted during snapshot"})
            continue
        if isinstance(value, handle_type):
            skipped.append(
                {
                    "name": name,
                    "reason": "BashHandle is a runtime-owned process handle and cannot be snapshotted",
                }
            )
            continue
        if deadline is not None and not deadline_hit and time.monotonic_ns() >= deadline:
            # Budget exhausted (A6): land the already-serialized names durably.
            # Slow names are last by ordering, so this drops the slowest tail.
            deadline_hit = True
        if deadline_hit:
            dropped.append(name)
            continue
        if deadline is not None and history is not None and payload:
            # A6: with at least one name already secured, do not start a name
            # whose last observed serialization cost cannot fit the remaining
            # budget. The first name is always attempted so a namespace
            # dominated by one slow value still makes progress.
            expected_ns = history.durations_ms.get(name)
            if (
                expected_ns is not None
                and time.monotonic_ns() + expected_ns * 1_000_000 > deadline
            ):
                dropped.append(name)
                continue
        cached = history.reusable.get(name) if history is not None else None
        if (
            cached is not None
            and cached.kind is type(value)
            and cached.value is value
            and cached.kind in _IMMUTABLE_VALUE_TYPES
        ):
            # Same immutable object as the last successful save: its pickled
            # form cannot have changed, so reuse the blob without re-pickling.
            blob = cached.blob
            remaining = max_bytes - total
            limit = max_variable_bytes if prune_oversized else min(max_variable_bytes, remaining)
            if len(blob) > limit:
                history.reusable.pop(name, None)
                history.cached_blob_bytes -= cached.size
                if not prune_oversized and remaining < max_variable_bytes:
                    skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
                else:
                    skipped.append({"name": name, "reason": "exceeds per-variable snapshot size cap"})
                    oversized.append(name)
                continue
            payload[name] = blob
            digests[name] = cached.digest
            total += len(blob)
            reused_names += 1
            variable_metrics.record(name, 0)
            continue
        remaining = max_bytes - total
        limit = max_variable_bytes if prune_oversized else min(max_variable_bytes, remaining)
        import io

        buffer = io.BytesIO()
        path_metrics = SnapshotPathMetrics()
        serialization_started = time.monotonic_ns()
        try:
            dump_snapshot_value(dill, value, buffer, CappedWriter(buffer, limit), path_metrics)
            extract_started = time.monotonic_ns()
            blob = buffer.getvalue()
            path_metrics.elapsed("serialization_blob_extract_ms", extract_started)
        except SnapshotSizeLimitExceeded:
            if not prune_oversized and remaining < max_variable_bytes:
                skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
            else:
                skipped.append({"name": name, "reason": "exceeds per-variable snapshot size cap"})
                oversized.append(name)
            continue
        except Exception as error:
            skipped.append({"name": name, "reason": f"{type(error).__name__}: {_safe_str(error)[:200]}"})
            continue
        finally:
            elapsed_ns = time.monotonic_ns() - serialization_started
            variable_metrics.record(name, elapsed_ns, path_metrics)
            if history is not None:
                _record_duration(history, name, elapsed_ns)
        if total + len(blob) > max_bytes:
            skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
            continue
        payload[name] = blob
        digests[name] = hashlib.sha256(blob).hexdigest()
        total += len(blob)
        if history is not None:
            _remember_reusable_blob(history, name, value, blob, digests[name], cache_budget)

    envelope_metrics: dict[str, float | int] = {
        "serialization_envelope_count_ms": 0.0,
        "serialization_envelope_count_calls": 0,
        "serialization_envelope_write_ms": 0.0,
    }
    envelope_bytes = _count_envelope(dill, payload, max_bytes, envelope_metrics)
    if envelope_bytes is None:
        items = list(payload.items())
        empty_bytes = _count_envelope(dill, {}, max_bytes, envelope_metrics)
        if empty_bytes is None:
            raise SnapshotStoreError("snapshot exceeds aggregate snapshot size cap")
        low, high = 0, len(items) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if _count_envelope(dill, dict(items[:mid]), max_bytes, envelope_metrics) is None:
                high = mid - 1
            else:
                low = mid
        for name, _ in items[low:]:
            skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
        payload = dict(items[:low])
        envelope_bytes = _count_envelope(dill, payload, max_bytes, envelope_metrics)
        if envelope_bytes is None:
            raise SnapshotStoreError("snapshot exceeds aggregate snapshot size cap")

    logical_bytes = sum(len(blob) for blob in payload.values())
    cpu_end = _thread_cpu_ns()
    wall_end = time.monotonic_ns()
    metrics: dict[str, float | int | None] = {
        "serialization_wall_ms": _elapsed_ms(wall_start, wall_end),
        "serialization_cpu_ms": _elapsed_ms(cpu_start, cpu_end),
        "serialized_bytes": logical_bytes,
        "serialization_reused_names": reused_names,
        "dropped_names_count": len(dropped),
        **envelope_metrics,
        **variable_metrics.summarize(payload),
    }
    return payload, digests, skipped, oversized, dropped, envelope_bytes, logical_bytes, metrics


def _write_blob(
    root: str,
    digest: str,
    blob: bytes,
    written: list[int],
    verified_digests: set[str] | None = None,
) -> None:
    path = _owned_path(root, BLOBS_DIRNAME, f"{digest}.blob")
    _require_owned_parent(root, path)
    if os.path.lexists(_os_path(path)):
        if verified_digests is not None and digest in verified_digests:
            # This process already wrote or hash-verified this exact blob, so
            # re-reading it on every save only re-pays I/O for unchanged data.
            # Restore still fully re-reads and re-hashes every blob it uses.
            return
        existing = _read_regular_file(path, max_bytes=len(blob), expected_size=len(blob))
        if hashlib.sha256(existing).hexdigest() != digest or existing != blob:
            raise SnapshotStoreError(f"existing CAS blob does not match its hash: {digest}")
        if verified_digests is not None:
            if len(verified_digests) >= MAX_VERIFIED_DIGESTS:
                verified_digests.clear()
            verified_digests.add(digest)
        return
    _atomic_write_bytes(path, blob, written)
    persisted = _read_regular_file(path, max_bytes=len(blob), expected_size=len(blob))
    if hashlib.sha256(persisted).hexdigest() != digest or persisted != blob:
        raise SnapshotStoreError(f"persisted CAS blob validation failed: {digest}")
    if verified_digests is not None:
        if len(verified_digests) >= MAX_VERIFIED_DIGESTS:
            verified_digests.clear()
        verified_digests.add(digest)


def _new_generation_id(root: str) -> str:
    for _ in range(16):
        generation = uuid.uuid4().hex
        path = _owned_path(root, GENERATIONS_DIRNAME, f"{generation}.json")
        if not os.path.lexists(_os_path(path)):
            return generation
    raise SnapshotStoreError("could not allocate a unique snapshot generation")


def _reference_for(generation: str, data: bytes) -> dict[str, Any]:
    return {"generation": generation, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _retained_state(
    root: str,
    pointer: dict[str, Any],
    *,
    max_bytes: int,
    max_variable_bytes: int,
) -> tuple[set[str], set[str]]:
    retained_generations: set[str] = set()
    retained_blobs = _active_digests(root)
    for key in ("current", "previous"):
        reference = pointer.get(key)
        if reference is None:
            continue
        generation = _read_generation(
            root,
            reference,
            max_bytes=max_bytes,
            max_variable_bytes=max_variable_bytes,
        )
        retained_generations.add(reference["generation"])
        retained_blobs.update(entry["sha256"] for entry in generation["entries"])
    return retained_generations, retained_blobs


def _bounded_gc(
    root: str,
    pointer: dict[str, Any],
    *,
    max_bytes: int,
    max_variable_bytes: int,
) -> None:
    """Delete only strict, unretained v2 files; ambiguity makes this a no-op."""
    try:
        # Holding the registration lock through unlink closes the race where a
        # restore validates a reference just as GC decides the blob is inactive.
        with _ACTIVE_RESTORE_LOCK:
            retained_generations, retained_blobs = _retained_state(
                root,
                pointer,
                max_bytes=max_bytes,
                max_variable_bytes=max_variable_bytes,
            )
            planned: list[str] = []
            specs = (
                (GENERATIONS_DIRNAME, re.compile(r"^([0-9a-f]{32})\.json$"), retained_generations),
                (BLOBS_DIRNAME, re.compile(r"^([0-9a-f]{64})\.blob$"), retained_blobs),
            )
            for dirname, pattern, retained in specs:
                directory = _owned_path(root, dirname)
                _require_directory(directory)
                with os.scandir(_os_path(directory)) as iterator:
                    entries = []
                    for index, entry in enumerate(iterator):
                        if index >= MAX_GC_ENTRIES:
                            return
                        entries.append(entry)
                for entry in entries:
                    match = pattern.fullmatch(entry.name)
                    if match is None:
                        return
                    info = entry.stat(follow_symlinks=False)
                    if _is_reparse(info) or not stat.S_ISREG(info.st_mode):
                        return
                    if match.group(1) not in retained:
                        planned.append(os.path.join(directory, entry.name))
                        if len(planned) >= MAX_GC_DELETIONS:
                            break
                if len(planned) >= MAX_GC_DELETIONS:
                    break

            for path in planned:
                info = os.lstat(_os_path(path))
                if _is_reparse(info) or not stat.S_ISREG(info.st_mode):
                    return
            changed_directories: set[str] = set()
            for path in planned:
                os.remove(_os_path(path))
                changed_directories.add(os.path.dirname(path))
            for directory in changed_directories:
                _fsync_directory(directory)
    except Exception:
        # GC is postcommit and best-effort. No cleanup failure may turn a
        # durably published generation into a falsely reported snapshot error.
        return


def snapshot_cas_v2(
    ns: dict[str, Any],
    root: str,
    max_bytes: int,
    max_variable_bytes: int,
    prune_oversized: bool,
    always_skip: set[str],
    handle_type: type[Any],
    committed: list[dict[str, Any]] | None = None,
    *,
    budget_ms: int | None = None,
) -> dict[str, Any]:
    """Serialize all eligible names and atomically publish one CAS generation.

    With ``budget_ms`` set (A6), names that do not fit the serialization
    deadline are dropped from this generation and reported, and the partial
    result still commits durably instead of being discarded on timeout.
    """
    total_start = time.monotonic_ns()
    metrics: dict[str, float | int | None] = {
        "serialization_wall_ms": None,
        "serialization_cpu_ms": None,
        "serialized_bytes": None,
        "write_ms": None,
        "written_bytes": 0,
        "total_wall_ms": None,
        "snapshot_cas_captures": 1,
        "snapshot_legacy_captures": 0,
        "serialization_reused_names": None,
        "dropped_names_count": None,
    }
    written = [0]
    try:
        history = snapshot_history_for_root(root)
        payload, digests, skipped, oversized, dropped, envelope_bytes, logical_bytes, serialization = (
            _serialize_namespace(
                ns,
                max_bytes=max_bytes,
                max_variable_bytes=max_variable_bytes,
                prune_oversized=prune_oversized,
                always_skip=always_skip,
                handle_type=handle_type,
                history=history,
                budget_ms=budget_ms,
            )
        )
        metrics.update(serialization)
        write_start = time.monotonic_ns()
        root = _require_absolute_root(root)
        # Read the pointer from a read-only view before creating anything: the
        # unchanged-outcome skip below must decide from durable state alone.
        pointer = _read_pointer(root, required=False) if os.path.isdir(_os_path(root)) else None
        saved = sorted(payload)
        pruned = sorted(name for name in oversized if name in ns) if prune_oversized else []
        repairable_digests: set[str] = set()
        if pointer is not None:
            unchanged = _cas_generation_for_unchanged_outcome(
                root,
                pointer,
                payload,
                skipped,
                pruned,
                dropped,
                max_bytes=max_bytes,
                max_variable_bytes=max_variable_bytes,
                repairable_digests=repairable_digests,
            )
            if unchanged is not None:
                # The committed current generation already holds exactly this
                # outcome: skip the blob, generation, and pointer rewrites. The
                # pointer and generation were re-read from disk, so this can
                # only trigger when the durable state equals what this save
                # would write; a crash therefore loses nothing.
                for name in pruned:
                    ns.pop(name, None)
                result: dict[str, Any] = {
                    "saved": saved,
                    "skipped": skipped,
                    "pruned": pruned,
                    "dropped": sorted(dropped)[:DROPPED_NAMES_RESULT_LIMIT],
                    "bytes": envelope_bytes,
                    "format": "cas-v2",
                    "generation": unchanged["generation"],
                    "logical_bytes": logical_bytes,
                    "written_bytes": 0,
                    "backward_readable": False,
                    "skipped_unchanged": True,
                    "metrics": {
                        **metrics,
                        "write_ms": _elapsed_ms(write_start, time.monotonic_ns()),
                        "written_bytes": 0,
                        "total_wall_ms": _elapsed_ms(total_start, time.monotonic_ns()),
                        "snapshot_cas_captures": 0,
                        "snapshot_legacy_captures": 0,
                        "snapshot_skipped_unchanged": 1,
                    },
                }
                if committed is not None:
                    committed.append(result)
                return result
        _initialize_for_write(root, written)
        if repairable_digests:
            # These blobs had the expected size but failed their content hash.
            # Restore the known-good serialized bytes before the current
            # generation is validated and retained as `previous`.
            payload_by_digest = {digests[name]: blob for name, blob in payload.items()}
            for digest in sorted(repairable_digests):
                blob = payload_by_digest[digest]
                path = _owned_path(root, BLOBS_DIRNAME, f"{digest}.blob")
                _atomic_write_bytes(path, blob, written)
                persisted = _read_regular_file(path, max_bytes=len(blob), expected_size=len(blob))
                if hashlib.sha256(persisted).hexdigest() != digest or persisted != blob:
                    raise SnapshotStoreError(f"repaired CAS blob validation failed: {digest}")
        if pointer is not None:
            # A generation promoted to `previous` must still be complete now.
            with open_cas_generation(
                root,
                "current",
                max_bytes=max_bytes,
                max_variable_bytes=max_variable_bytes,
            ):
                pass

        entries: list[dict[str, Any]] = []
        for name, blob in payload.items():
            digest = digests[name]
            _write_blob(root, digest, blob, written, history.verified_digests)
            entries.append({"name": name, "sha256": digest, "size": len(blob)})

        generation_id = _new_generation_id(root)
        generation = {
            "format": CAS_FORMAT,
            "version": CAS_VERSION,
            "generation": generation_id,
            "entries": entries,
            "savedNames": saved,
            "skipped": skipped,
            "pruned": pruned,
            "dropped": sorted(dropped),
            "logicalSerializedBytes": logical_bytes,
            "legacyEnvelopeBytes": envelope_bytes,
            "maxBytes": max_bytes,
            "maxVariableBytes": max_variable_bytes,
            "pythonVersion": os.sys.version.split()[0],
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        generation_bytes = _encode_json(generation)
        generation_path = _owned_path(root, GENERATIONS_DIRNAME, f"{generation_id}.json")
        _require_owned_parent(root, generation_path)
        _atomic_write_bytes(generation_path, generation_bytes, written)
        generation_ref = _reference_for(generation_id, generation_bytes)
        # Read through the reference before publishing it.
        _read_generation(
            root,
            generation_ref,
            max_bytes=max_bytes,
            max_variable_bytes=max_variable_bytes,
        )

        next_pointer = {
            "format": CAS_FORMAT,
            "version": CAS_VERSION,
            "current": generation_ref,
            "previous": pointer["current"] if pointer is not None else None,
        }
        pointer_bytes = _encode_json(next_pointer)
        pointer_path = _owned_path(root, CURRENT_FILENAME)
        _require_owned_parent(root, pointer_path)

        parked: list[int] = []
        previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: parked.append(signum))
        try:
            _atomic_write_bytes(pointer_path, pointer_bytes, written)
            metrics["write_ms"] = _elapsed_ms(write_start, time.monotonic_ns())
            metrics["written_bytes"] = written[0]
            for name in pruned:
                ns.pop(name, None)
            result: dict[str, Any] = {
                "saved": saved,
                "skipped": skipped,
                "pruned": pruned,
                "dropped": sorted(dropped)[:DROPPED_NAMES_RESULT_LIMIT],
                "bytes": envelope_bytes,
                "format": "cas-v2",
                "generation": generation_id,
                "logical_bytes": logical_bytes,
                "written_bytes": written[0],
                "backward_readable": False,
                "metrics": metrics,
            }
            if committed is not None:
                committed.append(result)
            _bounded_gc(
                root,
                next_pointer,
                max_bytes=max_bytes,
                max_variable_bytes=max_variable_bytes,
            )
            metrics["total_wall_ms"] = _elapsed_ms(total_start, time.monotonic_ns())
        finally:
            signal.signal(signal.SIGINT, previous_handler)
        return result
    except Exception as error:
        metrics["written_bytes"] = written[0]
        metrics["total_wall_ms"] = _elapsed_ms(total_start, time.monotonic_ns())
        return {"error": f"CAS v2 snapshot failed: {_safe_str(error)}", "metrics": metrics}


# ---------------------------------------------------------------------------
# One-way legacy -> CAS v2 migration
# ---------------------------------------------------------------------------

# Sibling temp roots carry this marker; a hard crash can leave one behind.
_MIGRATION_DIRNAME_MARKER = ".migrating-"
# A migration temp root untouched for this long is abandoned, not active (an
# in-flight migration touches files continuously).
_MIGRATION_STALE_AFTER_S = 3600.0


def legacy_payload_is_fresher(legacy_path: str, cas_root: str) -> bool:
    """True when a legacy payload is newer than the v2 pointer (B).

    A binary without CAS v2 support keeps writing the legacy pair after a
    session flipped to v2; the mtime comparison detects that downgraded work
    so auto-restore can revive it instead of the older committed generation.
    Any doubt (missing file, non-regular entry) keeps the default v2 choice.
    """
    try:
        legacy_info = os.lstat(_os_path(legacy_path))
        pointer_info = os.lstat(_os_path(_owned_path(cas_root, CURRENT_FILENAME)))
    except OSError:
        return False
    if _is_reparse(legacy_info) or not stat.S_ISREG(legacy_info.st_mode):
        return False
    if _is_reparse(pointer_info) or not stat.S_ISREG(pointer_info.st_mode):
        return False
    return legacy_info.st_mtime_ns > pointer_info.st_mtime_ns


def _cleanup_stale_migration_roots(cas_root: str) -> None:
    """Best-effort removal of migration temp roots abandoned by hard crashes."""
    parent = os.path.dirname(cas_root) or "."
    prefix = os.path.basename(cas_root) + _MIGRATION_DIRNAME_MARKER
    now = time.time()
    try:
        with os.scandir(_os_path(parent)) as iterator:
            entries = [entry for entry in iterator if entry.name.startswith(prefix)]
    except OSError:
        return
    for entry in entries[:16]:
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if now - entry.stat(follow_symlinks=False).st_mtime < _MIGRATION_STALE_AFTER_S:
                continue
            shutil.rmtree(_os_path(os.path.join(parent, entry.name)), ignore_errors=True)
        except OSError:
            continue


def migrate_legacy_to_cas(
    ns: dict[str, Any],
    cas_root: str,
    max_bytes: int,
    max_variable_bytes: int,
    prune_oversized: bool,
    always_skip: set[str],
    handle_type: type[Any],
    committed: list[dict[str, Any]] | None = None,
    *,
    budget_ms: int | None = None,
) -> dict[str, Any]:
    """Migrate one legacy session onto CAS v2 with an atomic directory flip.

    The complete v2 root (blobs, generation, pointer) is built inside a
    hidden sibling directory and flipped live with a single ``rename`` of that
    directory, so a crash at any point leaves either the fully untouched
    legacy state or a fully committed v2 root - never a half-migrated session
    that auto-restore would strand. The legacy payload and manifest are kept
    (never rewritten, never deleted) so older binaries without CAS v2 support
    still restore this session; from the flip onward automatic saves continue
    on CAS v2 and only changed blobs are rewritten.
    """
    root = _require_absolute_root(cas_root)
    parent = os.path.dirname(root) or "."
    _cleanup_stale_migration_roots(root)
    migration_prefix = os.path.basename(root) + _MIGRATION_DIRNAME_MARKER
    temp_root = tempfile.mkdtemp(
        prefix=migration_prefix,
        dir=_os_path(parent, extra_length=len(migration_prefix) + 9),
    )
    temp_root = _plain_path(temp_root)
    try:
        result = snapshot_cas_v2(
            ns,
            temp_root,
            max_bytes,
            max_variable_bytes,
            prune_oversized,
            always_skip,
            handle_type,
            committed,
            budget_ms=budget_ms,
        )
        if "error" in result:
            return result
        try:
            os.rename(_os_path(temp_root), _os_path(root))
        except OSError as error:
            # `snapshot_cas_v2` published its success into `committed` before
            # the flip failed; that entry describes the discarded temp root,
            # so retract it - the caller's legacy fallback publishes the real
            # outcome (this request's committed list holds only this attempt).
            if committed is not None:
                committed.clear()
            return {
                "error": f"legacy to CAS v2 migration flip failed: {_safe_str(error)}",
                "metrics": result.get("metrics"),
            }
        _fsync_directory(parent)
        return {**result, "migrated_from_legacy": True}
    finally:
        # After a successful rename this is a no-op (the directory moved); on
        # any failure it removes the half-built root so nothing is left behind.
        if os.path.lexists(_os_path(temp_root)):
            shutil.rmtree(_os_path(temp_root), ignore_errors=True)


def restore_cas_v2(
    ns: dict[str, Any],
    root: str,
    restore_skip: set[str],
    source: str = "current",
    committed: list[dict[str, Any]] | None = None,
    *,
    max_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES,
    max_variable_bytes: int = DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES,
) -> dict[str, Any]:
    try:
        import dill
    except Exception as error:
        return {"error": f"dill unavailable: {_safe_str(error)}"}

    try:
        staged: dict[str, Any] = {}
        failed: list[dict[str, str]] = []
        with open_cas_generation(
            root,
            source,
            max_bytes=max_bytes,
            max_variable_bytes=max_variable_bytes,
        ) as (generation, blobs):
            for entry in generation["entries"]:
                name = entry["name"]
                if name in restore_skip:
                    continue
                try:
                    staged[name] = load_snapshot_value(dill, blobs[name])
                except Exception as error:
                    failed.append({"name": name, "reason": f"{type(error).__name__}: {_safe_str(error)[:200]}"})

            prepared, backfill, revive_failed = prepare_restored_values(staged, ns, restore_skip)
            result: dict[str, Any] = {
                "restored": sorted(prepared),
                "failed": failed + revive_failed,
                "format": "cas-v2",
                "generation": generation["generation"],
            }
            if source == "previous":
                result["rolled_back"] = True
                result["unsaved_work_possible"] = True

            previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: None)
            try:
                for name, value in prepared.items():
                    ns[name] = value
                for name, value in backfill:
                    if name not in ns:
                        ns[name] = value
                if committed is not None:
                    committed.append(result)
            finally:
                signal.signal(signal.SIGINT, previous_handler)
        return result
    except SnapshotStoreError as error:
        return {"error": f"CAS v2 load failed: {_safe_str(error)}"}


def read_cas_payload(
    root: str,
    source: str = "current",
    *,
    max_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES,
    max_variable_bytes: int = DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return validated per-name bytes for an explicit legacy export."""
    with open_cas_generation(
        root,
        source,
        max_bytes=max_bytes,
        max_variable_bytes=max_variable_bytes,
    ) as (generation, blobs):
        return dict(blobs), generation
