"""Per-scan logging setup."""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import os
import stat
import sys
import threading
import warnings
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, cast


if TYPE_CHECKING:
    from collections.abc import Callable
    from io import TextIOWrapper


_SCAN_ID: ContextVar[str | None] = ContextVar("strix_scan_id", default=None)
_AGENT_ID: ContextVar[str | None] = ContextVar("strix_agent_id", default=None)


def set_scan_id(scan_id: str) -> None:
    """Set the scan_id seen on every log record from this point in the task tree."""
    _SCAN_ID.set(scan_id)


def set_agent_id(agent_id: str | None) -> None:
    """Set or clear the agent_id seen on every log record from this point.

    ``None`` clears (renders as ``-`` in the log line). Mutations are
    isolated to the current asyncio task and tasks created from it after
    the call.
    """
    _AGENT_ID.set(agent_id)


class _StrixContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.scan_id = _SCAN_ID.get() or "-"
        record.agent_id = _AGENT_ID.get() or "-"
        return True


_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-7s %(scan_id)s %(agent_id)s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


# Third-party loggers that get noisy at DEBUG. Capped so the file isn't
# drowned in their internals when STRIX_DEBUG=1.
_NOISY_LIBS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "urllib3",
    "litellm",
    "openai",
    "anthropic",
)


_HANDLER_TAG = "_strix_scan_handler"

# Bounds the on-disk footprint of a single scan's log: the active file plus
# one rotated backup, 20 MiB each, so a long-running scan can't exhaust disk.
_LOG_MAX_BYTES = 20 * 1024 * 1024
_LOG_BACKUP_COUNT = 1

# Appended (in place of the truncated tail) to any single formatted record
# whose encoded size would otherwise exceed the handler's ``maxBytes``, so a
# single write can never grow the active file past the bound.
_TRUNCATION_MARKER = " ...[record truncated: exceeded log byte cap]"


class ScanLoggingAlreadyActiveError(RuntimeError):
    """Raised by ``setup_scan_logging`` when a prior setup is still active.

    Only one scan-scoped logging setup may be active per process. Call the
    teardown returned by the earlier ``setup_scan_logging`` before starting
    another.
    """


class UnsafeScanLogPathError(RuntimeError):
    """Raised when an existing scan-log entry is unsafe to mutate or open."""


class ScanLoggingTeardownError(RuntimeError):
    """Raised when teardown observes an internal logging or cleanup failure."""

    def __init__(self, failures: list[BaseException], *, resource_cleanup_failed: bool) -> None:
        super().__init__(f"scan-logging teardown failed ({len(failures)} internal error(s))")
        self.failures = tuple(failures)
        self.resource_cleanup_failed = resource_cleanup_failed


class _ScanLoggingFailureLatch:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failure: BaseException | None = None

    def record(self, failure: BaseException) -> None:
        with self._lock:
            if self._failure is None:
                self._failure = failure

    def first_failure(self) -> BaseException | None:
        with self._lock:
            return self._failure


def _encoded_len(text: str) -> int:
    return len(text.encode("utf-8", errors="backslashreplace"))


def _cap_formatted_record(formatted: str, terminator: str, max_bytes: int) -> str:
    """Cap ``formatted`` so ``formatted + terminator`` encodes to <= ``max_bytes``.

    Truncates on a UTF-8 codepoint boundary (never splits a multi-byte
    character) and appends ``_TRUNCATION_MARKER`` in place of the removed
    tail so shortened records are visibly marked in the log.
    """
    if max_bytes <= 0:
        return ""

    budget = max_bytes - _encoded_len(terminator)
    if budget <= 0:
        return ""

    encoded = formatted.encode("utf-8", errors="backslashreplace")
    if len(encoded) <= budget:
        return formatted

    marker = _TRUNCATION_MARKER.encode("utf-8")
    if len(marker) >= budget:
        return marker[:budget].decode("utf-8", errors="ignore")

    keep = budget - len(marker)
    kept_text = encoded[:keep].decode("utf-8", errors="ignore")
    return kept_text + _TRUNCATION_MARKER


def _directory_open_flags() -> int:
    required = ("O_DIRECTORY", "O_NOFOLLOW")
    missing = [name for name in required if not hasattr(os, name)]
    if missing:
        raise UnsafeScanLogPathError(
            "safe scan-log operations are unavailable: " + ", ".join(missing)
        )
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def _open_log_directory(path: Path) -> int:
    try:
        return os.open(path, _directory_open_flags())
    except OSError as exc:
        raise UnsafeScanLogPathError(f"unsafe scan-log directory: {path}") from exc


def _validate_log_entry(name: str, directory_fd: int) -> os.stat_result | None:
    try:
        entry_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(entry_stat.st_mode) or entry_stat.st_nlink != 1:
        raise UnsafeScanLogPathError(f"scan-log entry must be a single-link regular file: {name}")
    return entry_stat


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _open_verified_entry(name: str, directory_fd: int, expected: os.stat_result, flags: int) -> int:
    try:
        entry_fd = os.open(
            name,
            flags | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            dir_fd=directory_fd,
        )
    except OSError as exc:
        raise UnsafeScanLogPathError(f"could not safely open scan-log entry: {name}") from exc

    try:
        opened_stat = os.fstat(entry_fd)
    except Exception:
        os.close(entry_fd)
        raise
    if (
        not stat.S_ISREG(opened_stat.st_mode)
        or opened_stat.st_nlink != 1
        or not _same_file(expected, opened_stat)
    ):
        os.close(entry_fd)
        raise UnsafeScanLogPathError(f"scan-log entry changed during validation: {name}")
    return entry_fd


def _unlink_verified_entry(name: str, directory_fd: int, expected: os.stat_result) -> None:
    entry_fd = _open_verified_entry(name, directory_fd, expected, os.O_RDONLY)
    try:
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if not _same_file(expected, current):
            raise UnsafeScanLogPathError(f"scan-log entry changed during cleanup: {name}")
        os.unlink(name, dir_fd=directory_fd)
    finally:
        os.close(entry_fd)


def _utf8_prefix_at_or_below(entry_fd: int, max_bytes: int) -> bytes:
    prefix = os.pread(entry_fd, max_bytes, 0)
    try:
        prefix.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.end != len(prefix) or exc.reason != "unexpected end of data":
            raise UnsafeScanLogPathError("preexisting scan log is not valid UTF-8") from exc
        prefix = prefix[: exc.start]
    return prefix


def _normalize_preexisting_logs(log_path: Path, max_bytes: int) -> None:
    """Validate first, then cap active/.1 and remove numeric backups >= 2.

    Every lookup and mutation is relative to a no-follow directory descriptor.
    Symlinks, non-regular entries, and files with more than one hard link are
    rejected before any entry is changed.
    """
    directory_fd = _open_log_directory(log_path.parent)
    try:
        prefix = log_path.name + "."
        names = os.listdir(directory_fd)  # noqa: PTH208 - descriptor-relative by design
        stale_names = sorted(
            name
            for name in names
            if name.startswith(prefix)
            and name[len(prefix) :].isdigit()
            and int(name[len(prefix) :]) >= 2
        )
        managed_names = [log_path.name, log_path.name + ".1", *stale_names]
        validated = {
            name: entry_stat
            for name in managed_names
            if (entry_stat := _validate_log_entry(name, directory_fd)) is not None
        }

        for name in (log_path.name, log_path.name + ".1"):
            entry_stat = validated.get(name)
            if entry_stat is None or entry_stat.st_size <= max_bytes:
                continue
            entry_fd = _open_verified_entry(name, directory_fd, entry_stat, os.O_RDWR)
            try:
                safe_prefix = _utf8_prefix_at_or_below(entry_fd, max_bytes)
                os.ftruncate(entry_fd, len(safe_prefix))
                if os.fstat(entry_fd).st_size > max_bytes:
                    raise UnsafeScanLogPathError(f"could not cap scan-log entry: {name}")
            finally:
                os.close(entry_fd)

        for name in stale_names:
            _unlink_verified_entry(name, directory_fd, validated[name])
    finally:
        os.close(directory_fd)


def _build_scan_handlers(
    log_path: Path, *, debug: bool, token: object
) -> tuple[logging.Handler, logging.Handler, _ScanLoggingFailureLatch]:
    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    context_filter = _StrixContextFilter()

    file_handler = _BoundedRotatingFileHandler(
        log_path,
        mode="a",
        maxBytes=_LOG_MAX_BYTES,
        backupCount=_LOG_BACKUP_COUNT,
        encoding="utf-8",
        errors="backslashreplace",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(context_filter)
    setattr(file_handler, _HANDLER_TAG, token)
    failure_latch = _ScanLoggingFailureLatch()
    file_handler._failure_latch = failure_latch

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG if debug else logging.ERROR)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(context_filter)
    stream_handler.addFilter(_StdoutQuietFilter())
    setattr(stream_handler, _HANDLER_TAG, token)

    return file_handler, stream_handler, failure_latch


def _attach_scan_handlers(
    file_handler: logging.Handler, stream_handler: logging.Handler
) -> list[logging.Logger]:
    tracked_loggers = [logging.getLogger(name) for name in _TRACKED_ROOTS]
    for tracked in tracked_loggers:
        tracked.setLevel(logging.DEBUG)
        tracked.addHandler(file_handler)
        tracked.addHandler(stream_handler)
        tracked.propagate = False

    for name in _NOISY_LIBS:
        logging.getLogger(name).setLevel(logging.WARNING)

    return tracked_loggers


def _detach_scan_handlers(handlers: tuple[logging.Handler, ...]) -> None:
    for tracked in (logging.getLogger(name) for name in _TRACKED_ROOTS):
        for handler in handlers:
            if handler in tracked.handlers:
                tracked.removeHandler(handler)

    failures: list[BaseException] = []
    resource_cleanup_failed = False
    for handler in handlers:
        owned_stream = handler.stream if isinstance(handler, logging.FileHandler) else None
        try:
            handler.flush()
        except Exception as exc:  # noqa: BLE001 - cleanup must continue after arbitrary I/O errors
            failures.append(exc)
        try:
            handler.close()
        except Exception as exc:  # noqa: BLE001 - cleanup must continue after arbitrary I/O errors
            failures.append(exc)
        if owned_stream is not None and not owned_stream.closed:
            try:
                owned_stream.close()
            except Exception as exc:  # noqa: BLE001 - reported after every close is attempted
                failures.append(exc)
            resource_cleanup_failed = resource_cleanup_failed or not owned_stream.closed

    if failures:
        raise ScanLoggingTeardownError(
            failures,
            resource_cleanup_failed=resource_cleanup_failed,
        ) from failures[0]


class _BoundedRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """A ``RotatingFileHandler`` that hard-bounds every record and rollover.

    The stdlib implementation estimates the pending record's size in
    characters (not bytes) and only checks that estimate against
    ``maxBytes``, so a single record containing multi-byte UTF-8 content can
    push the file past ``maxBytes`` before rollover triggers. This variant:

    - caps each formatted record's *encoded* size against ``maxBytes``,
      appending ``_TRUNCATION_MARKER`` when a record must be shortened, and
    - checks rollover against the file's actual on-disk byte size
      (``os.fstat``) rather than an estimate,

    so ``maxBytes`` is a hard bound on every current/backup file, not a
    best-effort target.
    """

    _failure_latch: _ScanLoggingFailureLatch

    def _open(self) -> TextIOWrapper:
        """Open the active log without following links or translating newlines."""
        log_path = Path(self.baseFilename)
        directory_fd = _open_log_directory(log_path.parent)
        entry_fd: int | None = None
        try:
            entry_fd = os.open(
                log_path.name,
                os.O_WRONLY
                | os.O_APPEND
                | os.O_CREAT
                | os.O_NOFOLLOW
                | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=directory_fd,
            )
        except Exception:
            if entry_fd is not None:
                os.close(entry_fd)
            os.close(directory_fd)
            raise

        try:
            opened_stat = os.fstat(entry_fd)
            current = _validate_log_entry(log_path.name, directory_fd)
        except Exception:
            os.close(entry_fd)
            os.close(directory_fd)
            raise
        if current is None or not _same_file(opened_stat, current):
            os.close(entry_fd)
            os.close(directory_fd)
            raise UnsafeScanLogPathError("active scan-log entry changed while opening")
        os.close(directory_fd)

        assert entry_fd is not None
        try:
            return cast(
                "TextIOWrapper",
                os.fdopen(
                    entry_fd,
                    self.mode,
                    encoding=self.encoding,
                    errors=self.errors,
                    newline="",
                ),
            )
        except Exception:
            os.close(entry_fd)
            raise

    def _render_payload(self, record: logging.LogRecord) -> bytes:
        formatted = self.format(record)
        capped = _cap_formatted_record(formatted, self.terminator, self.maxBytes)
        payload = (capped + self.terminator).encode(
            "utf-8",
            errors=self.errors or "strict",
        )
        if len(payload) > self.maxBytes:
            raise UnsafeScanLogPathError("formatted scan-log record exceeds byte cap")
        return payload

    def _prepare_stream(self, payload_size: int) -> TextIOWrapper:
        stream = self.stream
        if stream is None:
            stream = self._open()
            self.stream = stream
        stream.flush()
        current_size = os.fstat(stream.fileno()).st_size
        if current_size > self.maxBytes:
            raise UnsafeScanLogPathError("active scan log already exceeds byte cap")
        if current_size + payload_size > self.maxBytes:
            self.doRollover()
            stream = self.stream
            if stream is None:
                stream = self._open()
                self.stream = stream
        return stream

    def _write_payload(self, stream: TextIOWrapper, payload: bytes) -> None:
        written = stream.buffer.write(payload)
        stream.flush()
        if written != len(payload) or os.fstat(stream.fileno()).st_size > self.maxBytes:
            raise OSError("bounded scan-log write was incomplete or exceeded its cap")

    def emit(self, record: logging.LogRecord) -> None:
        """Render once, then use that immutable byte payload for size and write."""
        if self.maxBytes <= 0:
            return
        try:
            payload = self._render_payload(record)
            stream = self._prepare_stream(len(payload))
            self._write_payload(stream, payload)
        except Exception as exc:  # noqa: BLE001 - failure is latched for teardown
            self._failure_latch.record(exc)
            with contextlib.suppress(Exception):
                self.handleError(record)

    def doRollover(self) -> None:  # noqa: N802  overrides stdlib
        """Rotate active to .1 with descriptor-relative, no-follow checks."""
        opened_stat: os.stat_result | None = None
        if self.stream is not None:
            self.stream.flush()
            opened_stat = os.fstat(self.stream.fileno())
            self.stream.close()
            self.stream = None

        log_path = Path(self.baseFilename)
        directory_fd = _open_log_directory(log_path.parent)
        try:
            active = _validate_log_entry(log_path.name, directory_fd)
            backup_name = log_path.name + ".1"
            backup = _validate_log_entry(backup_name, directory_fd)

            if opened_stat is not None and (active is None or not _same_file(opened_stat, active)):
                raise UnsafeScanLogPathError("active scan-log entry changed before rollover")
            if backup is not None:
                _unlink_verified_entry(backup_name, directory_fd, backup)
            if active is not None:
                os.rename(
                    log_path.name,
                    backup_name,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                )
                moved = _validate_log_entry(backup_name, directory_fd)
                if moved is None or not _same_file(active, moved):
                    raise UnsafeScanLogPathError("scan-log entry changed during rollover")
        finally:
            os.close(directory_fd)

        if not self.delay:
            self.stream = self._open()


# ``openai.agents`` is the openai-agents SDK's canonical logger root.
_TRACKED_ROOTS: tuple[str, ...] = ("strix", "openai.agents")

_STDOUT_QUIET_ROOTS: frozenset[str] = frozenset({"openai.agents"})


class _StdoutQuietFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        return not any(
            record.name == root or record.name.startswith(root + ".")
            for root in _STDOUT_QUIET_ROOTS
        )


def configure_dependency_logging() -> None:
    """Quiet dependency logging/warnings that obscure Strix scan logs."""
    litellm = sys.modules.get("litellm")
    if litellm is not None:
        with contextlib.suppress(Exception):
            litellm._logging._disable_debugging()

    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    logging.getLogger("asyncio").propagate = False
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="asyncio")
    _silence_urllib3_finalizer_noise()


_unraisable_hook_installed = False


def _is_urllib3_closed_file_noise(unraisable: sys.UnraisableHookArgs) -> bool:
    return (
        isinstance(unraisable.exc_value, ValueError)
        and "I/O operation on closed file" in str(unraisable.exc_value)
        and type(unraisable.object).__module__.split(".")[0] == "urllib3"
    )


def _silence_urllib3_finalizer_noise() -> None:
    global _unraisable_hook_installed  # noqa: PLW0603
    if _unraisable_hook_installed:
        return
    _unraisable_hook_installed = True
    previous = sys.unraisablehook

    def hook(unraisable: sys.UnraisableHookArgs) -> None:
        if _is_urllib3_closed_file_noise(unraisable):
            return
        previous(unraisable)

    sys.unraisablehook = hook


_setup_lock = threading.Lock()
_active_setup_token: object | None = None


def setup_scan_logging(run_dir: Path, *, debug: bool | None = None) -> Callable[[], None]:
    """Attach scan-scoped handlers; return a teardown callable.

    Only one setup may be active per process at a time. Call the teardown
    returned by a prior ``setup_scan_logging`` before starting another; a
    concurrent or nested call fails closed with
    ``ScanLoggingAlreadyActiveError`` before touching ``run_dir`` or any
    handler state.

    Args:
        run_dir: Per-scan output directory. ``{run_dir}/strix.log`` is
            created if missing and opened append-mode (so re-runs of the
            same scan_id concatenate cleanly). Rotates at
            ``_LOG_MAX_BYTES`` with one backup kept (``strix.log.1``) so a
            long-running scan can't grow the log file unbounded; any
            preexisting ``strix.log`` / ``strix.log.1`` over the bound is
            shrunk to it and any stale ``strix.log.N`` (N >= 2) is removed
            before the handler opens. A single record that would exceed the
            bound is truncated in place with a trailing marker rather than
            allowed to grow the file past it.
        debug: When ``True``, stderr handler runs at DEBUG instead of
            ERROR. ``None`` (default) reads ``STRIX_DEBUG`` env: ``1`` /
            ``true`` / ``yes`` / ``on`` enables debug.

    Returns:
        A no-arg callable that flushes/closes/removes exactly the handlers
        this call attached, and clears this call's ownership of the active
        setup slot. Idempotent and thread-safe — calling twice (or after a
        later setup has started) is a no-op after the first call. Safe to
        call from a ``finally`` block.

    Raises:
        ScanLoggingAlreadyActiveError: Another setup is already active.
    """
    configure_dependency_logging()

    if debug is None:
        debug = (os.environ.get("STRIX_DEBUG") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    global _active_setup_token  # noqa: PLW0603
    token = object()
    with _setup_lock:
        if _active_setup_token is not None:
            raise ScanLoggingAlreadyActiveError(
                "setup_scan_logging is already active for another scan; "
                "call the previous teardown before starting a new one."
            )
        _active_setup_token = token

    file_handler: logging.Handler | None = None
    stream_handler: logging.Handler | None = None
    failure_latch: _ScanLoggingFailureLatch | None = None
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "strix.log"
        _normalize_preexisting_logs(log_path, _LOG_MAX_BYTES)

        file_handler, stream_handler, failure_latch = _build_scan_handlers(
            log_path,
            debug=debug,
            token=token,
        )
        _attach_scan_handlers(file_handler, stream_handler)
    except Exception:
        with _setup_lock:
            handlers = tuple(
                handler for handler in (file_handler, stream_handler) if handler is not None
            )
            _detach_scan_handlers(handlers)
            if _active_setup_token is token:
                _active_setup_token = None
        raise

    assert file_handler is not None and stream_handler is not None and failure_latch is not None

    teardown_lock = threading.Lock()
    torn_down = False
    terminal_error: ScanLoggingTeardownError | None = None

    def _teardown() -> None:
        nonlocal terminal_error, torn_down
        global _active_setup_token  # noqa: PLW0603

        with teardown_lock:
            if torn_down:
                if terminal_error is not None:
                    raise terminal_error
                return
            with _setup_lock:
                if _active_setup_token is token:
                    _detach_scan_handlers((file_handler, stream_handler))
                    _active_setup_token = None
                emit_failure = failure_latch.first_failure()
                if emit_failure is not None:
                    terminal_error = ScanLoggingTeardownError(
                        [emit_failure],
                        resource_cleanup_failed=False,
                    )
                torn_down = True
            if terminal_error is not None:
                raise terminal_error from emit_failure

    return _teardown
