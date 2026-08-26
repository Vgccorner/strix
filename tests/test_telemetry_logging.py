from __future__ import annotations

import logging
import logging.handlers
import threading
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from strix.telemetry import logging as tlog


if TYPE_CHECKING:
    from collections.abc import Iterator
    from io import TextIOWrapper
    from pathlib import Path


def _strip_tagged_handlers() -> None:
    for name in tlog._TRACKED_ROOTS:
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if getattr(handler, tlog._HANDLER_TAG, None) is not None:
                logger.removeHandler(handler)
                handler.close()


@pytest.fixture(autouse=True)
def _clean_tracked_loggers() -> Iterator[None]:
    # setup_scan_logging attaches handlers to module-global loggers and
    # tracks a single active setup slot, so a failed test could otherwise
    # leak a handler or the active-setup lock into the next one.
    _strip_tagged_handlers()
    tlog._active_setup_token = None
    yield
    _strip_tagged_handlers()
    tlog._active_setup_token = None


def _file_handler(logger: logging.Logger) -> tlog._BoundedRotatingFileHandler:
    return next(h for h in logger.handlers if isinstance(h, tlog._BoundedRotatingFileHandler))


class _StatefulMessage:
    def __init__(self, *values: str) -> None:
        self._values = values
        self.calls = 0

    def __str__(self) -> str:
        index = min(self.calls, len(self._values) - 1)
        self.calls += 1
        return self._values[index]


class _RenderFailure:
    def __str__(self) -> str:
        raise OSError("injected render EIO")


def _record(message: object) -> logging.LogRecord:
    return logging.LogRecord(
        name="strix",
        level=logging.DEBUG,
        pathname=__file__,
        lineno=1,
        msg="%s",
        args=(message,),
        exc_info=None,
    )


def test_file_handler_is_rotating_and_bounded(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        strix_logger = logging.getLogger("strix")
        file_handlers = [
            h
            for h in strix_logger.handlers
            if getattr(h, tlog._HANDLER_TAG, None) is not None
            and isinstance(h, logging.handlers.RotatingFileHandler)
        ]
        assert len(file_handlers) == 1
        handler = file_handlers[0]

        # Must be the bounded subclass, not a plain RotatingFileHandler or
        # FileHandler (isinstance alone would pass for either).
        assert type(handler) is tlog._BoundedRotatingFileHandler
        assert handler.maxBytes == 20 * 1024 * 1024
        assert handler.backupCount == 1
        assert handler.mode == "a"
        assert handler.encoding == "utf-8"
        assert handler.errors == "backslashreplace"
    finally:
        teardown()


def test_only_one_persistent_file_handler_is_attached(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        rotating_ids: set[int] = set()
        for name in tlog._TRACKED_ROOTS:
            logger = logging.getLogger(name)
            persistent_file_handlers = [
                h
                for h in logger.handlers
                if isinstance(h, logging.FileHandler)
                and not isinstance(h, logging.handlers.RotatingFileHandler)
            ]
            assert persistent_file_handlers == []

            rotating_file_handlers = [
                h for h in logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)
            ]
            assert len(rotating_file_handlers) == 1
            rotating_ids.add(id(rotating_file_handlers[0]))
        assert len(rotating_ids) == 1
    finally:
        teardown()


def test_log_rolls_over_and_keeps_exactly_one_backup(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path, debug=True)
    strix_logger = logging.getLogger("strix")
    log_path = tmp_path / "strix.log"
    backup_path = tmp_path / "strix.log.1"
    second_backup_path = tmp_path / "strix.log.2"

    try:
        handler = _file_handler(strix_logger)
        # Shrink the rollover threshold so the test doesn't need to write
        # 20 MiB to observe rotation; the production value is asserted
        # separately in test_file_handler_is_rotating_and_bounded.
        handler.maxBytes = 200

        big_message = "x" * 100
        for _ in range(10):
            strix_logger.debug(big_message)

        assert log_path.exists()
        assert backup_path.exists()
        assert not second_backup_path.exists()
    finally:
        teardown()


def test_repeated_rollover_keeps_single_backup_within_bound(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path, debug=True)
    strix_logger = logging.getLogger("strix")
    log_path = tmp_path / "strix.log"
    backup_path = tmp_path / "strix.log.1"
    second_backup_path = tmp_path / "strix.log.2"

    try:
        handler = _file_handler(strix_logger)
        handler.maxBytes = 500

        for _ in range(200):
            strix_logger.debug("y" * 50)

        assert log_path.exists()
        assert backup_path.exists()
        assert not second_backup_path.exists()
        assert log_path.stat().st_size <= 500
        assert backup_path.stat().st_size <= 500
    finally:
        teardown()


def test_oversized_record_is_truncated_with_marker_and_stays_within_bound(
    tmp_path: Path,
) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    strix_logger = logging.getLogger("strix")
    log_path = tmp_path / "strix.log"

    try:
        huge_message = "m" * (tlog._LOG_MAX_BYTES + 1)
        strix_logger.debug(huge_message)
    finally:
        teardown()

    raw = log_path.read_bytes()
    assert len(raw) <= tlog._LOG_MAX_BYTES
    marker_bytes = tlog._TRUNCATION_MARKER.encode("utf-8")
    assert marker_bytes in raw
    assert raw.rstrip(b"\n").endswith(marker_bytes)


def test_stateful_message_is_rendered_once_at_small_cap(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    message = _StatefulMessage("short", "x" * 1000)
    try:
        handler = _file_handler(logging.getLogger("strix"))
        handler.maxBytes = 256
        handler.handle(_record(message))
    finally:
        teardown()

    assert message.calls == 1
    raw = (tmp_path / "strix.log").read_bytes()
    assert len(raw) <= 256
    assert b"short" in raw


def test_stateful_oversized_message_is_hard_capped_at_production_size(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    message = _StatefulMessage("x" * (tlog._LOG_MAX_BYTES + 1), "second rendering")
    try:
        handler = _file_handler(logging.getLogger("strix"))
        handler.handle(_record(message))
    finally:
        teardown()

    assert message.calls == 1
    raw = (tmp_path / "strix.log").read_bytes()
    assert len(raw) <= tlog._LOG_MAX_BYTES
    assert raw.rstrip(b"\n").endswith(tlog._TRUNCATION_MARKER.encode())


def test_lone_surrogate_is_backslash_replaced_without_dropping_record(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        logging.getLogger("strix").debug("surrogate: \ud800")
    finally:
        teardown()

    raw = (tmp_path / "strix.log").read_bytes()
    assert b"surrogate: \\ud800" in raw
    raw.decode("utf-8")


def test_truncation_does_not_split_multibyte_utf8_boundary(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    strix_logger = logging.getLogger("strix")
    log_path = tmp_path / "strix.log"

    try:
        handler = _file_handler(strix_logger)
        handler.maxBytes = 120  # small enough to force truncation, large enough for the marker
        strix_logger.error("é" * 100)  # each "é" encodes to 2 bytes in UTF-8
    finally:
        teardown()

    raw = log_path.read_bytes()
    assert len(raw) <= 120
    raw.decode("utf-8")  # must not raise: no multi-byte character was split


@pytest.mark.parametrize("max_bytes", [1, 5, len(tlog._TRUNCATION_MARKER) - 1])
def test_truncation_honors_bounds_smaller_than_marker(max_bytes: int) -> None:
    capped = tlog._cap_formatted_record("x" * 100, "\n", max_bytes)
    assert len((capped + "\n").encode("utf-8")) <= max_bytes


def test_handler_drops_record_when_even_terminator_exceeds_cap(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        handler = _file_handler(logging.getLogger("strix"))
        handler.maxBytes = 0
        logging.getLogger("strix").debug("must not be written")
    finally:
        teardown()

    assert (tmp_path / "strix.log").stat().st_size == 0


def test_setup_normalizes_preexisting_oversized_files_and_removes_stale_backups(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "strix.log"
    backup_path = tmp_path / "strix.log.1"
    stale_2 = tmp_path / "strix.log.2"
    stale_10 = tmp_path / "strix.log.10"

    log_path.touch()
    backup_path.touch()
    with log_path.open("r+b") as stream:
        stream.truncate(tlog._LOG_MAX_BYTES + 1024)
    with backup_path.open("r+b") as stream:
        stream.truncate(tlog._LOG_MAX_BYTES + 1024)
    stale_2.write_bytes(b"stale")
    stale_10.write_bytes(b"stale")

    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        assert log_path.stat().st_size <= tlog._LOG_MAX_BYTES
        assert backup_path.stat().st_size <= tlog._LOG_MAX_BYTES
        assert not stale_2.exists()
        assert not stale_10.exists()
    finally:
        teardown()


def test_preexisting_log_is_truncated_on_utf8_codepoint_boundary(tmp_path: Path) -> None:
    log_path = tmp_path / "strix.log"
    log_path.write_bytes(b"1234567" + "€".encode() + b"tail")

    tlog._normalize_preexisting_logs(log_path, 8)

    assert log_path.read_bytes() == b"1234567"
    log_path.read_text(encoding="utf-8")


def test_setup_rejects_active_log_symlink_without_touching_target(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.log"
    outside.write_bytes(b"outside")
    (tmp_path / "strix.log").symlink_to(outside)

    with pytest.raises(tlog.UnsafeScanLogPathError):
        tlog.setup_scan_logging(tmp_path)

    assert outside.read_bytes() == b"outside"
    assert tlog._active_setup_token is None


def test_setup_rejects_hardlinked_backup_without_truncating_it(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.log"
    outside.write_bytes(b"outside")
    (tmp_path / "strix.log.1").hardlink_to(outside)

    with pytest.raises(tlog.UnsafeScanLogPathError):
        tlog.setup_scan_logging(tmp_path)

    assert outside.read_bytes() == b"outside"
    assert (tmp_path / "strix.log.1").read_bytes() == b"outside"
    assert tlog._active_setup_token is None


def test_setup_rejects_stale_directory_before_mutating_active_log(tmp_path: Path) -> None:
    log_path = tmp_path / "strix.log"
    log_path.touch()
    with log_path.open("r+b") as stream:
        stream.truncate(tlog._LOG_MAX_BYTES + 1)
    (tmp_path / "strix.log.2").mkdir()

    with pytest.raises(tlog.UnsafeScanLogPathError):
        tlog.setup_scan_logging(tmp_path)

    assert log_path.stat().st_size == tlog._LOG_MAX_BYTES + 1
    assert (tmp_path / "strix.log.2").is_dir()
    assert tlog._active_setup_token is None


def test_sequential_setup_while_active_is_rejected(tmp_path: Path) -> None:
    other_dir = tmp_path / "other"
    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        with pytest.raises(tlog.ScanLoggingAlreadyActiveError):
            tlog.setup_scan_logging(other_dir)
        # Rejected before touching the second path at all.
        assert not other_dir.exists()
    finally:
        teardown()

    # Once torn down, a new setup succeeds.
    teardown2 = tlog.setup_scan_logging(other_dir)
    teardown2()


def test_concurrent_setup_calls_exactly_one_succeeds(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    barrier = threading.Barrier(2)
    results: list[object] = [None, None]

    def _attempt(index: int, run_dir: Path) -> None:
        barrier.wait()
        try:
            results[index] = tlog.setup_scan_logging(run_dir)
        except tlog.ScanLoggingAlreadyActiveError as exc:
            results[index] = exc

    threads = [
        threading.Thread(target=_attempt, args=(0, dir_a)),
        threading.Thread(target=_attempt, args=(1, dir_b)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # The module lock makes this deterministic regardless of actual
    # interleaving: exactly one setter wins the check-and-set race.
    successes = [r for r in results if callable(r)]
    failures = [r for r in results if isinstance(r, tlog.ScanLoggingAlreadyActiveError)]

    assert len(successes) == 1
    assert len(failures) == 1

    successes[0]()


def test_teardown_flushes_closes_and_removes_handlers(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path)
    strix_logger = logging.getLogger("strix")

    tagged_before = [
        h for h in strix_logger.handlers if getattr(h, tlog._HANDLER_TAG, None) is not None
    ]
    assert len(tagged_before) == 2

    file_handler = _file_handler(strix_logger)
    underlying_stream = file_handler.stream
    assert underlying_stream is not None

    teardown()

    tagged_after = [
        h for h in strix_logger.handlers if getattr(h, tlog._HANDLER_TAG, None) is not None
    ]
    assert tagged_after == []
    assert underlying_stream.closed
    assert tlog._active_setup_token is None

    # Idempotent: calling again must not raise.
    teardown()


def test_teardown_reports_flush_error_closes_fd_and_retains_slot_until_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    teardown = tlog.setup_scan_logging(tmp_path / "a")
    file_handler = _file_handler(logging.getLogger("strix"))
    underlying_stream = file_handler.stream
    assert underlying_stream is not None
    original_flush = file_handler.flush

    def _flush_eio() -> None:
        raise OSError("injected flush EIO")

    monkeypatch.setattr(file_handler, "flush", _flush_eio)
    with pytest.raises(tlog.ScanLoggingTeardownError) as exc_info:
        teardown()

    assert not exc_info.value.resource_cleanup_failed
    assert underlying_stream.closed
    assert tlog._active_setup_token is not None
    with pytest.raises(tlog.ScanLoggingAlreadyActiveError):
        tlog.setup_scan_logging(tmp_path / "b")

    monkeypatch.setattr(file_handler, "flush", original_flush)
    teardown()
    assert tlog._active_setup_token is None
    teardown_b = tlog.setup_scan_logging(tmp_path / "b")
    teardown_b()


@pytest.mark.parametrize("fault_stage", ["render", "rollover", "write", "flush"])
def test_emit_failure_is_latched_and_makes_teardown_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault_stage: str,
) -> None:
    teardown = tlog.setup_scan_logging(tmp_path / "a")
    handler = _file_handler(logging.getLogger("strix"))
    underlying_stream = handler.stream
    assert underlying_stream is not None
    monkeypatch.setattr(logging, "raiseExceptions", False)
    record = _record(_RenderFailure() if fault_stage == "render" else "message")

    if fault_stage == "rollover":
        underlying_stream.buffer.write(b"x")
        underlying_stream.flush()
        handler.maxBytes = 1

        def _fail_rollover() -> None:
            raise OSError("injected rollover EIO")

        monkeypatch.setattr(handler, "doRollover", _fail_rollover)
    elif fault_stage == "write":

        def _fail_write(_stream: TextIOWrapper, _payload: bytes) -> None:
            raise OSError("injected write EIO")

        monkeypatch.setattr(handler, "_write_payload", _fail_write)
    elif fault_stage == "flush":
        fault_stream = Mock(wraps=underlying_stream)
        fault_stream.flush.side_effect = OSError("injected emit flush EIO")
        handler.stream = cast("TextIOWrapper", fault_stream)

    handler.handle(record)
    if fault_stage == "flush":
        handler.stream = underlying_stream

    latched = handler._failure_latch.first_failure()
    assert latched is not None
    assert fault_stage in str(latched)

    with pytest.raises(tlog.ScanLoggingTeardownError) as exc_info:
        teardown()

    assert not exc_info.value.resource_cleanup_failed
    assert any(fault_stage in str(failure) for failure in exc_info.value.failures)
    assert underlying_stream.closed
    assert tlog._active_setup_token is None

    with pytest.raises(tlog.ScanLoggingTeardownError) as repeated:
        teardown()
    assert repeated.value is exc_info.value

    teardown_b = tlog.setup_scan_logging(tmp_path / "b")
    teardown_b()


def test_failure_latch_preserves_first_failure_under_concurrency() -> None:
    latch = tlog._ScanLoggingFailureLatch()
    failures = [OSError(f"failure-{index}") for index in range(32)]
    barrier = threading.Barrier(len(failures))

    def _record_failure(failure: OSError) -> None:
        barrier.wait()
        latch.record(failure)

    threads = [threading.Thread(target=_record_failure, args=(failure,)) for failure in failures]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    first = latch.first_failure()
    assert first in failures
    latch.record(OSError("later"))
    assert latch.first_failure() is first


def test_teardown_only_removes_its_own_tagged_handlers(tmp_path: Path) -> None:
    strix_logger = logging.getLogger("strix")
    unrelated_handler = logging.NullHandler()
    strix_logger.addHandler(unrelated_handler)

    teardown = tlog.setup_scan_logging(tmp_path)
    try:
        teardown()
        teardown()  # idempotent: second call must not raise or touch anything else

        assert unrelated_handler in strix_logger.handlers
        assert [
            h for h in strix_logger.handlers if getattr(h, tlog._HANDLER_TAG, None) is not None
        ] == []
    finally:
        strix_logger.removeHandler(unrelated_handler)


def test_stale_teardown_cannot_affect_a_later_setup(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    strix_logger = logging.getLogger("strix")

    teardown_a = tlog.setup_scan_logging(dir_a)
    teardown_a()  # A's handlers are gone; the active slot is freed.

    teardown_b = tlog.setup_scan_logging(dir_b)
    try:
        b_handlers_before = {
            id(h) for h in strix_logger.handlers if getattr(h, tlog._HANDLER_TAG, None) is not None
        }
        assert len(b_handlers_before) == 2

        teardown_a()  # Stale reference: must be a no-op, must not touch B.

        b_handlers_after = {
            id(h) for h in strix_logger.handlers if getattr(h, tlog._HANDLER_TAG, None) is not None
        }
        assert b_handlers_after == b_handlers_before
    finally:
        teardown_b()


def test_new_setup_cannot_overlap_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    teardown_a = tlog.setup_scan_logging(tmp_path / "a")
    file_handler = _file_handler(logging.getLogger("strix"))
    original_close = file_handler.close
    close_started = threading.Event()
    release_close = threading.Event()

    def _blocking_close() -> None:
        close_started.set()
        release_close.wait(timeout=5)
        original_close()

    monkeypatch.setattr(file_handler, "close", _blocking_close)
    teardown_thread = threading.Thread(target=teardown_a)
    teardown_thread.start()
    assert close_started.wait(timeout=5)

    setup_finished = threading.Event()
    result: list[object] = []

    def _setup_b() -> None:
        try:
            result.append(tlog.setup_scan_logging(tmp_path / "b"))
        except (
            tlog.ScanLoggingAlreadyActiveError,
            tlog.UnsafeScanLogPathError,
        ) as exc:  # pragma: no cover - asserted below
            result.append(exc)
        finally:
            setup_finished.set()

    setup_thread = threading.Thread(target=_setup_b)
    setup_thread.start()
    assert not setup_finished.wait(timeout=0.1)

    release_close.set()
    teardown_thread.join(timeout=5)
    setup_thread.join(timeout=5)
    assert not teardown_thread.is_alive()
    assert not setup_thread.is_alive()
    assert len(result) == 1 and callable(result[0])
    result[0]()


def test_concurrent_threaded_writes_retain_hard_bounds(tmp_path: Path) -> None:
    teardown = tlog.setup_scan_logging(tmp_path, debug=True)
    strix_logger = logging.getLogger("strix")
    log_path = tmp_path / "strix.log"
    backup_path = tmp_path / "strix.log.1"
    second_backup_path = tmp_path / "strix.log.2"

    try:
        handler = _file_handler(strix_logger)
        handler.maxBytes = 2000

        def _writer(n: int) -> None:
            for i in range(n):
                strix_logger.debug("thread message %d %s", i, "x" * 40)

        threads = [threading.Thread(target=_writer, args=(150,)) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not second_backup_path.exists()
        assert log_path.stat().st_size <= 2000
        if backup_path.exists():
            assert backup_path.stat().st_size <= 2000
    finally:
        teardown()
