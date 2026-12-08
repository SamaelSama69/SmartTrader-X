"""Keep the shared SQLite recommendation-price cache warm in a worker process.

The worker writes daily bars to SQLite, running more frequently during NSE
hours. Streamlit builds consume the shared cache and only schedule downloads
for missing/stale ticker history.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, time as clock_time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from recommender.data import (
    DOWNLOAD_BATCH_SIZE,
    DOWNLOAD_WORKERS,
    PRICE_CACHE_RETRY_SECONDS,
    fetch_incremental_closes,
    latest_completed_session,
    load_nse_equity_universe,
    recommendation_tickers,
)

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

ACTIVE_INTERVAL = 180.0
IDLE_INTERVAL = max(60.0, float(os.getenv("SMARTTRADER_REFRESH_IDLE_INTERVAL", "1800")))
FULL_MARKET_SLICE = max(0, int(os.getenv("SMARTTRADER_REFRESH_FULL_SLICE", "300")))
MARKET_OPEN = clock_time(9, 15)
MARKET_CLOSE = clock_time(16, 15)

_lock = threading.Lock()
_stop = threading.Event()
_thread: threading.Thread | None = None
_worker_process: subprocess.Popen | None = None
_process_lock_path: Path | None = None
_state = {
    "last_cycle_at": None,
    "last_duration_s": None,
    "last_symbols": 0,
    "last_error": None,
    "cycles": 0,
    "full_enabled": False,
    "full_started": False,
    "full_cursor": 0,
    "universe_count": 0,
    "default_ready": False,
    "full_ready": False,
}


def ensure_started(full_market: bool = False) -> dict:
    """Start the detached refresher once; optionally warm full-market slices."""
    if _disabled():
        return status()
    global _thread, _worker_process
    full_market = full_market or _full_market_default()
    if full_market:
        os.environ["SMARTTRADER_REFRESH_FULL_MARKET"] = "1"
    if os.getenv("SMARTTRADER_REFRESH_WORKER_PROCESS") != "1":
        with _lock:
            if full_market:
                _state["full_enabled"] = True
            if _worker_process is None or _worker_process.poll() is not None:
                _launch_worker_process(full_market=full_market)
        return status()
    with _lock:
        if full_market:
            _state["full_enabled"] = True
    return status()


def refresh_once(full_market: bool | None = None) -> dict:
    """Run one refresh cycle synchronously and record its status."""
    started = time.monotonic()
    with _lock:
        selected_full = _state["full_enabled"] if full_market is None else full_market
        cursor = _state["full_cursor"]

    tickers: list[str] = []
    universe_count = 0
    try:
        universe = load_nse_equity_universe()
        universe_count = len(universe.symbols)
        default_symbols = recommendation_tickers(universe.symbols)
        fresh: set[str] = set()
        try:
            from recommender.price_store import PriceStore
            latest_dates = PriceStore().latest_session_dates(default_symbols)
            expected = _expected_session_day().isoformat()
            fresh = {
                symbol for symbol, latest in latest_dates.items() if latest >= expected
            }
        except Exception:
            logger.debug("Could not inspect cached default-universe freshness", exc_info=True)
        # Still check a rotating subset of already-cached names for corrections,
        # but prioritize first-time history for the default recommendation universe.
        initial = [symbol for symbol in default_symbols if symbol not in fresh]
        audit, cursor = _rolling_slice(
            list(universe.symbols), cursor, FULL_MARKET_SLICE
        )
        tickers = list(dict.fromkeys([*initial, *audit]))
        extra: list[str] = []
        if selected_full:
            # The full universe is warmed over successive timer cycles rather
            # than one burst that competes with the app's interactive requests.
            full_symbols = list(universe.symbols)
            full_set = set(full_symbols)
            candidates = full_symbols + [
                symbol for symbol in default_symbols if symbol not in full_set
            ]
            # A single queue pass starts as soon as a full-market refresh is
            # requested; each network batch remains bounded in data.py.
            extra, cursor = _rolling_slice(
                candidates,
                cursor,
                max(FULL_MARKET_SLICE, len(candidates)),
            )
            tickers = list(dict.fromkeys([*default_symbols, *extra]))

        frames = fetch_incremental_closes(
            tickers,
            min_retry_seconds=PRICE_CACHE_RETRY_SECONDS,
            batch_size=DOWNLOAD_BATCH_SIZE,
            max_workers=DOWNLOAD_WORKERS,
        )
        from recommender.price_store import PriceStore
        requested_symbols = list(dict.fromkeys([*default_symbols, *tickers]))
        latest_dates = PriceStore().latest_session_dates(requested_symbols)
        if frames:
            returned_dates = {
                symbol: pd.Timestamp(frame.index.max()).date().isoformat()
                for symbol, frame in frames.items()
                if not frame.empty
            }
            latest_dates.update(returned_dates)
        expected_session = _expected_session_day().isoformat()
        default_ready = all(
            latest_dates.get(symbol, "") >= expected_session
            for symbol in default_symbols
        )
        full_cursor = cursor
        full_ready = bool(
            selected_full
            and full_cursor == 0
            and all(
                latest_dates.get(symbol, "") >= expected_session
                for symbol in universe.symbols
            )
        )
        elapsed = time.monotonic() - started
        with _lock:
            _state.update(
                last_cycle_at=datetime.now(timezone.utc),
                last_duration_s=round(elapsed, 2),
                last_symbols=len(latest_dates),
                last_error=None,
                cycles=_state["cycles"] + 1,
                full_cursor=full_cursor,
                universe_count=universe_count,
                default_ready=default_ready,
                full_ready=full_ready,
            )
        logger.info(
            "Price cache refreshed: %s symbols in %.1fs", f"{len(frames):,}", elapsed
        )
    except Exception as exc:
        logger.warning("Price cache refresh failed: %s", exc)
        with _lock:
            _state["last_error"] = str(exc)
            _state["universe_count"] = universe_count
            _state["full_cursor"] = cursor
    return status()


def status() -> dict:
    """Snapshot for the UI; safe to call from any Streamlit session."""
    with _lock:
        last = _state["last_cycle_at"]
        thread = _thread
        process = _worker_process
        payload = dict(_state)
    if process is None:
        try:
            pid = int(_lock_path().read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            process_running = True
        except ProcessLookupError:
            process_running = False
            try:
                _lock_path().unlink(missing_ok=True)
            except OSError:
                pass
        except PermissionError:
            process_running = True
        except (OSError, ValueError):
            process_running = False
    else:
        process_running = process.poll() is None
    payload.update(
        enabled=not _disabled(),
        running=(
            thread is not None and thread.is_alive()
        ) or process_running,
        last_cycle_at=last.isoformat() if last else None,
        seconds_since_last_cycle=(
            int((datetime.now(timezone.utc) - last).total_seconds()) if last else None
        ),
        next_interval_s=int(_next_interval()),
    )
    if payload["last_cycle_at"] is None:
        try:
            from recommender.price_store import PriceStore
            expected = _expected_session_day().isoformat()
            symbols = recommendation_tickers(load_nse_equity_universe().symbols)
            dates = PriceStore().latest_session_dates(symbols)
            payload["default_ready"] = bool(symbols) and all(
                dates.get(symbol, "") >= expected for symbol in symbols
            )
            payload["last_symbols"] = len(dates)
            if payload["default_ready"] and payload["running"]:
                payload["last_cycle_at"] = (
                    datetime.now(timezone.utc).isoformat()
                )
        except Exception:
            logger.debug("Could not infer cache status from SQLite", exc_info=True)
    return payload


def reset_for_tests() -> None:
    """Stop the worker and clear state (tests only)."""
    global _thread, _worker_process, _process_lock_path
    _stop.set()
    thread = _thread
    if thread is not None:
        thread.join(timeout=1)
    with _lock:
        _thread = None
        _worker_process = None
        _process_lock_path = None
        _state.update(
            last_cycle_at=None,
            last_duration_s=None,
            last_symbols=0,
            last_error=None,
            cycles=0,
            full_enabled=False,
            full_started=False,
            full_cursor=0,
            universe_count=0,
            default_ready=False,
            full_ready=False,
        )
    _stop.clear()


def _acquire_process_lock() -> bool:
    """Prevent duplicate workers from multiple Streamlit sessions/processes."""
    global _process_lock_path
    lock_path = _lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            lock_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as lock_file:
            lock_file.write(str(os.getpid()))
        _process_lock_path = lock_path
        return True
    except FileExistsError:
        try:
            pid = int(lock_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                lock_path.unlink()
            except OSError:
                return False
            return _acquire_process_lock()
        except PermissionError:
            return False
        except OSError:
            return False
        return False


def _release_process_lock() -> None:
    lock_path = _process_lock_path or _lock_path()
    try:
        pid = int(lock_path.read_text(encoding="utf-8").strip())
        if pid == os.getpid():
            lock_path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _lock_path() -> Path:
    configured = os.getenv("SMARTTRADER_REFRESH_LOCK")
    if configured:
        return Path(configured)
    db_path = Path(os.getenv("SMARTTRADER_PRICE_DB", ".cache/prices.sqlite3"))
    return db_path.with_name(f"{db_path.name}.refresh.lock")


def _launch_worker_process(full_market: bool = False) -> None:
    global _worker_process, _thread
    if os.getenv("SMARTTRADER_REFRESH_WORKER_PROCESS") == "1":
        return
    if _worker_process is not None and _worker_process.poll() is None:
        return
    env = os.environ.copy()
    env["SMARTTRADER_REFRESH_WORKER_PROCESS"] = "1"
    if full_market:
        env["SMARTTRADER_REFRESH_FULL_MARKET"] = "1"
        env["SMARTTRADER_REFRESH_FULL_SLICE"] = str(
            max(FULL_MARKET_SLICE, 3000)
        )
    command = [
        sys.executable,
        "-m",
        "recommender.refresh",
        "--worker",
    ]
    try:
        _worker_process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        time.sleep(0.2)
        if _worker_process.poll() is not None:
            logger.error("Price cache worker process exited during startup")
            _worker_process = None
    except Exception:
        logger.exception("Could not start price cache worker process; using daemon thread")
        _launch_worker_thread()


def _launch_worker_thread() -> None:
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(
            target=_worker, name="price-cache-refresh", daemon=True
        )
        _thread.start()


def _worker() -> None:
    # Worker subprocess intentionally operates outside a pytest-inherited env.
    global _thread
    _thread = threading.current_thread()
    try:
        while not _stop.is_set():
            try:
                refresh_once()
            except Exception as exc:
                logger.warning("Price cache worker error: %s", exc)
            interval = _next_interval()
            deadline = time.monotonic() + interval
            while not _stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                _stop.wait(min(30.0, remaining))
    finally:
        _release_process_lock()


def run_worker_process() -> None:
    """CLI entry point for the long-lived process refresh worker."""
    if not _acquire_process_lock():
        logger.info("Price cache worker already running in another process")
        return
    os.environ["SMARTTRADER_REFRESH_WORKER_PROCESS"] = "1"
    _worker()


if __name__ == "__main__" and "--worker" in sys.argv:
    run_worker_process()


def _rolling_slice(symbols: list[str], cursor: int, size: int):
    total = len(symbols)
    if total == 0 or size <= 0:
        return [], cursor
    size = min(size, total)
    start = cursor % total
    end = start + size
    if end <= total:
        return symbols[start:end], end % total
    return symbols[start:] + symbols[: end - total], end % total


def _next_interval() -> float:
    return ACTIVE_INTERVAL if _market_open(datetime.now(IST)) else IDLE_INTERVAL


def _expected_session_day():
    moment = datetime.now(IST)
    if moment.weekday() < 5 and moment.time() >= clock_time(9, 15):
        return moment.date()
    return latest_completed_session(moment)


def _full_market_default() -> bool:
    configured = os.getenv("SMARTTRADER_REFRESH_FULL_MARKET")
    if configured is None:
        return False
    return configured.strip().lower() in {"1", "true", "yes", "on"}


def _market_open(moment: datetime) -> bool:
    return moment.weekday() < 5 and MARKET_OPEN <= moment.time() < MARKET_CLOSE


def _disabled() -> bool:
    if os.getenv("SMARTTRADER_DISABLE_BACKGROUND_REFRESH", "").strip().lower() in {
        "1", "true", "yes", "on",
    }:
        return True
    # pytest-xdist workers may inherit PYTEST_CURRENT_TEST and later clear it;
    # runner detection is stable for the full lifetime of the process.
    if os.getenv("SMARTTRADER_REFRESH_WORKER_PROCESS") == "1":
        return False
    return (
        "PYTEST_XDIST_WORKER" in os.environ
        or any("pytest" in Path(arg).name.lower() for arg in sys.argv[:1])
    )
