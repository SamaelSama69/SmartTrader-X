"""Small process-wide stale-while-refresh background job cache."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from time import monotonic


_executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="smarttrader-bg")
_lock = Lock()
_values: dict[str, tuple[float, object]] = {}
_futures: dict[str, Future] = {}


def request(key: str, function, *args, ttl: float = 300, **kwargs):
    """Return the latest value immediately and start/continue refresh if stale.

    Result tuple is ``(value, refreshing, error)``. A previous good value is
    retained when a refresh fails.
    """
    now = monotonic()
    with _lock:
        cached = _values.get(key)
        future = _futures.get(key)
        if future is not None and future.done():
            try:
                _values[key] = (now, future.result())
            except Exception as exc:
                error = exc
            else:
                error = None
            _futures.pop(key, None)
            cached = _values.get(key)
            if cached and now - cached[0] < ttl:
                return cached[1], False, None
        else:
            error = None
        if cached and now - cached[0] < ttl:
            return cached[1], future is not None, None
        if future is None:
            _futures[key] = _executor.submit(function, *args, **kwargs)
            future = _futures[key]
        return (cached[1] if cached else None), True, error
