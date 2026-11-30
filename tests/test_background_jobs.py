from __future__ import annotations

from threading import Event
from time import sleep
from uuid import uuid4

from utils.background_jobs import request


def test_background_request_returns_without_waiting_for_worker():
    started = Event()
    finish = Event()
    key = str(uuid4())

    def slow_job():
        started.set()
        finish.wait(timeout=2)
        return "ready"

    value, refreshing, error = request(key, slow_job)

    assert value is None
    assert refreshing is True
    assert error is None
    assert started.wait(timeout=1)
    finish.set()

    for _ in range(100):
        value, refreshing, error = request(key, slow_job)
        if value == "ready":
            break
        sleep(0.01)
    assert (value, refreshing, error) == ("ready", False, None)


def test_background_request_reuses_fresh_value():
    key = str(uuid4())
    calls = []

    def job():
        calls.append(1)
        return "cached"

    for _ in range(100):
        value, refreshing, _ = request(key, job)
        if value is not None:
            break
        sleep(0.01)

    value, refreshing, error = request(key, job)
    assert (value, refreshing, error) == ("cached", False, None)
    assert len(calls) == 1
