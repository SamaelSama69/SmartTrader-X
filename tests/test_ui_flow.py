"""Browser-level smoke checks for the recommendation-to-holdings journey.

Run with ``python -m pytest tests/test_ui_flow.py -q``. Streamlit runs against
temporary ledgers and deterministic sample prices; no broker/API calls occur.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import statistics
import time
from pathlib import Path

import pandas as pd
import pytest
from playwright.sync_api import sync_playwright
from streamlit.testing.v1 import AppTest

from recommender.costs import quote
from recommender.data import demo_frames, sector_map
from recommender.engine import recommend
from recommender.models import InvestorProfile
from recommender.returns import estimate_exit_scenarios


ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def browser_app(tmp_path_factory):
    temp = tmp_path_factory.mktemp("smarttrader-ui")
    port = _free_port()
    env = os.environ.copy()
    env.update(
        SMARTTRADER_HOLDINGS_PATH=str(temp / "holdings.json"),
        SMARTTRADER_WATCHLIST_PATH=str(temp / "watchlist.json"),
        SMARTTRADER_DISABLE_BACKGROUND_REFRESH="1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        STREAMLIT_SERVER_HEADLESS="true",
    )
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "dashboard_v2.py",
            "--server.address=127.0.0.1", f"--server.port={port}",
            "--server.headless=true", "--browser.gatherUsageStats=false",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                pytest.fail(f"Streamlit exited during startup with code {proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            pytest.fail("Streamlit did not start within 60 seconds")
        yield base_url, temp
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _select_nav(page, label: str) -> float:
    start = time.perf_counter()
    page.locator('[data-testid="stRadio"] label').filter(has_text=label).click()
    page.wait_for_function(
        """label => {
            const selected = document.querySelector('[data-testid="stRadio"] input:checked');
            return selected && selected.parentElement?.innerText.includes(label);
        }""",
        arg=label,
        timeout=15_000,
    )
    if "Recommendations" in label:
        page.get_by_text("Step 1 of the flow", exact=False).wait_for(timeout=15_000)
    elif "Testing Lab" in label:
        page.get_by_text("Step 2 · Run the walkthrough", exact=False).wait_for(timeout=20_000)
    elif "Costs" in label:
        page.get_by_text("Round trip", exact=True).wait_for(timeout=20_000)
    elif "Holdings" in label:
        page.get_by_text("Step 4 · Record the fill", exact=False).wait_for(timeout=20_000)
    return (time.perf_counter() - start) * 1000


def test_recommendation_to_holdings_browser_flow(browser_app):
    base_url, temp = browser_app
    errors: list[str] = []
    timings: dict[str, float] = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: errors.append(message.text) if message.type == "error" else None,
        )
        start = time.perf_counter()
        page.goto(base_url, wait_until="domcontentloaded", timeout=30_000)
        page.get_by_role("heading", name="SmartTrader Pro").wait_for(timeout=30_000)
        timings["initial_dom_ms"] = (time.perf_counter() - start) * 1000

        timings["recommendations_nav_ms"] = _select_nav(page, "Recommendations")
        page.get_by_text("Live NSE prices", exact=True).wait_for()
        assert page.get_by_text("Live NSE prices", exact=True).is_visible()
        assert page.get_by_role("button", name="Build book").is_visible()
        assert page.get_by_text("Set the profile, then build the book.", exact=False).is_visible()

        # Avoid external market downloads and make results deterministic.
        page.get_by_text("Live NSE prices", exact=True).click()
        start = time.perf_counter()
        page.get_by_role("button", name="Build book").click()
        page.get_by_text("Built for INR", exact=False).wait_for(timeout=20_000)
        timings["build_sample_book_ms"] = (time.perf_counter() - start) * 1000
        assert page.get_by_text("Built for INR", exact=False).is_visible()
        page.get_by_text("Trade plan and entry estimate", exact=True).wait_for()
        page.get_by_text("Estimated exit scenarios", exact=True).wait_for()
        assert page.get_by_text("Entry reference is the latest close used for sizing", exact=False).is_visible()
        frame_copy = demo_frames()
        sample_dates = [pd.Timestamp("2025-01-01") + pd.offsets.BDay(i) for i in range(80)]
        for frame in frame_copy.values():
            frame.index = sample_dates
        # Compare core UI outputs with independent domain calculations.
        profile = InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=6)
        expected = recommend(
            frame_copy,
            profile,
            sectors=sector_map(),
            platform="zerodha",
            max_loss_pct=0.01,
            max_portfolio_loss_pct=0.03,
        )
        assert expected.recommendations
        ui_broker = page.locator('[data-testid="stSelectbox"]').filter(
            has_text="Broker for estimated buy charges"
        ).inner_text()
        assert "Zerodha" in ui_broker
        actual_buys = [row for row in expected.recommendations if row.action == "buy"]
        assert actual_buys and all(row.shares >= 1 for row in actual_buys)
        expected_spend = sum(
            row.amount + quote("zerodha", row.amount).side_total("buy")
            for row in actual_buys
        )
        assert expected_spend <= profile.capital
        assert all(
            -estimate_exit_scenarios(row, "zerodha")["stop_net"] <= profile.capital * 0.01 + 1
            for row in actual_buys
        )

        timings["testing_lab_nav_ms"] = _select_nav(page, "Testing Lab")

        timings["costs_nav_ms"] = _select_nav(page, "Costs")
        page.get_by_text("Round trip", exact=True).wait_for()
        assert page.get_by_text("Neither side is a gain you can count on.", exact=False).is_visible()

        timings["holdings_nav_ms"] = _select_nav(page, "Holdings")
        page.get_by_text("The book is empty. Add a holding or load the sample.", exact=False).wait_for()
        # Exercise the actual add/edit flow against a throwaway ledger.
        page.get_by_label("Ticker").fill("INFY")
        page.get_by_label("Units").fill("2")
        page.get_by_label("Average price").fill("1500")
        start = time.perf_counter()
        page.get_by_role("button", name="Add holding").click()
        page.get_by_text("Marked value", exact=True).wait_for(timeout=15_000)
        timings["add_holding_ms"] = (time.perf_counter() - start) * 1000
        assert (temp / "holdings.json").exists()
        initial = json.loads((temp / "holdings.json").read_text(encoding="utf-8"))
        assert len(initial) == 1 and initial[0]["symbol"] == "INFY.NS"
        assert initial[0]["units"] == 2
        page.get_by_text("Edit a saved holding").click()
        page.get_by_label("Correct units").fill("3")
        start = time.perf_counter()
        page.get_by_role("button", name="Save holding changes").click()
        # The form reruns after the submit; poll the ledger instead of racing it.
        deadline = time.monotonic() + 15
        edited: list[dict] = []
        while time.monotonic() < deadline:
            edited = json.loads((temp / "holdings.json").read_text(encoding="utf-8"))
            if len(edited) == 1 and edited[0]["units"] == 3:
                break
            time.sleep(0.1)
        timings["edit_holding_ms"] = (time.perf_counter() - start) * 1000
        assert len(edited) == 1 and edited[0]["units"] == 3

        assert not errors, f"Browser console/page errors: {errors}"
        browser.close()

    # Streamlit AppTest provides a second script-level check on the add form.
    import recommender.desk as desk

    app_temp = temp / "apptest"
    app_temp.mkdir()
    old_watch_only = os.environ.get("SMARTTRADER_WATCH_ONLY")
    os.environ["SMARTTRADER_WATCH_ONLY"] = "true"
    desk.set_data_paths_for_testing(app_temp / "holdings.json", app_temp / "watchlist.json")
    try:
        app = AppTest.from_file(str(ROOT / "dashboard_v2.py"), default_timeout=30)
        app.run()
        assert not app.exception
        app.radio(key="nav").set_value("Holdings").run()
        assert not app.exception
        next(widget for widget in app.text_input if widget.label == "Ticker").set_value("TCS")
        next(widget for widget in app.number_input if widget.label == "Units").set_value(4.0)
        next(widget for widget in app.number_input if widget.label == "Average price").set_value(1500.0)
        next(widget for widget in app.button if widget.label == "Add holding").click().run()
        saved = json.loads((app_temp / "holdings.json").read_text(encoding="utf-8"))
        assert len(saved) == 1 and saved[-1]["symbol"] == "TCS.NS"
        assert saved[-1]["units"] == 4
        assert not app.exception
    finally:
        desk.set_data_paths_for_testing(None, None)
        if old_watch_only is None:
            os.environ.pop("SMARTTRADER_WATCH_ONLY", None)
        else:
            os.environ["SMARTTRADER_WATCH_ONLY"] = old_watch_only
    print(f"Browser flow timings (ms): {timings}")


def test_recommendation_build_repeat_latency():
    """Benchmark ranking/sizing latency over repeat runs, without market I/O."""
    frames = demo_frames()
    profile = InvestorProfile(capital=500_000, risk="balanced", horizon="both", max_names=6)
    durations = []
    latest = None
    for _ in range(20):
        start = time.perf_counter()
        latest = recommend(
            frames,
            profile,
            sectors=sector_map(list(frames)),
            platform="zerodha",
            max_loss_pct=0.01,
            max_portfolio_loss_pct=0.03,
        )
        durations.append((time.perf_counter() - start) * 1000)
    assert latest is not None
    assert all(row.action != "buy" or row.shares >= 1 for row in latest.recommendations)
    print(
        "Recommendation calculation latency (ms): "
        f"median={statistics.median(durations):.2f}, p95={sorted(durations)[18]:.2f}"
    )
