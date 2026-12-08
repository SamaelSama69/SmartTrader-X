"""Playwright visual audit: visit every dashboard tab, screenshot, flag anomalies.

Each tab has a unique render marker. The audit waits for that marker (and for
Plotly charts, when the tab is expected to contain one) before capturing, so a
slow Streamlit rerun cannot leave the previous tab's content in the shot.
"""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts" / "tabs"
ART.mkdir(parents=True, exist_ok=True)

# (nav label, marker that proves this tab rendered, expect a plotly chart)
TABS = [
    ("Home", "Follow the four-step flow", False),
    ("Recommendations", "What the columns mean", False),
    ("Testing Lab (walkthrough)", "Strategy Testing Lab", False),
    ("Costs", "What the platforms charge", False),
    ("Holdings", "Record the fill after your broker confirms", False),
    ("Live Desk", "Live desk", False),
    ("Market Pulse", "Nifty 50 Trend", True),
    ("News Hub", "Market Intelligence Hub", False),
    ("Strategy Scanner", "High-Conviction Scanner", False),
    ("Deep Analysis", "Ticker Analysis", False),
    ("Portfolio Hub", "Portfolio Management", False),
    ("Performance Report", "Strategy Performance Hub", False),
    ("Actions Hub", "Actions Hub: Audit Trail", False),
    ("Log Viewer", "System Log Viewer", False),
    ("Help & Guides", "Help Guides", False),
]

ANOMALY_PATTERNS = [
    (re.compile(r"[-+]?\d{4,}(\.\d+)?%"), "huge percentage"),
    (re.compile(r"\bnan\b", re.I), "NaN"),
    (re.compile(r"\binf(inity)?\b", re.I), "Infinity"),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_app() -> tuple[subprocess.Popen, str]:
    port = _free_port()
    env = os.environ.copy()
    env.update(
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
        cwd=str(ROOT), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit exited {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return proc, f"http://127.0.0.1:{port}"
        except OSError:
            time.sleep(0.25)
    raise RuntimeError("Streamlit did not start")


def wait_for_tab(page, marker: str, expect_chart: bool) -> bool:
    """Wait until the new tab's marker is present, then let charts settle."""
    try:
        page.wait_for_function(
            "marker => document.body.innerText.includes(marker)",
            arg=marker,
            timeout=30_000,
        )
    except Exception:
        return False

    # Give Streamlit time to drop the previous tab's nodes and load Plotly.
    page.wait_for_timeout(2500)
    if expect_chart:
        for _ in range(16):
            if page.locator(".js-plotly-plot").count() > 0:
                break
            page.wait_for_timeout(500)
        page.wait_for_timeout(500)
    return True


def main() -> int:
    proc, url = start_app()
    findings: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            console_errors: list[str] = []
            page.on("pageerror", lambda e: console_errors.append(str(e)))
            page.on(
                "console",
                lambda m: console_errors.append(m.text) if m.type == "error" else None,
            )
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            page.get_by_role("heading", name="SmartTrader Pro").wait_for(timeout=60_000)

            for label, marker, expect_chart in TABS:
                before = len(console_errors)
                try:
                    page.locator('[data-testid="stRadio"] label').filter(
                        has_text=label
                    ).first.click()
                except Exception as exc:  # noqa: BLE001
                    findings.append(f"[{label}] could not select tab: {exc}")
                    continue

                if not wait_for_tab(page, marker, expect_chart):
                    findings.append(f"[{label}] marker never appeared: {marker!r}")
                    continue

                slug = re.sub(r"[^a-z0-9]+", "_", marker.lower()).strip("_")[:40]
                shot = ART / f"{slug}.png"
                page.screenshot(path=str(shot), full_page=True)

                body = page.locator("body").inner_text()
                for pattern, name in ANOMALY_PATTERNS:
                    for match in pattern.finditer(body):
                        findings.append(f"[{label}] suspicious {name}: {match.group(0)}")
                if expect_chart and page.locator(".js-plotly-plot").count() == 0:
                    findings.append(f"[{label}] expected a chart but none rendered")
                if len(console_errors) > before:
                    for err in console_errors[before:]:
                        findings.append(f"[{label}] console error: {err}")

                print(f"OK  {label:22} -> {shot.name}")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    print("\n=== FINDINGS ===")
    if not findings:
        print("none")
    for f in findings:
        print("-", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
