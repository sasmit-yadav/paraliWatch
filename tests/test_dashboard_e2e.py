"""Browser smoke test of the dashboard: it loads, lists named areas, follows the district picker,
keeps state in the URL, switches language and raises no script errors.

Runs only where Playwright and its Chromium are installed:
    uv run --with playwright playwright install chromium
    PARALI_E2E=1 uv run --with playwright pytest tests/test_dashboard_e2e.py
"""

import os
import socket
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("PARALI_E2E") != "1", reason="set PARALI_E2E=1 to run")


@pytest.fixture(scope="module")
def base_url():
    import uvicorn

    from parali.app.main import app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


def test_dashboard_district_flow(base_url):
    pw = pytest.importorskip("playwright.sync_api")
    errors = []
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        # only the app itself: basemap tiles are not needed for the test
        page.route("**/*", lambda r: r.continue_() if "127.0.0.1" in r.request.url else r.abort())
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_selector("#act-list li button")
        assert page.locator("#act-list li button").count() == 10
        assert page.locator("#watch-card").is_visible()  # region view lists districts to watch

        district = page.locator("#watch-list button").first.get_attribute("data-district")
        page.locator("#watch-list button").first.click()
        page.wait_for_function(
            "d => location.search.includes(encodeURIComponent(d).replace(/%20/g, '+'))", arg=district
        )
        # the URL changes at once; the card follows when the day's data arrives
        page.wait_for_function(
            "d => document.querySelector('#today-title').textContent.includes(d)", arg=district
        )
        assert "block" in page.locator("#act-list li:first-child .act-block").text_content().lower()

        page.locator("#act-list li:first-child button").click()
        page.wait_for_selector("#detail:not([hidden])")
        assert page.locator("#d-villages").inner_text().strip() not in {"", "–"}
        assert "cell=" in page.url

        page.locator("#lang-seg button[data-lang=pa]").click()
        page.wait_for_function("document.documentElement.lang === 'pa'")
        assert any("਀" <= c <= "੿" for c in page.locator("#tab-district").inner_text())

        page.reload(wait_until="networkidle")  # the URL brings back district, area and language
        page.wait_for_selector("#detail:not([hidden])")
        assert page.evaluate("document.documentElement.lang") == "pa"
        browser.close()
    assert not errors, errors
