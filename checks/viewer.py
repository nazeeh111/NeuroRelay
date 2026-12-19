"""UI acceptance checks on a clean Linux worker. Only the test fixture may load."""

import json
import shutil
import sys
import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def exercise(browser, url, folder):
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, accept_downloads=True
    )
    # No requests to external domains, browser profile or account.
    context.route(
        "**/*", lambda r: r.continue_() if r.request.url == url else r.abort()
    )
    page = context.new_page()
    page.set_default_timeout(7000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    if errors:
        raise AssertionError(errors)
    expect(page.get_by_role("heading", name="Window log")).to_be_visible(timeout=18000)
    context.set_offline(True)
    for w, h in [(1440, 900), (768, 1024), (390, 844)]:
        page.set_viewport_size({"width": w, "height": h})
        page.evaluate("document.fonts.ready")
        page.wait_for_function("document.querySelector('#chart svg').clientWidth > 100")
        page.screenshot(path=folder / f"view-{w}.png", full_page=w < 1000)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
        assert page.evaluate("document.fonts.check('500 13px Public Sans')"), w
    page.set_viewport_size({"width": 1440, "height": 900})
    page.get_by_label("Policy", exact=True).select_option("fixed")
    page.get_by_role("button", name="Calibration ledger").click()
    expect(page.get_by_text("Charged", exact=True).first).to_be_attached()
    assert "20 s" in page.locator("#ledger").inner_text()
    page.screenshot(path=folder / "ledger.png")
    page.get_by_role("button", name="Session replay").click()
    for value in ("loss", "timing", "swap", "burst", "natural"):
        page.get_by_label("Condition", exact=True).select_option(value)
        expect(page.locator("#fault")).to_have_value(value)
        assert value in page.url
    page.get_by_label("Policy", exact=True).select_option("relay")
    page.locator("#cursor").press("Home")
    page.get_by_role("button", name="Next window", exact=True).click()
    expect(page.locator("#cursor")).to_have_value("1")
    page.get_by_role("button", name="Play", exact=True).click()
    page.wait_for_function("document.querySelector('#cursor').value>1")
    page.get_by_role("button", name="Pause", exact=True).click()
    page.locator("#detail").click()
    expect(page.locator("#detail")).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="Missed drops", exact=True).click()
    if page.locator("#nextMiss").is_enabled():
        page.locator("#nextMiss").click()
        assert "Missed drop" in page.locator("#decision").inner_text()
    page.get_by_role("button", name="Compare policies").click()
    assert page.locator("#compare tbody tr").count() == 25
    page.screenshot(path=folder / "compare.png")
    page.locator("#compare [data-open=mlp_relay]").click()
    expect(page.locator("#policy")).to_have_value("mlp_relay")
    page.get_by_role("button", name="Sources and method").click()
    assert "DANDI" in page.locator("#source").inner_text()
    page.get_by_role("button", name="Session replay").click()
    with page.expect_download() as download:
        page.get_by_role("button", name="Export trace").click()
    trace = json.loads(Path(download.value.path()).read_text())
    assert trace["outcome"]["policy"] == "mlp_relay"
    assert trace["windows"][-1]["end"] == trace["outcome"]["bins"]
    assert not errors, errors
    if page.locator("#animals button").count() > 1:
        for key, count in (("m2", 9), ("m1b", 6), ("m1a", 5)):
            page.locator(f'[data-cohort="{key}"]').click()
            assert page.locator("#recording option").count() == count
            for i in range(count):
                page.locator("#recording").select_option(index=i)
                assert page.locator("#decision h3").is_visible()
        assert not errors, errors
    context.close()


if __name__ == "__main__":
    folder = Path("screen-check")
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as public:
        shutil.copyfile(sys.argv[1], Path(public) / "index.html")
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=public)
        ) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            with sync_playwright() as api:
                browser = api.chromium.launch(channel="chrome", headless=True)
                exercise(browser, f"http://127.0.0.1:{server.server_port}/", folder)
                browser.close()
            server.shutdown()
    print("Viewer controls, offline operation and responsive widths verified")
