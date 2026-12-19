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
        expect(page.locator("#chart svg")).to_be_visible()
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
    expect(page.locator("#cursor")).not_to_have_value("1", timeout=5000)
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


def additional(browser, url, folder, kind):
    """Inspect all selectors, timeline integrity and checkpoint sources offline."""
    reaching = kind in ("reaching", "transfer")
    arm = {
        "timing": "startup_delayed",
        "handoff": "hold",
        "feedback": "cap_relay",
        "reaching": "mlp_startup",
        "transfer": "startup_no_request",
        "startup": "startup_running",
        "packets": "input_guard",
    }[kind]
    context = browser.new_context(
        viewport={"width": 1440, "height": 900}, accept_downloads=True
    )
    context.route(
        "**/*", lambda r: r.continue_() if r.request.url == url else r.abort()
    )
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    expect(page.get_by_role("heading", name="Window log")).to_be_visible(timeout=30000)
    context.set_offline(True)
    if reaching or kind in ("timing", "feedback"):
        expect(page.locator("#fault")).to_be_hidden()
    else:
        for fault in ("timing", "burst", "loss", "swap", "natural"):
            page.locator("#fault").select_option(fault)
            assert fault in page.url
    page.locator("#policy").select_option(arm)
    for width, height in ((1440, 900), (768, 1024), (390, 844)):
        page.set_viewport_size({"width": width, "height": height})
        page.evaluate("document.fonts.ready")
        expect(page.locator("#chart svg")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if width != 768:
            page.screenshot(path=folder / f"{kind}-{width}.png", full_page=width < 1000)
    page.set_viewport_size({"width": 1440, "height": 900})
    page.get_by_role("button", name="Compare policies").click()
    assert (
        page.locator("#compare tbody tr").count()
        == {
            "packets": 2,
            "startup": 8,
            "transfer": 11,
            "reaching": 26,
            "timing": 8,
            "handoff": 3,
            "feedback": 7,
        }[kind]
    )
    page.locator(f"#compare [data-open={arm}]").click()
    page.get_by_role("button", name="Sources and method").click()
    method = page.locator("#source").inner_text()
    assert (
        "000688" if reaching else "000953" if kind == "timing" else "000941"
    ) in method
    assert "mlp.npz" in method and "undefined" not in method
    page.get_by_role("button", name="Session replay").click()
    if reaching:
        page.locator('[data-cohort="C-RT"]').click()
        page.set_viewport_size({"width": 390, "height": 844})
        assert "e10" in page.locator("#floorHint").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("#toggleFloor").click()
        assert "Using 0" in page.locator("#floorHint").inner_text()
        assert page.url.endswith("/zero")
        page.locator("#toggleFloor").click()
        page.set_viewport_size({"width": 1440, "height": 900})
        page.locator('[data-cohort="C-CO"]').click()
    if kind == "feedback":
        assert "clipped transformation" in method
        assert "50 fit" in page.locator("#finding").inner_text()
        page.locator("#policy").select_option("cap_fixed")
        page.get_by_role("button", name="Calibration ledger").click()
        assert page.locator("#ledger tbody tr").count() == 1
        page.get_by_role("button", name="Session replay").click()
        page.locator("#policy").select_option("no_request")
        page.get_by_role("button", name="Calibration ledger").click()
        assert "No paid interval" in page.locator("#ledger").inner_text()
        page.get_by_role("button", name="Session replay").click()
    elif kind == "handoff":
        assert "last startup" in method
        page.locator("#cursor").press("Home")
        assert "Hold" in page.locator("#decision").inner_text()
        page.locator('[data-cohort="m2"]').click()
        page.locator("#fault").select_option("endpoint")
        for mode in ("switch", "continue", "hold"):
            page.locator("#policy").select_option(mode)
            assert "Ridge" not in page.locator("#policy").inner_text()
            assert "undefined" not in page.locator("#trace").inner_text()
    elif kind == "packets":
        page.locator('[data-cohort="m2"]').click()
        page.locator("#fault").select_option("endpoint")
        page.locator("#policy").select_option("startup_fixed")
        assert "Prior completed bin" in page.locator("#finding").inner_text()
    else:
        page.locator("#policy").select_option(
            "fixed"
            if kind == "reaching"
            else "startup_delayed"
            if kind == "timing"
            else "startup_fixed"
        )
    page.get_by_role("button", name="Calibration ledger").click()
    assert "20 s" in page.locator("#ledger").inner_text()
    page.get_by_role("button", name="Session replay").click()
    if kind in ("packets", "handoff"):
        page.locator("#fault").select_option("natural")
    page.locator("#policy").select_option(arm)
    buttons = page.locator("#animals button").all()
    assert len(buttons) == (
        7 if reaching else 10 if kind in ("timing", "handoff", "feedback") else 3
    )
    files = 0
    for button in buttons:
        button.click()
        options = page.locator("#recording option").count()
        assert options > 0
        for i in range(options):
            if options == 1:
                expect(page.locator("#recording")).to_be_disabled()
                assert page.locator("#recording").input_value() in page.url
            else:
                page.locator("#recording").select_option(index=i)
            expect(page.locator("#policy")).to_have_value(arm)
            expect(page.locator("#decision h3")).to_be_visible()
            page.locator("#cursor").press("End")
            assert page.evaluate(
                "document.querySelector('#cursor').value === document.querySelector('#cursor').max"
            )
            assert "undefined" not in page.locator("#trace").inner_text()
            files += 1
    assert files == (
        97 if reaching else 117 if kind in ("timing", "handoff", "feedback") else 20
    )
    with page.expect_download() as download:
        page.get_by_role("button", name="Export trace").click()
    trace = json.loads(Path(download.value.path()).read_text())
    assert trace["outcome"]["policy"] == arm
    assert trace["windows"][-1]["end"] == trace["outcome"]["bins"]
    assert trace["checkpoint"]["files"]["mlp.npz"]
    assert not errors, errors
    context.close()
    print(kind, files, "recordings inspected offline", flush=True)


def run(browser, path, folder):
    with tempfile.TemporaryDirectory() as public:
        shutil.copyfile(path, Path(public) / "index.html")
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=public)
        ) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{server.server_port}/"
            if path.stem == "replay":
                exercise(browser, url, folder)
            else:
                additional(browser, url, folder, path.stem)
            server.shutdown()


if __name__ == "__main__":
    folder = Path("screen-check")
    folder.mkdir(exist_ok=True)
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="chrome", headless=True)
        for target in sys.argv[1:]:
            run(browser, Path(target), folder)
        browser.close()
    print("Viewer controls, offline operation and responsive widths verified")
