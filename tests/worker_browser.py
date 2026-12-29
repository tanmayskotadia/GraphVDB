"""Drive the collection UI against the real host and a disposable loopback worker."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from worker_api import lab


def run_worker(browser, binary, folder):
    with lab(binary, 5000) as w:
        w.seed()
        origin = f"http://127.0.0.1:{w.host}"
        page = browser.new_page(viewport={"width": 1280, "height": 960})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin+"/")
                   else route.abort())
        page.set_default_timeout(8000)
        loc = page.locator
        try:
            page.goto(origin)
            loc("#openCollections").click()
            method = loc("#cMethod")
            state = loc("#cWorkerState")
            results = loc("#cResults")
            worker = w.call("/collections")["worker"]
            option = method.locator(f'option[value="{worker["engine"]}"]')
            expect(state).to_contain_text("Unavailable")
            expect(option).to_have_js_property("disabled",True)
            w.start()
            loc("#refreshCollections").click()
            expect(state).to_contain_text("Available")
            cap = w.call("/collections")["worker"]
            expect(option).to_have_text(cap["label"])
            loc("#cMetric").select_option("manhattan")
            expect(option).to_have_js_property("disabled",True)
            expect(state).to_contain_text("Requires")
            loc("#cMetric").select_option(cap["metrics"][0])
            method.select_option(cap["engine"])
            expect(loc("#cSearch")).to_be_disabled()
            loc("#cWorkerDetails summary").click()
            for value in (cap["runtime"], cap["settings"]["implementation"], cap["version"],
                          str(cap["limits"]["maxCandidates"])):
                expect(loc("#cWorkerInfo")).to_contain_text(value)
            loc("#cWorkerDetails summary").click()
            loc("#cBuild").click()
            expect(loc("#cIndexes")).to_contain_text("Ready")
            loc("#cQuery").fill("0, 0")
            loc("#cK").fill("2")
            for invalid in ("1", str(cap["limits"]["maxCandidates"]+1)):
                loc("#cCandidates").fill(invalid)
                expect(loc("#cSearch")).to_be_disabled()
                expect(state).to_contain_text("Candidates must be between")
            loc("#cCompare").click()
            expect(results).to_contain_text("ID 101 (1) · ID 42 (3)")
            expect(results).to_contain_text("Candidates must be between")
            assert not w.calls("search")
            loc("#cCandidates").fill("3")
            expect(loc("#cSearch")).to_be_enabled()
            loc("#cSearch").click()
            expect(results).to_contain_text("ID 101 (1) · ID 42 (3)")
            expect(results).to_contain_text("3 rescored")
            expect(loc("#cClientTime")).to_contain_text("Client request")
            loc("#cFilter").select_option("private")
            expect(state).to_contain_text("Clear")
            expect(loc("#cSearch")).to_be_disabled()
            expect(method).to_have_value(cap["engine"])
            loc("#cFilter").select_option(index=0)
            loc("#cQuerySource").select_option("101")
            loc("#cExclude").check()
            expect(loc("#cSearch")).to_be_disabled()
            loc("#cExclude").uncheck()
            loc("#cCompare").click()
            expect(results).to_contain_text("Overhead")
            expect(results).to_contain_text("ID 101 (0)")
            expect(results).to_contain_text("Recall 100")
            results.scroll_into_view_if_needed()
            page.screenshot(path=folder/"worker.png")
            w.fault("pause-search")
            loc("#cCompare").click()
            w.wait()
            w.stop()
            expect(state).to_contain_text("Unavailable")
            expect(results).to_contain_text("ID 101 (0)")
            expect(results).to_contain_text("Worker unavailable")
            expect(results).not_to_contain_text("Overhead")
            expect(method).to_have_value(cap["engine"])
            expect(loc("#cSearch")).to_be_disabled()
            results.scroll_into_view_if_needed()
            page.screenshot(path=folder/"worker-offline.png")
            w.start()
            loc("#refreshCollections").click()
            expect(method).to_have_value(cap["engine"])
            loc("#cIndexes").get_by_role("button",name="Reopen").click()
            expect(loc("#cSearch")).to_be_enabled()
            loc("#cSearch").click()
            expect(results).to_contain_text("ID 101 (0)")
            loc("#cIndexes").get_by_role("button",name="Close index").click()
            expect(loc("#cSearch")).to_be_disabled()
            w.write()
            loc("#refreshCollections").click()
            expect(loc("#cIndexes")).to_contain_text("Stale")
            expect(loc("#cIndexes button")).to_have_count(0)
            expect(loc("#cSearch")).to_be_disabled()
            loc("#cBuild").click()
            expect(loc("#cSearch")).to_be_enabled()
            assert not errors, errors
            print("PASS worker capabilities, settings, typed and stored searches, timing, disconnect, reopen and write")
        finally:
            page.context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("--channel")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True)
        print("Chromium", browser.version)
        run_worker(browser, args.binary.resolve(), args.binary.parent)
        browser.close()
