"""Use the real Faiss worker from the Collections panel in Chrome."""
import argparse
from pathlib import Path
import random

from playwright.sync_api import expect, sync_playwright
from ivfrabitq_api import ENGINE, real_lab, version


def run(browser, binary, python):
    with real_lab(binary, python) as w:
        w.start()
        caps = w.call("/collections")
        rng = random.Random(17)
        d = 16
        c = w.call("/collections", dict(name="one bit", source="test", dimension=d, metric="euclidean"))
        base = "/collections/"+c["collectionId"]
        rows = [dict(vector=[rng.random() for _ in range(d)], category="A") for _ in range(320)]
        stamp = version(w.call(base+"/vectors", dict(version(c), records=rows)))
        recipe = dict(stamp, type="ivfpq", metric="euclidean", nlist=4, seed=17)
        assert w.call(base+"/indexes", recipe)["state"] == "Ready"
        origin = f"http://127.0.0.1:{w.host}"
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin+"/")
                   else route.abort())
        page.set_default_timeout(10000)
        loc = page.locator
        try:
            page.goto(origin)
            loc("#openCollections").click()
            method = loc("#cMethod")
            method.select_option(ENGINE)
            expect(loc("#cLists")).to_have_value(str(recipe["nlist"]))
            expect(loc("#cIvfSeed")).to_have_value(str(recipe["seed"]))
            expect(loc("#cCandidates")).to_be_visible()
            expect(loc("#cSearch")).to_be_disabled()
            loc("#cBuild").click()
            expect(loc("#cSearch")).to_be_enabled()
            results = loc("#cResults")
            loc("#cQuery").fill(", ".join(map(str, rows[0]["vector"])))
            loc("#cK").fill("10")
            loc("#cCandidates").fill("50")
            loc("#cProbes").fill("2")
            loc("#cSearch").click()
            expect(results).to_contain_text("2 of 4 lists probed")
            expect(results).to_contain_text("Candidate recall")
            expect(results).to_contain_text("ID 1 (0)")
            saved = w.call(base+"/indexes")["indexes"][-1]
            expect(results).to_contain_text(saved["buildId"])
            loc("#cResults summary").click()
            expect(results).to_contain_text("sign bytes")
            loc("#cQuerySource").select_option("2")
            loc("#cProbes").fill("4")
            with page.expect_response(lambda r: r.url.endswith("/compare")) as response:
                loc("#cCompare").click()
            actual = {row["algorithm"]:row for row in response.value.json()["methods"] if row["status"]=="ok"}
            assert set(("bruteforce","ivfflat","ivfpq",ENGINE)) <= actual.keys()
            assert actual[ENGINE]["buildId"] == saved["buildId"] and actual[ENGINE]["nprobe"] == 4
            assert actual[ENGINE]["candidateCount"] == 50
            expect(results).to_contain_text(caps[ENGINE]["label"])
            expect(results).to_contain_text("4 of 4 lists probed")
            expect(results).to_contain_text("ID 2 (0)")
            results.scroll_into_view_if_needed()
            page.screenshot(path=binary.parent/"ivfrabitq.png")
            loc("#cFilter").select_option("A")
            expect(loc("#cSearch")).to_be_disabled()
            loc("#cFilter").select_option(index=0)
            loc("#cLists").fill("3")
            loc("#cCompare").click()
            expect(results).to_contain_text("Rebuild the index")
            loc("#cLists").fill("4")
            w.stop()
            loc("#cCompare").click()
            expect(results).to_contain_text("Worker unavailable")
            expect(results).to_contain_text("ID 2 (0)")
            expect(loc("#cSearch")).to_be_disabled()
            w.start()
            loc("#refreshCollections").click()
            loc("#cIndexes").get_by_role("button",name="Reopen").click()
            expect(loc("#cIndexes")).to_contain_text("Reload")
            loc("#cSearch").click()
            expect(results).to_contain_text(saved["buildId"])
            w.call(base+"/vectors", dict(stamp, records=rows[:1]))
            loc("#refreshCollections").click()
            expect(loc("#cIndexes")).to_contain_text("Stale")
            expect(loc("#cSearch")).to_be_disabled()
            assert not errors, errors
            print("PASS real worker controls, four methods, typed and stored queries, outage, reopen and staleness")
        finally:
            page.context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("python", type=Path, help="Python in the Faiss environment")
    parser.add_argument("--channel", default="chrome")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        print("Chromium",browser.version)
        run(browser, args.binary.resolve(), args.python.absolute())
        browser.close()
