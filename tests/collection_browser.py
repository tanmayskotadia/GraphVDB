"""Phase 04. Exercise actual local handlers, including a second writer."""
import re
from playwright.sync_api import expect
from trace_browser import playback


def run_collections(page, origin, folder):
    loc = page.locator

    def click(name):
        loc("#"+name).click()

    def fill(name, value):
        loc("#"+name).fill(value)

    def choose(name, value):
        loc("#"+name).select_option(value)

    def create(name, dimension):
        fill("cName", name)
        fill("cDims", str(dimension))
        choose("cDefaultMetric", "euclidean")
        loc("#createCollection button").click()
        expect(loc("#cVersion")).to_contain_text(f"{dimension}D · rev 0")

    status, results = loc("#cStatus"), loc("#cResults")
    demo = page.request.get(origin + "/items?versioned=1").json()
    click("openCollections")
    expect(loc("#collections")).to_have_js_property("inert", False)
    create("demo2", 2)
    first = loc("#collectionPicker").input_value()
    fill("cVectors", "1, 0\n3, 0\n5")
    click("cSave")
    expect(status).to_contain_text("exactly 2")
    expect(loc("#cVersion")).to_contain_text("rev 0")
    fill("cVectors", "1, 0\n3, 0")
    fill("cCategory", "cs")
    click("cSave")
    expect(status).to_contain_text("Inserted IDs 1, 2")
    fill("cQuery", "0, 0")
    fill("cK", "2")
    click("cSearch")
    expect(results).to_contain_text("ID 1 (1) · ID 2 (3)")
    loc("#cRecord").check()
    click("cSearch")
    playback(loc("#cReplay"))
    click("cCompare")
    expect(loc("#cReplay")).to_be_hidden()
    expect(loc("#cResults .missing")).to_have_count(3)
    expect(results).to_contain_text("Recall 100")
    for method in ("kdtree", "hnsw", "ivfflat"):
        choose("cMethod", method)
        if method == "ivfflat":
            expect(loc("#cLists")).to_have_value("2")
            fill("cProbes","2")
        if method == "hnsw":
            loc("#cGraphOptions summary").click()
            fill("cM","4")
            fill("cConstruction","16")
            fill("cSeed","0")
            loc("#cGraphOptions summary").click()
        click("cBuild")
        expect(status).to_contain_text("Ready")
        click("cSearch")
        expect(results).to_contain_text("ID 1 (1) · ID 2 (3)")
        playback(loc("#cReplay"))
        if method == "kdtree":
            path = f"{origin}/collections/{first}/indexes"
            headers = {"Connection":"close"}
            live = page.request.get(path,headers=headers).json()
            assert page.request.post(path,headers=headers,data=dict(type=method,metric="euclidean",
                instanceId=live["instanceId"],revision=live["revision"])).json()["state"] == "Ready"
            loc("#cReplay").get_by_text("Back", exact=True).click()
            expect(loc("#cReplay")).to_be_hidden()
            expect(status).to_contain_text("index changed")
    page.screenshot(path=folder / "collection-replay.png")
    loc("#cRecord").uncheck()
    click("cCompare")
    expect(loc("#cResults > div")).to_have_count(4)
    expect(results).to_contain_text("2 scored")
    fill("cProbes","1")
    click("cSearch")
    expect(results).to_contain_text("Missed IDs 2")
    expect(results).to_contain_text("Approximate")
    fill("cProbes","2")
    click("cCompare")
    expect(results).to_contain_text("2 scored")
    expect(loc("#cIndexes")).to_contain_text("efConstruction 16")
    expect(loc("#cResults .missing")).to_have_count(0)
    loc("#cResults summary").click()
    expect(loc("#cResults details")).to_contain_text("seed")
    expect(loc("#cResults details")).not_to_contain_text("NaN")
    expect(loc("#cResults details")).to_contain_text(re.compile(r"\d+(?:\.\d+)? (?:\u03bcs|ms)"))
    page.screenshot(path=folder / "collections-ready.png")
    fill("cProbes","1")
    fill("cLists","1")
    choose("cMethod","bruteforce")
    click("cCompare")
    expect(loc("#cResults > div")).to_have_count(4)
    expect(loc("#cResults .missing")).to_have_count(1)
    expect(loc("#cResults .missing")).to_contain_text("Build IVF-Flat")
    expect(results).to_contain_text("ID 1 (1) · ID 2 (3)")
    choose("cMethod","ivfflat")
    click("cSearch")
    expect(status).to_contain_text("Build IVF-Flat")
    fill("cLists","2")
    fill("cProbes","3")
    click("cCompare")
    expect(loc("#cResults .missing")).to_contain_text("probe count")
    expect(loc("#cResults > div")).to_have_count(4)
    fill("cProbes","2")
    print("PASS real IVF build time and partial comparison for changed lists and invalid probes")
    choose("cQuerySource", "1")
    loc("#cExclude").check()
    click("cSearch")
    expect(results).to_contain_text("ID 2 (2)")
    expect(results).not_to_contain_text("ID 1 (")
    choose("cEdit", "1")
    fill("cVectors", "4, 0")
    fill("cMetadata", "draft")
    path = f"{origin}/collections/{first}/vectors"
    stamp = page.request.get(path).json()
    response = page.request.post(path, data={"instanceId":stamp["instanceId"],
        "revision":stamp["revision"],"records":[{"vector":[10,0]}]})
    assert response.ok
    click("cSave")
    expect(status).to_contain_text("Latest revision 2")
    expect(loc("#cVectors")).to_have_value("4, 0")
    expect(loc("#cMetadata")).to_have_value("draft")
    expect(loc("#cIndexes")).to_contain_text("Stale")
    assert page.request.get(path).json()["records"][0]["vector"] == [1,0]
    page.screenshot(path=folder / "collections-conflict.png")
    click("cRetry")
    expect(status).to_contain_text("Updated ID 1")
    choose("cQuerySource", "")
    click("cCompare")
    expect(results).to_contain_text("ID 2 (3) · ID 1 (4)")
    expect(results).to_contain_text("stale")
    choose("cEdit","2")
    click("cDelete")
    expect(status).to_contain_text("Deleted ID 2")
    click("newCollection")
    create("wide", 768)
    fill("cVectors", ",".join(["1"]*768))
    click("cSave")
    expect(status).to_contain_text("Inserted IDs 1")
    choose("cQuerySource","1")
    loc("#cRecord").check()
    click("cSearch")
    expect(results).to_contain_text("ID 1 (0)")
    playback(loc("#cReplay"))
    assert page.evaluate("currentCollection.projection(currentCollection.records[0].vector)") == [0,0]
    loc("#cRecord").uncheck()
    page.route(f"**/collections/{first}/vectors", lambda route: route.fulfill(
        status=503, json={"error":"Temporarily unavailable"}), times=1)
    choose("collectionPicker",first)
    expect(status).to_contain_text("Temporarily unavailable")
    expect(loc("#cWorkspace")).to_be_hidden()
    click("refreshCollections")
    expect(loc("#cVersion")).to_contain_text("2 vectors · 2D · rev 4")
    click("refreshCollections")
    expect(loc("#cEdit option")).to_have_count(3)
    expect(loc('#cEdit option[value="2"]')).to_have_count(0)
    click("closeCollections")
    assert page.request.get(origin + "/items?versioned=1").json() == demo
    print("PASS collection picker, batch, create, build/status, all methods, partial comparison, "
          "conflict/retry, replace, delete, failed switch, refresh and 768D")


def run_overlay(browser, port, folder):
    origin = f"http://127.0.0.1:{port}"
    page = browser.new_page()
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin+"/")
               else route.abort())
    loc = page.locator
    try:
        marker = page.request.post(origin+"/insert", data={"category":"doc","metadata":"same",
                                                          "embedding":[1]+[0]*15}).json()
        def state():
            items = page.request.get(origin+"/items?versioned=1").json()
            ranks = page.request.get(origin+"/benchmark?sourceId=1").json()
            return items, [m["results"] for m in ranks["methods"]]
        initial = state()
        assert marker["id"] in [r["id"] for r in initial[0]["items"]]
        page.goto(origin)
        loc(".tab").nth(1).click()
        loc("#docTitle").fill("same")
        loc("#docText").fill("A numeric test note.")
        def fail_once(path):
            page.route(origin+path, lambda route: route.fulfill(
                status=503, json={"error":"Provider unavailable"}), times=1)
        fail_once("/doc/insert")
        loc("#insertDocBtn").click()
        expect(loc("#insertStatus")).to_contain_text("Provider unavailable")
        expect(loc("#docText")).to_have_value("A numeric test note.")
        loc("#insertDocBtn").click()
        expect(loc("#docCountLabel")).to_have_text("1")
        assert state() == initial
        loc(".tab").nth(2).click()
        loc("#ragQuestion").fill("What does the note say?")
        fail_once("/doc/ask")
        loc("#askBtn").click()
        expect(loc("#chatHistory")).to_contain_text("Provider unavailable")
        expect(loc("#ragQuestion")).to_have_value("What does the note say?")
        loc("#askBtn").click()
        expect(loc("#chatHistory")).to_contain_text("General answer")
        loc(".tab").nth(1).click()
        loc("#docList .del").first.click()
        expect(loc("#docCountLabel")).to_have_text("0")
        assert state() == initial and not errors, errors
        print("PASS failed requests retain inputs, real insert, ask and delete with local model double, unchanged demo and user doc record")
    except Exception:
        page.screenshot(path=folder / "overlay-failure.png")
        raise
    finally:
        page.context.close()
