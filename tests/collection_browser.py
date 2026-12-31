"""Phase 04. Exercise actual local handlers, including a second writer."""
import re
from playwright.sync_api import expect
from trace_browser import playback
from hybrid_browser import run_hybrid


def paged_collections(page, origin, folder):
    """Use unique categories and jump between pages during a single search."""
    loc = page.locator
    def post(path, **data):
        result = page.request.post(origin+path, data=data)
        assert result.ok, result.text()
        return result.json()

    c = post("/collections", name="Paged", dimension=2, source="fixture", metric="euclidean")
    base = "/collections/"+c["collectionId"]
    post(base+"/vectors", instanceId=c["instanceId"], revision=c["revision"],
         records=[dict(vector=[i,1], category=f"group-{i:04d}") for i in range(1,541)])
    loc("#openCollections").click()
    expect(loc("#collections")).to_have_js_property("inert", False)
    loc("#collectionPicker").select_option(c["collectionId"])
    expect(loc("#cVersion")).to_contain_text("540 vectors")
    loc("#cQuerySource").select_option("2")
    loc("#cExcludeId").select_option("1")
    loc("#cNext").click()
    expect(loc("#cPrevious")).to_be_enabled()
    expect(loc("#cQuerySource")).to_have_value("2")
    expect(loc("#cExcludeId")).to_have_value("1")
    loc("#cFilter").select_option("group-0535")
    loc("#cPrevious").click()
    expect(loc("#cPrevious")).to_be_disabled()
    expect(loc("#cFilter option:checked")).to_have_text("group-0535")
    loc("#cRecord").check()
    loc("#cSearch").click()
    expect(loc("#cResults")).to_contain_text("ID 535 (533)")
    expect(loc("#cReplay canvas")).to_be_visible()
    loc("#cRecord").uncheck()
    loc("#cFilter").select_option(index=0)
    loc("#cCustomCategory").fill("group-0537")
    loc("#cSearch").click()
    expect(loc("#cResults")).to_contain_text("ID 537 (535)")
    loc("#cCustomCategory").fill("")
    loc("#cVectors").fill("10,1")
    loc("#cSave").click()
    expect(loc("#cStatus")).to_contain_text("Inserted IDs 541")
    expect(loc('#cEdit option[value="541"]')).to_have_count(1)
    expect(loc("#cQuerySource")).to_have_value("2")
    loc("#cRecord").check()
    loc("#cSearch").click()
    expect(loc("#cReplay canvas")).to_be_visible()
    expect(loc("#cResults")).to_contain_text("ID 2 (0)")
    loc("#cStart").fill("1")
    loc("#cGo").click()
    expect(loc("#cPrevious")).to_be_disabled()
    loc("#cEdit").select_option("2")
    loc("#cDelete").click()
    expect(loc("#cStatus")).to_contain_text("Deleted ID 2")
    expect(loc("#cQuerySource")).to_have_value("")
    loc("#cQuery").fill("2,1")
    loc("#cSearch").click()
    expect(loc("#cResults")).to_contain_text("ID 3 (1)")
    loc("#cRecord").uncheck()
    held = []
    def pause_build(route):
        held.append((route, route.fetch()))
    page.route(origin+base+"/indexes", pause_build, times=1)
    loc("#cMethod").select_option("kdtree")
    with page.expect_request(origin+base+"/indexes"):
        loc("#cBuild").click()
    expect(loc("#cBuildProgress")).to_be_visible()
    expect(loc("#cBuild")).to_be_disabled()
    loc("#cUseScan").click()
    loc("#cSearch").click()
    expect(loc("#cResults")).to_contain_text("ID 3 (1)")
    route, reply = held.pop()
    route.fulfill(response=reply)
    expect(loc("#cBuildProgress")).to_be_hidden()
    expect(loc("#cIndexes")).to_contain_text("KD-Tree")
    expect(loc("#cResults")).to_contain_text("ID 3 (1)")
    expect(loc("#cMethod")).to_have_value("bruteforce")
    loc("#cMethod").select_option("hnsw")
    loc("#cBuild").click()
    expect(loc("#cStatus")).to_contain_text("Ready")
    loc("#cSearch").click()
    expect(loc("#cExactScan")).to_be_visible()
    loc("#cCheckRecall").click()
    expect(loc("#cResults")).to_contain_text("Recall")
    loc("#cExactScan").click()
    expect(loc("#cResults")).to_contain_text("Exact")
    loc("#cK").fill("0")
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("Top K")
    expect(loc("#cResults")).to_be_empty()
    loc("#cK").fill("5")
    loc("#cStart").fill("530")
    loc("#cGo").click()
    expect(loc("#cPrevious")).to_be_enabled()
    page.set_viewport_size({"width":360,"height":740})
    for field in ("#cStart", "#cNext", "#cGo", "#cQuerySource", "#cFilter", "#cCustomCategory"):
        assert loc(field).bounding_box()["width"] >= 52, field
    assert loc("#collections").evaluate("d=>d.scrollWidth<=d.clientWidth")
    loc("#cSearch").click()
    expect(loc("#cResults")).to_be_in_viewport()
    page.screenshot(path=folder/"mobile-paged-search.png")
    # A malformed success must not leave plausible-looking neighbors on screen.
    def mismatched(route):
        response = route.fetch()
        body = response.json()
        body["results"][1] = body["results"][0]
        route.fulfill(response=response, json=body)
    page.route(origin+base+"/search", mismatched, times=1)
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("Results do not match")
    expect(loc("#cResults")).to_be_empty()
    # Confirmed insert, followed by a transient failure reading the new page.
    page.route(origin+base+"/vectors?startId=*", lambda route: route.fulfill(
        status=503, json={"error":"Temporarily unavailable"}), times=1)
    loc("#cVectors").fill("12,1")
    loc("#cSave").click()
    expect(loc("#cStatus")).to_contain_text("Inserted IDs 542")
    expect(loc("#cStatus")).to_contain_text("Refresh failed")
    expect(loc("#cWorkspace")).to_be_hidden()
    expect(loc("#cRetry")).to_be_hidden()
    loc("#refreshCollections").click()
    expect(loc("#cVersion")).to_contain_text("541 vectors")
    expect(loc("#cVectors")).to_have_value("")
    # Losing an excluded record must not silently retry a different query.
    loc("#cQuerySource").select_option("3")
    loc("#cExcludeId").select_option("4")
    state = page.request.get(origin+base+"/indexes").json()
    assert page.request.delete(origin+base+"/vectors/4", data={
        "instanceId":state["instanceId"],"revision":state["revision"]}).ok
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("no longer available")
    expect(loc("#cRetry")).to_be_hidden()
    expect(loc("#cExcludeId")).to_have_value("")
    loc("#closeCollections").click()
    print("PASS paged collections, category overflow, retained source and exclusion, mobile and recall")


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
    catalog=page.request.get(origin+"/collections").json()
    assert catalog["hnswDefaults"]==demo["hnswDefaults"]
    assert loc("#cMethod option").all_text_contents()==[catalog[k]["label"] for k in catalog["algorithms"]]
    assert loc("#cMethod option").evaluate_all("options => options.map(o => o.value)") == catalog["algorithms"]
    assert loc("#cWorker, #cCandidates, #cVamana, #cSearchList").count() == 0
    assert all(demo["demo"][k]["label"]==catalog[k]["label"] for k in demo["demo"]["algorithms"])
    create("demo2", 2)
    # A browser-restored choice outside the live catalog must disappear on refresh.
    loc("#cMethod").evaluate("s => s.add(new Option('Retired', 'obsolete', true, true))")
    click("refreshCollections")
    expect(loc("#cMethod option")).to_have_count(len(catalog["algorithms"]))
    expect(loc("#cMethod")).to_have_value(catalog["defaultAlgorithm"])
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
    expect(loc("#cReplay canvas")).to_have_attribute("data-view","3d")
    loc("#cReplay canvas").press("+")
    expect(loc("#cReplay .collection-camera")).to_contain_text("125%")
    loc("#cReplay").get_by_text("Switch to 2D").click()
    expect(loc("#cReplay canvas")).to_have_attribute("data-view","2d")
    expect(loc("#zoomValue")).to_have_text("100%")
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
    # Build another graph from a second client. Search and Compare must respect the displayed seed.
    choose("cMethod","hnsw")
    path=origin+"/collections/"+first
    live=page.request.get(path+"/indexes").json()
    original=next(b for b in live["indexes"] if b["type"]=="hnsw")
    alternative=page.request.post(path+"/indexes",data=dict(
        instanceId=live["instanceId"],revision=live["revision"],type="hnsw",metric="euclidean",
        M=original["M"],efConstruction=original["efConstruction"],seed=1)).json()
    assert alternative["state"]=="Ready"
    click("refreshCollections")
    expect(loc("#collections")).to_have_js_property("inert",False)
    choose("cMethod","hnsw")
    choose("cMetric","cosine")
    expect(loc("#cSeed")).to_have_value(str(catalog["defaultSeed"]))
    choose("cMetric","euclidean")
    expect(loc("#cSeed")).to_have_value("1")
    fill("cQuery","0, 0")
    loc("#cGraphOptions summary").click()
    fill("cSeed","0")
    for button in ("cSearch","cCompare"):
        click(button)
        expect(results).to_contain_text(original["buildId"])
        expect(results).not_to_contain_text(alternative["buildId"])
    fill("cSeed","2")
    click("cSearch")
    expect(status).to_contain_text("Build HNSW")
    click("cCompare")
    expect(loc("#cResults .missing")).to_contain_text("Build HNSW")
    expect(results).to_contain_text("ID 1 (1)")
    fill("cSeed","0")
    loc("#cGraphOptions summary").click()
    choose("cMethod","ivfflat")
    fill("cProbes","2")
    print("PASS catalog labels, matching HNSW builds, metric changes and partial comparison")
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
    assert page.evaluate("currentCollection.projection(currentCollection.records[0].vector)") == [0,0,0]
    loc("#cRecord").uncheck()
    page.route(f"**/collections/{first}/vectors?startId=*", lambda route: route.fulfill(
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
        expect(loc("#ragQuestion")).to_be_visible()
        loc("#docTitle").fill("same")
        loc("#docText").fill("A numeric test note.")
        expect(loc("#docMeter")).to_contain_text("4 words · 1 chunk")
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
        expect(loc("#docList .inline-action").first).to_be_visible()
        loc("#askInserted").click()
        expect(loc("#ragDocument")).to_have_values(["1"])
        expect(loc("#ragQuestion")).to_be_focused()
        expect(loc("#ragAnswer")).to_have_value("grounded")
        expect(loc("#ragRetrieval")).to_have_value("dense")
        loc("#ragAnswer").select_option("general")
        loc("#ragRetrieval").select_option("")
        loc("#ragQuestion").fill("What does the note say?")
        fail_once("/doc/ask")
        loc("#askBtn").click()
        expect(loc("#chatHistory")).to_contain_text("Provider unavailable")
        expect(loc("#ragQuestion")).to_have_value("What does the note say?")
        loc("#askBtn").click()
        expect(loc("#chatHistory")).to_contain_text("General answer")
        loc("#editQuestion").click()
        expect(loc("#ragQuestion")).to_have_value("What does the note say?")
        loc("#clearScope").click()
        expect(loc("#ragDocument")).to_have_values([""])
        loc(".tab").nth(1).click()
        loc("#docList .del").first.click()
        expect(loc("#docCountLabel")).to_have_text("0")
        expect(loc("#askInserted")).to_be_hidden()
        assert state() == initial and not errors, errors
        print("PASS failed requests retain inputs, real insert, ask and delete with local model double, unchanged demo and user doc record")
    except Exception:
        page.screenshot(path=folder / "overlay-failure.png")
        raise
    finally:
        page.context.close()


def run_sources(browser, port, folder, static=None, *, model=None):
    origin = f"http://127.0.0.1:{port}"
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    loc = page.locator

    def route_request(route):
        url = route.request.url
        if not url.startswith(origin + "/"):
            route.abort()
        elif static and url == origin + "/":
            route.fulfill(content_type="text/html; charset=utf-8",
                          body=static.replace("https://example.onrender.com", origin))
        else:
            route.continue_()

    page.route("**/*", route_request)
    label = "static" if static else "local"
    try:
        page.goto(origin)
        loc(".tab").nth(1).click()
        expect(loc("#docCountLabel")).to_have_text("0")
        texts = ["First passage", "  Second  passage\nwith é and <b>markup</b>  "]
        for count, text in enumerate(texts, 1):
            loc("#docTitle").fill("Same title")
            loc("#docCategory").fill("shared")
            loc("#docText").fill(text)
            loc("#insertDocBtn").click()
            expect(loc("#docCountLabel")).to_have_text(str(count))
        rows = page.evaluate("documents.slice().sort((a,b)=>a.id-b.id)")
        first, second = [row["id"] for row in rows]
        parents = [str(row["documentId"]) for row in rows]
        loc(".tab").nth(2).click()
        loc("#ragCategory").select_option("shared")
        loc("#ragQuestion").fill("Find this passage")
        loc("#ragDocument").select_option(parents)
        loc("#docSearchBtn").click()
        expect(loc(".ctx-chip")).to_have_count(2)
        expect(loc("#docSearchBtn")).to_be_enabled()
        loc("#ragDocument").select_option([])
        loc("#docSearchBtn").click()
        expect(loc("#chatHistory")).to_contain_text("No matching passages")
        expect(loc(".ctx-chip")).to_have_count(0)
        assert page.evaluate("Array.from(hitIds)") == []
        loc("#ragDocument").select_option(parents[1])
        loc("#docSearchBtn").click()
        expect(loc(".ctx-chip")).to_have_text(re.compile(f"#{second} Same title"))
        loc(".ctx-chip").click()
        expect(loc(".ctx-expand")).to_be_visible()
        expect(loc(".ctx-expand")).to_contain_text("Second passage")
        assert loc(".ctx-expand").text_content() == texts[1]
        assert page.evaluate("Array.from(hitIds)") == [f"chunk-{second}"]
        assert page.evaluate("pcaPoints.filter(p=>p.chunkId).length") == 2
        assert loc(".rag-actions").evaluate("row=>row.scrollWidth<=row.clientWidth")
        assert loc("#askBtn").evaluate("""button=>{
            const text=document.createRange();
            text.selectNodeContents(button);
            return text.getClientRects().length===1;
        }""")
        page.screenshot(path=folder / f"sources-{label}.png")
        loc("#askBtn").click()
        expect(loc(".chat-a-text")).to_have_text("General answer")
        loc(".ctx-chip").click()
        expect(loc(".ctx-expand")).to_be_visible()
        expect(loc(".ctx-expand")).to_contain_text("Second passage")
        assert loc(".ctx-expand").text_content() == texts[1]

        # A stale link must not fall through to the other title.
        headers = {"X-VectorDB-Session":page.evaluate("session")} if static else {}
        deleted = page.request.delete(f"{origin}/doc/delete/{second}", headers=headers, data={})
        assert deleted.ok and deleted.json()["ok"]
        loc(".ctx-chip").click()
        loc(".ctx-chip").click()
        expect(loc(".ctx-chip")).to_have_count(0)
        expect(loc("#docCountLabel")).to_have_text("1")
        assert page.evaluate("pcaPoints.filter(p=>p.chunkId).map(p=>p.chunkId)") == [first]
        assert page.evaluate("Array.from(hitIds)") == []
        loc("#ragQuestion").fill("Find this passage")
        loc("#docSearchBtn").click()
        expect(loc("#chatHistory")).to_contain_text("No matching passages")
        expect(loc(".ctx-chip")).to_have_count(0)
        loc("#ragDocument").select_option("")
        loc("#docSearchBtn").click()
        expect(loc(".ctx-chip")).to_have_text(re.compile(f"#{first} Same title"))

        if static:
            # A different hosted workspace can legitimately assign the same chunk ID.
            other = {"X-VectorDB-Session": page.evaluate("crypto.randomUUID().replaceAll('-', '')")}
            separate = page.request.post(origin+"/doc/insert", headers=other,
                                         data={"title":"Same title","text":"Foreign text"}).json()
            assert separate["ids"] == [first]
            version = page.evaluate("docVersion")
            foreign = page.request.get(f"{origin}/doc/source/{first}", headers=other, params=version)
            assert foreign.status == 409 and "Foreign text" not in foreign.text()

        # Finish the read, delete on another connection, then deliver the old bytes.
        def delete_before_delivery(route):
            response = route.fetch()
            assert response.ok and response.json()["text"] == texts[0]
            deleted = page.request.delete(f"{origin}/doc/delete/{first}", headers=headers, data={})
            assert deleted.ok and deleted.json()["ok"]
            route.fulfill(response=response)

        page.route(origin+"/doc/source/**", delete_before_delivery, times=1)
        loc(".ctx-chip").click()
        expect(loc(".ctx-chip")).to_have_count(0)
        expect(loc("#docCountLabel")).to_have_text("0")
        assert page.evaluate("pcaPoints.every(p=>!p.chunkId)")
        assert not errors, errors
        print("PASS", label, "multi-select, empty selection, same-title sources, stale link, delayed source and plot removal")
        if model:
            run_hybrid(page, origin, folder, label, model)
            assert not errors, errors
    except Exception:
        page.screenshot(path=folder / f"sources-{label}-failure.png")
        raise
    finally:
        page.context.close()
