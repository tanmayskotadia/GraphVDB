"""Phase 01 browser regression tests for the real local and static demo pages."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

from phase00 import ROOT, build, vector_server
from rag_api import fixture_server
from collection_browser import paged_collections, run_collections, run_overlay, run_sources
from trace_browser import run_replay
from filter_browser import demo_filters, collection_filters
from snapshot_browser import run_snapshots
from ivfpq_browser import run_pq
from context_browser import run_context
from grounded_browser import run_grounded
from keyword_browser import run_keywords


def static_build(folder):
    # Use the production build script without overwriting the user's dist/.
    env = dict(os.environ, BACKEND_URL="https://example.onrender.com")
    subprocess.run(["node", ROOT / "deploy/vercel/build.mjs"], cwd=folder, env=env, check=True)
    html = (folder / "dist/index.html").read_text("utf-8")
    assert html.count(env["BACKEND_URL"]) == 1
    return html


def check_projection(page, folder, label):
    loc = page.locator
    plot = loc("#scatter")
    expect(plot).to_have_attribute("data-view", "3d")
    expect(loc("#plotVariance")).to_contain_text("variance")
    page.wait_for_function("screenPoints.length === 20 && !repaintPending")
    assert page.evaluate("new Set(pcaPoints.map(p=>p.z)).size>2")
    initial = page.evaluate("JSON.stringify(camera)")
    positions = "screenPoints.map(p=>[p.item.id,p.cx,p.cy])"
    before = page.evaluate(positions)
    page.screenshot(path=folder / f"{label}-3d.png")
    plot.hover()
    page.mouse.down()
    box = plot.bounding_box()
    page.mouse.move(box["x"]+box["width"]*.7,box["y"]+box["height"]*.3,steps=5)
    page.mouse.up()
    page.wait_for_function("!repaintPending")
    assert page.evaluate(positions) != before
    expect(loc("#latency")).to_be_hidden()
    plot.press("Shift+ArrowRight")
    assert page.evaluate("camera.panX > 0")
    loc("#zoomIn").click()
    expect(loc("#zoomValue")).to_have_text("125%")
    plot.press("0")
    assert page.evaluate("JSON.stringify(camera)") == initial
    loc("#view2d").click()
    expect(loc("#cameraTools")).to_be_hidden()
    expect(plot).to_have_attribute("data-view","2d")
    loc("#view3d").click()
    loc("#legend button").nth(2).click()
    expect(loc("#focusPoint option")).to_have_count(5)
    page.wait_for_function("screenPoints.length===5 && !repaintPending")
    loc("#focusPoint").select_option("12")
    loc("#focusSearch").click()
    expect(loc("#sourceId")).to_have_value("12")
    expect(loc("#excludeId")).to_have_value("12")
    expect(loc("#queryKey")).to_be_visible()
    loc("#queryKey").click()
    expect(loc("#focusName")).to_contain_text("Matches")
    loc("#showAll").click()
    page.wait_for_function("screenPoints.length===20 && !repaintPending")
    plot.press("ArrowRight")
    page.wait_for_function("!repaintPending")
    x,y = page.evaluate("screenPoints.filter(p=>p.item.id===19).map(p=>[p.cx,p.cy])[0]")
    plot.hover(position={"x":x,"y":y})
    expect(loc("#plotDetails")).to_contain_text("PC3")
    plot.click(position={"x":x,"y":y})
    expect(loc("#sourceId")).to_have_value("19")
    expect(loc("#excludeId")).to_have_value("19")
    expect(loc("#queryKey")).to_be_visible()
    print("PASS",label,"3D drag, pan, zoom, reset, 2D, focus, match inspection and picking")


def run_page(browser, port, folder, static=None):
    label = "static" if static else "local"
    origin = f"http://127.0.0.1:{port}"
    print(f"\nTesting {label} at {origin}")
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(6000)
    errors, queries, held = [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    first_status = True
    delay = False

    def handle(route):
        nonlocal first_status, delay
        request = route.request
        path = urlsplit(request.url).path
        if not request.url.startswith(origin + "/"):
            route.abort()  # No external fonts or hosted provider traffic.
            return
        if path == "/" and static:
            html = static.replace("https://example.onrender.com", origin)
            route.fulfill(content_type="text/html; charset=utf-8", body=html)
        elif path == "/status":
            if first_status:
                first_status = False
                route.fulfill(status=503, body="Unavailable")
            else:
                route.fulfill(json={"ollamaAvailable": False})
        elif path in ("/search", "/benchmark"):
            params = parse_qs(urlsplit(request.url).query)
            response = route.fetch()
            body = response.json()
            session = "x-vectordb-session" in request.headers
            queries.append((params, body, session))
            rows = body.get("methods", [body])
            ids = [[hit["id"] for hit in row.get("results", [])] for row in rows]
            print(path, response.status, "session", session, params, body.get("error", ids))
            if delay:
                delay = False
                held.append((route, response))
            else:
                route.fulfill(response=response)
        else:
            route.continue_()

    page.route("**/*", handle)
    loc = page.locator
    message = loc("#queryMessage")
    search = page.get_by_role("button", name=re.compile("SEARCH$"))
    compare = page.get_by_role("button", name=re.compile("COMPARE ALL"))
    ranks = loc("#results .rrank")
    bars = loc("#benchBars .neighbors")
    stats = loc("#statsLabel")

    def choose(field, value):
        loc("#" + field).select_option(value)

    def slider(k):
        control = loc("#kSlider")
        steps = k - int(control.input_value())
        for _ in range(abs(steps)):
            control.press("ArrowLeft" if steps < 0 else "ArrowRight")
        expect(control).to_have_value(str(k))

    def submit(button, count):
        with page.expect_response(lambda r: urlsplit(r.url).path in ("/search", "/benchmark")):
            button.click()
        expect(message).to_be_empty()
        expect(ranks).to_have_count(count)
        params, data, session = queries[-1]
        assert session == bool(static)
        assert data["k"] == count and params["metric"] == [data["metric"]]
        assert params["revision"] == [str(data["revision"])]
        assert params["instanceId"] == [data["instanceId"]]
        rows = data.get("methods", [data])
        for i, row in enumerate(rows):
            if row["algo"] == "ivfflat" and not row["exact"]:
                assert len(row["results"]) == min(count,row["ivfflat"]["candidatesEvaluated"])
            else:
                assert len(row["results"]) == count
            for rank, hit in enumerate(row["results"], 1):
                if button is compare:
                    expect(bars.nth(i)).to_contain_text(f"#{rank} ID {hit['id']} ·")
                if row["algo"] == loc(".algo-btn.on").get_attribute("data-algo"):
                    expect(ranks.nth(rank - 1)).to_contain_text(f"ID {hit['id']}")
        return data

    try:
        page.goto(origin)
        expect(page).to_have_title("VectorDB")
        expect(loc("header h1")).to_have_text("VectorDB")
        expect(loc(".repo-link")).to_have_attribute("href", "https://github.com/tanmayskotadia/VectorDB")
        if static:
            assert page.evaluate("sessionStorage.getItem('vectordb') === session")
        expect(stats).to_contain_text("20 vectors · 16 dims · rev 20")
        badge = loc("#ollamaBadge")
        expect(badge).to_have_text("RETRY CONNECTION")
        badge.click()
        expect(badge).to_contain_text("✗")
        slider(3)
        loc("#qInput").fill("binary tree")
        first = submit(search, 3)
        second = submit(search, 3)
        comparison = submit(compare, 3)
        assert first["results"] == second["results"] == comparison["methods"][2]["results"]
        common = [{k: v for k, v in q.items() if k not in ("algo","nlist","nprobe")} for q, _, _ in queries]
        assert len(common) == 3 and common[0] == common[1] == common[2]
        assert len(comparison["methods"]) == 4
        for index in (0, 3, 2):
            row = comparison["methods"][index]
            loc("#benchBars .inspect").nth(index).click()
            expect(loc(".algo-btn.on")).to_have_attribute("data-algo", row["algo"])
            expect(loc("#exactScan")).to_have_js_property("hidden", row["exact"])
            if row.get("recall") is not None:
                expect(loc("#coverage")).to_contain_text("Recall")
            expect(ranks).to_have_count(len(row["results"]))
            assert [int(text.split("ID ")[1]) for text in ranks.all_inner_texts()] == [r["id"] for r in row["results"]]
            loc("#backToComparison").click()
            expect(loc("#benchBars .inspect").nth(index)).to_be_focused()
        assert len(queries) == 3, "Inspecting a captured comparison sent another query"
        ivf = comparison["methods"][3]
        assert ivf["algo"] == "ivfflat" and not ivf["exact"]
        assert ivf["ivfflat"]["nlist"] == 4 and ivf["ivfflat"]["nprobe"] == 1
        expect(loc("#ivfResult")).to_contain_text("Lists scanned")
        loc('[data-algo="ivfflat"]').click()
        expect(loc("#metric option[value=manhattan]")).to_be_disabled()
        loc("#nprobe").fill("4")
        exhaustive=submit(search,3)
        assert exhaustive["buildId"] == ivf["buildId"] and exhaustive["exact"]
        assert exhaustive["results"] == comparison["methods"][0]["results"]
        all_four=submit(compare,3)
        assert all_four["methods"][3]["results"] == exhaustive["results"]
        expect(loc("#benchBars")).to_contain_text("Missed IDs")
        loc("#ivfResult summary").click()
        expect(loc("#ivfResult")).to_contain_text("List 0")
        page.screenshot(path=folder / f"{label}-ivf.png")
        loc("#nlist").fill("3")
        search.click()
        expect(message).to_contain_text("nprobe")
        expect(loc("#benchBars .bfill")).to_have_count(0)
        loc('[data-algo="bruteforce"]').click()
        expect(loc("#ivfSettings")).to_be_hidden()
        compare.click()
        expect(message).to_contain_text("nprobe")
        expect(loc("#nprobe")).to_be_visible()
        loc('[data-algo="ivfflat"]').click()
        loc("#nprobe").fill("3")
        changed = submit(search,3)
        assert changed["buildId"] != exhaustive["buildId"]
        assert changed["results"] == exhaustive["results"]
        assert submit(compare,3)["methods"][3]["buildId"] == changed["buildId"]
        print("PASS R1 four methods, lists, probes, errors and centers", label)
        vector = loc("#queryVector").inner_text()
        slider(2)
        expect(loc("#benchSummary")).to_contain_text("k=2")
        expect(ranks).to_have_count(2)
        expect(loc("#queryVector")).to_have_text(vector)
        assert queries[-1][0]["v"] == common[0]["v"]
        print("PASS Q1 identical request and IDs, k=3 to k=2")

        expect(loc("#benchBars .blabel")).to_have_count(4)
        expect(loc("#benchBars")).to_contain_text("KD-Tree · Exact · Full traversal")
        loc('[data-algo="kdtree"]').click()
        tree = submit(search, 2)
        assert tree["exact"] and tree["fullTraversal"]
        expect(loc("#latSub")).to_contain_text("KD-Tree · Exact · Full traversal")
        submit(compare, 2)
        expect(loc("#benchBars")).to_contain_text("KD-Tree · Exact · Full traversal")
        page.screenshot(path=folder / f"{label}-cosine.png")

        choose("queryMode", "stored")
        choose("metric", "euclidean")
        loc('[data-algo="bruteforce"]').click()
        search.click()
        expect(message).to_have_text("Choose a stored vector.")
        choose("sourceId", "1")
        expect(loc("#eligibility")).to_have_text("ID 1 is eligible.")
        included = submit(search, 2)
        assert included["algo"] == "bruteforce"
        assert included["results"][0]["id"] == 1 and included["results"][0]["distance"] == 0
        choose("excludeId", "1")
        expect(loc("#eligibility")).to_have_text("ID 1 is excluded.")
        loc('[data-algo="kdtree"]').click()
        excluded = submit(search, 2)
        assert excluded["algo"] == "kdtree"
        comparison = submit(compare, 2)
        assert excluded["results"] == comparison["methods"][1]["results"]
        expect(loc("#latSub")).to_contain_text("KD-Tree · Exact · euclidean")
        expect(loc("#benchBars")).not_to_contain_text("Full traversal")
        print("PASS KD-Tree reports full traversal only for cosine")
        assert all(r["id"] != 1 for m in comparison["methods"] for r in m["results"])
        page.screenshot(path=folder / f"{label}-excluded.png")
        print("PASS Q2 stored source, zero distance, exclusion and all four methods")

        choose("excludeId", "")
        choose("queryMode", "numeric")
        coords = loc("#coordinates")
        coords.fill("1,2")
        search.click()
        expect(message).to_contain_text("16 finite numbers")
        expect(coords).to_have_value("1,2")
        coords.fill("1" + ",0" * 15)
        assert submit(search, 2)["vector"] == [1] + [0] * 15
        print("PASS numeric rejection, retained input and retry")

        choose("queryMode", "keyword")
        choose("metric", "manhattan")
        expect(loc('[data-algo="ivfflat"]')).to_be_disabled()
        expect(loc("#ivfHint")).to_contain_text("Euclidean")
        loc('[data-algo="hnsw"]').click()
        delay = True
        with page.expect_request("**/search?*"):
            search.click()
        expect(message).to_have_text("Searching…")
        loc("#qInput").fill("sushi")
        newer = submit(search, 2)
        assert held and newer["results"] != held[0][1].json()["results"]
        latest = ranks.all_inner_texts(), loc("#queryVector").inner_text()
        route, response = held.pop()
        with page.expect_event("requestfinished", predicate=lambda r: r.url == route.request.url):
            route.fulfill(response=response)
        # Let body parsing and rendering complete before checking the visible cards.
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        assert latest == (ranks.all_inner_texts(), loc("#queryVector").inner_text())
        print("Q3 after releasing delayed response", ascii(latest))
        submit(compare, 2)
        expect(bars).to_have_count(3)
        loc("#addMeta").fill("Phase 01 temporary fixture")
        page.get_by_role("button", name="+ INSERT", exact=True).click()
        expect(stats).to_contain_text("21 vectors · 16 dims · rev 21")
        expect(message).to_contain_text("Dataset changed")
        expect(bars).to_have_count(0)
        expect(ranks).to_have_count(0)
        print("PASS Q3 reversed replies and comparison invalidation")

        choose("queryMode", "stored")
        choose("metric", "euclidean")
        choose("sourceId", "21")
        loc('[data-algo="bruteforce"]').click()
        assert submit(search, 2)["results"][0]["id"] == 21
        added=submit(compare,2)
        assert len(added["methods"])==4 and added["methods"][3]["results"]==added["methods"][0]["results"]
        assert added["revision"]==21
        loc("#results .del").first.click()
        expect(stats).to_contain_text("20 vectors · 16 dims · rev 22")
        expect(loc("#sourceId")).to_have_value("21")
        expect(loc("#eligibility")).to_have_text("ID 21 is unavailable.")
        search.click()
        expect(message).to_contain_text("Source ID not found")
        expect(ranks).to_have_count(0)
        page.reload()
        expect(stats).to_contain_text("20 vectors · 16 dims · rev 22")
        choose("queryMode", "stored")
        expect(loc('#sourceId option[value="21"]')).to_have_count(0)
        choose("sourceId", "1")
        slider(3)
        after=submit(compare,3)
        assert len(after["methods"])==4 and after["revision"]==22
        assert all(h["id"]!=21 for m in after["methods"] for h in m["results"])
        assert after["methods"][3]["buildId"] != added["methods"][3]["buildId"]
        slider(5)
        expect(loc("#benchSummary")).to_contain_text("k=5")
        current = submit(search, 5)
        assert current["revision"] == 22
        print("PASS deleted source, explicit error, refresh and retry", label)

        loc("#graphSettings summary").click()
        graph = current["hnsw"]
        for field in ("M", "efConstruction", "efSearch"):
            expect(loc("#" + field)).to_have_value(str(graph[field]))
        for breadth in (10, 25, 50, 100):
            loc("#efSearch").fill(str(breadth))
            changed = submit(search, 5)["hnsw"]
            assert changed["buildId"] == graph["buildId"]
            assert changed["effectiveEfSearch"] == breadth
            expect(loc("#latSub")).to_contain_text(f"efSearch {breadth}")
        choose("metric", "manhattan")
        expect(loc("#graphStatus")).to_be_empty()
        matched = submit(search, 5)["hnsw"]
        assert matched["metric"] == "manhattan" and matched["buildId"] != graph["buildId"]
        loc("#M").fill("1")
        search.click()
        expect(message).to_contain_text("whole number")
        loc("#M").fill("8")
        rebuilt = submit(search, 5)["hnsw"]
        assert rebuilt["M"] == 8 and rebuilt["buildId"] != matched["buildId"]
        loc("#efConstruction").fill("60")
        loc("#efSearch").fill("1")
        choose("excludeId", "1")
        tuned = submit(compare, 5)["methods"][-1]["hnsw"]
        assert tuned["buildId"] != rebuilt["buildId"] and tuned["effectiveEfSearch"] == 6
        assert tuned["efConstruction"] == 60
        expect(loc("#benchBars")).to_contain_text("efSearch 6")
        expect(loc("#graphStatus")).to_contain_text(tuned["buildId"])
        expect(loc("#diagnostics")).to_contain_text(tuned["diagnostics"]["stopReason"])
        loc("#graphStatus").scroll_into_view_if_needed()
        page.screenshot(path=folder / f"{label}-graph.png")
        print("PASS H1 graph controls, reuse, metric, construction, exclusion and diagnostics", label)
        run_replay(page, origin, folder, label)
        page.reload()
        check_projection(page,folder,label)
        page.reload()
        expect(stats).to_contain_text("20 vectors")
        demo_filters(page,folder,label)

        if static:
            expect(loc("#openCollections")).to_be_hidden()
            expect(loc("#openSnapshot")).to_be_hidden()
            expect(loc("#saveSnapshot")).to_be_hidden()
        else:
            run_collections(page, origin, folder)
            collection_filters(page,origin,folder)
            run_pq(page,origin,folder)
            # Only seed the disposable local server. Hosted workspaces have a quota.
            snapshot = page.request.get(origin + "/items?versioned=1").json()
            limit = snapshot["hnswDefaults"]["autoBuildLimit"]
            for i in range(len(snapshot["items"]), limit + 2):
                added = page.request.post(origin + "/insert",
                    data={"metadata": f"local {i}", "embedding": [i, 1] + [0]*14})
                assert added.ok and "id" in added.json()
            page.reload()
            expect(stats).to_contain_text(f"{limit + 2} vectors")
            choose("queryMode", "stored")
            choose("sourceId", "1")
            search.click()
            expect(message).to_contain_text("Brute Force")
            built = submit(loc("#buildGraph"), 5)["hnsw"]
            assert submit(search, 5)["hnsw"]["buildId"] == built["buildId"]
            loc("#results .del").last.click()
            expect(stats).to_contain_text(f"{limit + 1} vectors")
            compare.click()
            expect(loc("#buildGraph")).to_be_visible()
            expect(bars).to_have_count(2)
            expect(loc("#benchBars .bfill")).to_have_count(2)
            expect(loc("#benchBars")).to_contain_text("HNSW")
            assert "hnswUs" not in queries[-1][1] and "ivfflatUs" not in queries[-1][1]
            loc('[data-algo="bruteforce"]').click()
            assert submit(search, 5)["exact"]
            expect(loc("#buildGraph")).to_be_hidden()
            print("PASS large local explicit build, stale graph and exact alternative")
        assert not errors, errors
    except Exception:
        page.screenshot(path=folder / f"{label}-failure.png")
        raise
    finally:
        (folder / f"{label}-queries.json").write_text(json.dumps(queries, indent=2), "utf-8")
        page.context.close()


def touch_plot(page):
    plot = page.locator("#scatter")
    expect(plot).to_have_css("touch-action", "none")
    rect = plot.bounding_box()
    x, y = (rect[pos] + rect[size]/2 for pos, size in (("x", "width"), ("y", "height")))
    session = page.context.new_cdp_session(page)

    def touch(event, *offsets):
        session.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": [
            {"id": i, "x": x+dx, "y": y+dy} for i, (dx, dy) in enumerate(offsets)
        ]})

    try:
        top = page.evaluate("scrollY")
        touch("touchStart", (0, -45))
        touch("touchMove", (0, 0))
        touch("touchMove", (0, 45))
        touch("touchEnd")
        page.wait_for_function("camera.pitch > homeCamera.pitch + 0.4")
        assert page.evaluate("scrollY") == top
        touch("touchStart", (-30, 0), (30, 0))
        touch("touchMove", (-60, 0), (60, 0))
        touch("touchEnd")
        expect(page.locator("#zoomValue")).to_have_text("200%")
        page.locator("#resetView").tap()
        expect(page.locator("#zoomValue")).to_have_text("100%")
        page.locator("#view2d").tap()
        expect(plot).to_have_css("touch-action", "pan-y")
        page.locator("#view3d").tap()
        print("PASS mobile vertical rotation, pinch zoom, reset and 2D page scrolling")
    finally:
        session.detach()


def responsive_demo(browser, port, folder):
    page = browser.new_page(viewport={"width": 1024, "height": 720}, has_touch=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    origin = f"http://127.0.0.1:{port}"
    loc = page.locator
    try:
        page.route("**/status", lambda r: r.fulfill(json={"ollamaAvailable": False}))
        page.route("**/items?versioned=1", lambda r: r.abort(), times=1)
        page.goto(origin)
        expect(loc("#refreshDemo")).to_be_visible()
        loc("#refreshDemo").click()
        expect(loc("#statsLabel")).to_contain_text("20 vectors")
        expect(loc("body")).to_have_css("background-color", "rgb(0, 0, 0)")
        expect(loc('#queryActions .btn-s').first).to_be_in_viewport(ratio=1)
        page.set_viewport_size({"width": 360, "height": 740})
        loc("#jumpToPlot").click()
        expect(loc("#scatter")).to_be_in_viewport()
        touch_plot(page)
        loc("#examples button").first.click()
        expect(loc("#latency")).to_be_in_viewport()
        expect(loc("#results .rcard")).to_have_count(5)
        expect(loc("#queryKey")).to_be_visible()
        loc("#showPlot").click()
        expect(loc("#scatter")).to_be_in_viewport()
        loc("#showResults").click()
        expect(loc("#latency")).to_be_in_viewport()
        first = loc("#results .rrank").first.inner_text().split("ID ")[1]
        loc("#results .inline-action").first.click()
        expect(loc("#sourceId")).to_have_value(first)
        expect(loc("#excludeId")).to_have_value(first)
        expect(loc("#results .rcard")).to_have_count(5)
        assert first not in [text.split("ID ")[1] for text in loc("#results .rrank").all_inner_texts()]
        loc("#returnToSearch").click()
        expect(loc("#sourceId")).to_be_in_viewport()
        loc("#queryMode").select_option("keyword")
        expect(loc("#qInput")).to_be_in_viewport()
        loc("#searchTab").press("ArrowRight")
        expect(loc("#docTitle")).to_be_in_viewport()
        expect(loc("#scatter")).to_be_hidden()
        loc("#docsTab").press("End")
        expect(loc("#ragTab")).to_be_focused()
        expect(loc("#ragQuestion")).to_be_in_viewport()
        loc("#ragTab").press("Home")
        expect(loc("#scatter")).to_be_visible()
        expect(loc("#qInput")).to_be_in_viewport()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        page.screenshot(path=folder / "mobile-search.png", full_page=True)
        print("PASS initial offline retry, laptop actions, mobile tabs, search and keyboard navigation")
    finally:
        page.context.close()


def alternate_demo(browser, server, folder):
    # Use a different vocabulary, width, vector count and dimensions with the same page.
    config = {
        "encoder":{"baseline":0.1, "floor":0, "weights":[0.6, 0.2], "groups":[
            {"id":"north","label":"Northern","keywords":["snow"]},
            {"id":"south","label":"Southern","keywords":["sun"]}]},
        "items":[{"metadata":"ice","category":"north","embedding":[0.6,0.2,0.1,0.1]},
                 {"metadata":"coast","category":"south","embedding":[0.1,0.1,0.6,0.2]}]
    }
    path = folder / "alternate.json"
    path.write_text(json.dumps(config),encoding="utf8")
    with vector_server(server,demo_file=path) as port:
        origin=f"http://127.0.0.1:{port}"
        page=browser.new_page(viewport={"width":1440,"height":960})
        page.set_default_timeout(6000)
        errors=[]
        page.on("pageerror", lambda e: errors.append(str(e)))
        def route_request(route):
            if not route.request.url.startswith(origin+"/"):
                route.abort()
            elif urlsplit(route.request.url).path=="/status":
                route.fulfill(json={"ollamaAvailable":False,"provider":"Fixture"})
            else:
                route.continue_()
        page.route("**/*",route_request)
        loc=page.locator
        try:
            page.goto(origin)
            expect(loc("#statsLabel")).to_contain_text("2 vectors · 4 dims")
            defaults=page.request.get(origin+"/items?versioned=1").json()["demo"]["ivfflat"]
            implicit=page.request.get(origin+"/search?sourceId=1&algo=ivfflat")
            assert implicit.ok and implicit.json()["ivfflat"]["nlist"] == defaults["nlist"] == 2
            assert page.request.get(origin+"/search?sourceId=1&algo=ivfflat&nlist=4").status == 400
            expect(loc("#nlist")).to_have_value(str(defaults["nlist"]))
            expect(loc("#ollamaBadge")).to_contain_text("FIXTURE")
            expect(loc("#legend")).to_contain_text("Northern")
            expect(loc("#addCat option")).to_have_count(2)
            assert loc("#categoryFilter option").all_text_contents()==["All categories","north","south"]
            expect(loc("#numericMode")).to_have_text("4 coordinates")
            expect(loc("#kSlider")).to_have_attribute("max","100")
            loc("#qInput").fill("snow")
            page.get_by_role("button",name=re.compile("SEARCH$")).click()
            expect(loc("#queryVector")).to_have_text("0.6, 0.2, 0.1, 0.1")
            expect(loc("#results .rrank").first).to_contain_text("ID 1")
            loc("#queryMode").select_option("numeric")
            loc("#coordinates").fill("0.1, 0.1, 0.6, 0.2")
            page.get_by_role("button",name=re.compile("COMPARE ALL")).click()
            expect(loc("#benchBars .neighbors")).to_have_count(4)
            expect(loc("#results .rrank").first).to_contain_text("ID 2")
            loc("#addMeta").fill("sun")
            loc("#addCat").select_option("south")
            page.get_by_role("button",name="+ INSERT",exact=True).click()
            expect(loc("#statsLabel")).to_contain_text("3 vectors · 4 dims")
            added = next(x for x in page.request.get(origin+"/items").json() if x["id"]==3)
            assert added["embedding"]==[0.1,0.1,0.6,0.2] and not errors,errors
            page.screenshot(path=folder / "alternate.png")
            print("PASS alternate 4D demo, vocabulary, categories, settings, model status, search, compare and insert")
        finally:
            page.context.close()


def five_group_demo(browser, server, folder):
    words = ["alpine", "river", "forest", "valley", "island"]
    groups = [dict(id=w, label=w.title(), keywords=[w]) for w in words]
    items = [dict(metadata=w, category=w,
                  embedding=[0.1] * (2*i) + [0.6, 0.2] + [0.1] * (2*(len(words)-i-1)))
             for i, w in enumerate(words)]
    path = folder / "five-groups.json"
    path.write_text(json.dumps(dict(
        encoder=dict(baseline=0.1, floor=0, weights=[0.6, 0.2], groups=groups),
        items=items)), encoding="utf8")
    with vector_server(server, demo_file=path) as port:
        page = browser.new_page(viewport={"width": 360, "height": 740})
        origin = f"http://127.0.0.1:{port}"
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin+"/") else r.abort())
        page.route(origin+"/status", lambda r: r.fulfill(json={"ollamaAvailable": False, "provider": "Fixture"}))
        loc = page.locator
        try:
            page.goto(origin)
            expect(loc("#statsLabel")).to_contain_text("5 vectors · 10 dims")
            expect(loc("#addCat option")).to_have_count(len(words))
            expect(loc("#legend")).to_contain_text("Island")
            expect(loc("#numericMode")).to_have_text("10 coordinates")
            loc("#qInput").fill("unmatched")
            expect(loc("#keywordHint")).to_contain_text("baseline")
            loc("#qInput").fill(words[-1])
            expect(loc("#keywordHint")).to_be_hidden()
            page.get_by_role("button", name=re.compile("SEARCH$")).click()
            expect(loc("#results .rrank").first).to_contain_text("ID 5")
            expect(loc("#queryVector")).to_have_text(", ".join(map(str,items[-1]["embedding"])))
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            print("PASS five groups, 10D encoding, unknown words and fifth-category mobile search")
        finally:
            page.context.close()


def check_paging(browser, server, folder):
    with vector_server(server, snapshot_dir=folder/"paged-snapshots") as port:
        origin = f"http://127.0.0.1:{port}"
        page = browser.new_page()
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin+"/") else r.abort())
        page.route(origin+"/status", lambda r: r.fulfill(json={"ollamaAvailable":False}))
        try:
            page.goto(origin)
            paged_collections(page, origin, folder)
            assert not errors, errors
        finally:
            page.context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Installed Chromium channel, e.g. chrome or msedge")
    args = parser.parse_args()
    evidence = ROOT / "build/evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="phase01-browser-", dir=evidence))
    print("Evidence in", folder)
    html = static_build(folder)
    server = build(folder, "vectordb", "backend/main.cpp", server=True)
    fixture = build(folder, "rag_server", "tests/rag_server.cpp", server=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel=args.channel)
        print("Chromium", browser.version)
        try:
            with vector_server(server) as port:
                responsive_demo(browser, port, folder)
                run_page(browser, port, folder)
            alternate_demo(browser,server,folder)
            five_group_demo(browser,server,folder)
            check_paging(browser,server,folder)
            run_snapshots(browser,server,folder)
            with fixture_server(fixture, True) as (port, model):
                run_page(browser, port, folder, html)
                assert not model.calls, "Unexpected provider request"
                run_sources(browser, port, folder, html, model=model)
            with fixture_server(fixture, False) as (port, model):
                run_overlay(browser, port, folder)
                run_sources(browser, port, folder, model=model)
            run_context(browser, fixture, folder, html)
            run_context(browser, fixture, folder)
            run_grounded(browser, fixture, folder, html)
            run_grounded(browser, fixture, folder)
            run_keywords(browser, fixture, folder, html)
            run_keywords(browser, fixture, folder)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
