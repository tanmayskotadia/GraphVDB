"""Use real server traces on both local and built static pages."""
import re
from playwright.sync_api import expect


def playback(panel):
    status = panel.get_by_role("status")
    events = panel.get_by_role("list")
    expect(status).to_have_text(re.compile("^1 /"))
    expect(events).to_have_attribute("tabindex", "0")
    events.press("ArrowRight")
    expect(status).to_have_text(re.compile("^2 /"))
    state = status.inner_text()
    panel.get_by_text("Back", exact=True).click()
    expect(status).to_have_text(re.compile("^1 /"))
    panel.get_by_text("Step", exact=True).click()
    expect(status).to_have_text(state)
    # A single-record scan already reached its stop event on the second step.
    if panel.locator("li").count() == 2:
        expect(panel.get_by_text("Finish", exact=True)).to_be_disabled()
        panel.get_by_text("Back", exact=True).click()
        expect(status).to_have_text(re.compile("^1 /"))
    panel.get_by_text("Finish", exact=True).click()
    expect(status).to_contain_text("Final IDs")
    expect(panel.locator("li:last-child")).to_have_attribute("aria-current","step")
    return status.inner_text()


def run_replay(page, origin, folder, label):
    loc = page.locator
    page.reload()
    loc("#queryMode").select_option("stored")
    loc("#sourceId").select_option("1")
    loc("#metric").select_option("euclidean")
    loc("#record").check()
    search = loc('button[onclick="runSearch()"]')
    panel = loc("#replay")
    for method in ("bruteforce","kdtree","hnsw","ivfflat"):
        loc(f'#algorithms [data-algo="{method}"]').click()
        expect(panel).to_be_hidden()
        with page.expect_response("**/search?*") as result:
            search.click()
        row = result.value.json()
        expect(panel.locator("li")).to_have_count(len(row["trace"]["events"]))
        final = playback(panel)
        assert "Final IDs "+", ".join(str(hit["id"]) for hit in row["results"]) in final
        assert page.evaluate("['x','y','z'].every(axis=>queryPt[axis]===pcaPoints[0][axis])")
        if method == "ivfflat":
            assert "Skipped" in final
            for miss in row["trace"].get("misses", []):
                expect(panel).to_contain_text(f"Missed ID {miss['id']} in list {miss['list']}")
        if method == "hnsw":
            assert "Visited" in final and "Queued" in final
        page.screenshot(path=folder / f"{label}-{method}-replay.png")
    position = "screenPoints.filter(p=>p.item.id===1).map(p=>[p.cx,p.cy,p.depth])"
    page.wait_for_function("!repaintPending")
    before = page.evaluate(position)
    loc("#kSlider").press("ArrowRight")
    expect(panel.get_by_role("status")).to_have_text(re.compile("^1 /"))
    page.wait_for_function("!repaintPending")
    assert before == page.evaluate(position)
    loc('button[onclick="runBenchmark()"]').click()
    expect(panel).to_be_hidden()
    expect(loc("#benchBars .brow")).to_have_count(4)
    loc("#queryMode").select_option("keyword")
    loc("#qInput").fill("binary tree")

    # Use the real one-event option without lowering the application default.
    page.route("**/search?*", lambda route: route.fallback(url=route.request.url+"&traceLimit=1"), times=1)
    search.click()
    expect(panel).to_contain_text("Recording truncated at 1")
    expect(panel.locator("li")).to_have_count(1)
    expect(panel).to_contain_text("Final IDs")
    loc("#qInput").fill("new query")
    expect(panel).to_be_hidden()
    search.click()
    expect(panel).to_be_visible()
    expect(panel).not_to_contain_text("truncated")
    loc("#nprobe").fill("2")
    expect(panel).to_be_hidden()
    # Delay the playback validation itself until a different query has rendered.
    held = []
    page.route("**/stats", lambda route: held.append((route, route.fetch())), times=1)
    with page.expect_request("**/stats"):
        search.click()
    loc("#qInput").fill("sushi")
    search.click()
    expect(panel).to_be_visible()
    latest = panel.inner_text(), loc("#queryVector").inner_text()
    route, response = held.pop()
    with page.expect_event("requestfinished", predicate=lambda r: r.url == route.request.url):
        route.fulfill(response=response)
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert latest == (panel.inner_text(), loc("#queryVector").inner_text())
    if label == "local":
        loc("#nprobe").fill("1")
        search.click()
        expect(panel).to_be_visible()
        headers = {"Connection": "close"}
        changed = page.request.get(origin+"/search?sourceId=1&algo=ivfflat&metric=euclidean&nlist=2",headers=headers)
        assert changed.ok
        panel.get_by_text("Step", exact=True).click()
        expect(panel).to_be_hidden()
        expect(loc("#queryMessage")).to_contain_text("index changed")
        loc('#algorithms [data-algo="bruteforce"]').click()
        search.click()
        expect(panel).to_be_visible()
        vector = page.request.get(origin+"/items",headers=headers).json()[0]["embedding"]
        added = page.request.post(origin+"/insert", headers=headers, data=dict(embedding=vector,metadata="temporary")).json()
        panel.get_by_text("Finish", exact=True).click()
        expect(panel).to_be_hidden()
        expect(loc("#queryMessage")).to_contain_text("Data or index changed")
        assert page.request.delete(origin+"/delete/"+str(added["id"]),headers=headers,data={}).json()["ok"]
    page.reload()
    expect(panel).to_be_hidden()
    print("PASS T1 browser", label, "four methods, keyboard, Back/Step, Finish, cap, query and k")
