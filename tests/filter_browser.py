"""Exercise live category choices and server-side filtering in Chrome."""
from playwright.sync_api import expect


def demo_filters(page, folder, label):
    loc = page.locator
    category = loc("#categoryFilter")
    loc("#queryMode").select_option("stored")
    loc("#sourceId").select_option("1")
    loc("#metric").select_option("euclidean")
    rows = page.evaluate("allItems")
    labels = sorted({r["category"] for r in rows})
    assert category.locator("option").all_text_contents() == ["All categories", *labels]
    other = next(c for c in labels if c != rows[0]["category"])
    category.select_option(other)
    expect(loc("#eligibility")).to_contain_text("outside")
    matching = [r["id"] for r in rows if r["category"] == other]
    loc("#excludeId").select_option(str(matching[0]))
    loc("#record").check()
    loc('#algorithms [data-algo="hnsw"]').click()
    search = loc('button[onclick="runSearch()"]')
    with page.expect_response("**/search?*") as reply:
        search.click()
    result = reply.value.json()
    assert result["eligibleCount"] == len(matching)-1
    assert result["filter"] == {"category":other} and result["excludeId"]==matching[0]
    expect(loc("#coverage")).to_contain_text(str(len(matching)-1)+" eligible")
    expect(loc("#replay")).to_be_visible()
    if len(matching)>1:
        expect(loc("#coverage")).to_contain_text("breadth")
        expect(loc("#replay")).to_contain_text("Navigation only")
    page.screenshot(path=folder / f"{label}-filtered.png")
    with page.expect_response("**/benchmark?*") as reply:
        loc('button[onclick="runBenchmark()"]').click()
    compared = reply.value.json()
    expect(loc("#replay")).to_be_hidden()
    expect(loc("#benchBars .brow")).to_have_count(4)
    assert compared["filter"]==result["filter"] and compared["excludeId"]==matching[0]
    for method in compared["methods"]:
        assert all(r["id"] in matching[1:] for r in method["results"])
    category.select_option(index=0)
    expect(loc("#benchBars")).to_be_empty()
    expect(loc("#results")).to_be_empty()
    expect(loc("#eligibility")).to_contain_text("eligible")
    page.reload()
    expect(loc("#categoryFilter option")).to_have_count(len(labels)+1)
    print("PASS live filter options, excluded source, Search, Compare, replay and invalidation",label)


def collection_filters(page,origin,folder):
    loc=page.locator
    def post(path,**body):
        response=page.request.post(origin+path,data=body,headers={"Connection":"close"})
        assert response.ok
        return response.json()

    created=post("/collections",name="F1",source="fixture",dimension=1,metric="euclidean")
    path="/collections/"+created["collectionId"]
    stamp=dict(instanceId=created["instanceId"],revision=created["revision"])
    rows=[dict(id=i,vector=[i],category=c) for i,c in enumerate(
        ["sport","food","math","cs","cs","cs"],1)]
    saved=post(path+"/vectors",**stamp,records=rows)
    stamp["revision"]=saved["revision"]
    for method in ("kdtree","hnsw","ivfflat"):
        settings={"nlist":len(rows)} if method=="ivfflat" else {}
        assert post(path+"/indexes",**stamp,type=method,metric="euclidean",**settings)["state"]=="Ready"
    loc("#openCollections").click()
    # Playwright can select an option while the previous collection is still loading.
    expect(loc("#collections")).to_have_js_property("inert", False)
    loc("#collectionPicker").select_option(created["collectionId"])
    expect(loc("#cVersion")).to_contain_text("6 vectors")
    loc("#cQuery").fill("0")
    loc("#cK").fill("3")
    loc("#cExcludeId").select_option("4")
    loc("#cFilter").select_option("cs")
    loc("#cMethod").select_option("ivfflat")
    loc("#cProbes").fill("1")
    loc("#cSearch").click()
    results=loc("#cResults")
    expect(results).to_contain_text("Search limit left 2 unfilled")
    expect(results).to_contain_text("2 eligible")
    expect(results).to_contain_text("0 scored")
    expect(loc("#cAccuracyHint")).to_contain_text("missed 2")
    loc("#cWiden").click()
    expect(loc("#cProbes")).to_have_value("2")
    expect(results).to_contain_text("Recall")
    expect(results).to_contain_text("ID 5 (5) · ID 6 (6)")
    loc("#cProbes").fill("1")
    loc("#cSearch").click()
    loc("#cExactScan").click()
    expect(results).to_contain_text("ID 5 (5) · ID 6 (6)")
    expect(results).to_contain_text("1 fewer than requested")
    loc("#cMethod").select_option("ivfflat")
    loc("#cProbes").fill("6")
    loc("#cCompare").click()
    expect(results.locator(":scope > div")).to_have_count(4)
    for line in results.locator(":scope > div").all():
        expect(line).to_contain_text("ID 5 (5) · ID 6 (6)")
    expect(results).to_contain_text("All eligible vectors scored")
    # A stored query and an excluded record need not have the same ID.
    loc("#cQuerySource").select_option("1")
    expect(loc("#cExcludeId")).to_be_visible()
    expect(loc("#cExcludeId")).to_have_value("4")
    expect(loc("#cEligibility")).to_contain_text("outside this category")
    loc("#cRecord").check()
    loc("#cSearch").click()
    expect(results).to_contain_text("ID 5 (4) · ID 6 (5)")
    expect(loc("#cReplay")).to_contain_text("Category cs · Excluded ID 4")
    loc("#cCompare").click()
    expect(loc("#cReplay")).to_be_hidden()
    expect(results.locator(":scope > div")).to_have_count(4)
    for line in results.locator(":scope > div").all():
        expect(line).to_contain_text("ID 5 (4) · ID 6 (5)")
    loc("#cExcludeId").select_option("1")
    expect(loc("#cEligibility")).to_contain_text("excluded")
    expect(results).to_be_empty()
    loc("#cExcludeId").select_option("4")
    loc("#cQuerySource").select_option("")
    loc("#cRecord").uncheck()
    loc("#cCompare").click()
    expect(results).to_contain_text("ID 5 (5) · ID 6 (6)")
    page.screenshot(path=folder/"F1-filtered.png")
    loc("#cEdit").select_option("2")
    loc("#cCategory").fill("cs")
    loc("#cSave").click()
    expect(loc("#cStatus")).to_contain_text("Updated ID 2")
    loc("#cEdit").select_option("5")
    loc("#cDelete").click()
    expect(loc("#cStatus")).to_contain_text("Deleted ID 5")
    expect(loc("#cFilter")).to_have_value("cs")
    expect(loc("#cExcludeId")).to_have_value("4")
    expect(loc('#cFilter option[value="food"]')).to_have_count(0)
    loc("#cMethod").select_option("bruteforce")
    loc("#cSearch").click()
    expect(results).to_contain_text("ID 2 (2) · ID 6 (6)")
    loc("#cCompare").click()
    expect(results).to_contain_text("ID 2 (2) · ID 6 (6)")
    loc("#cQuerySource").select_option("1")
    loc("#cFilter").select_option("sport")
    loc("#cExclude").check()
    expect(loc("#cExcludeId")).to_be_hidden()
    expect(loc("#cEligibility")).to_contain_text("excluded")
    loc("#cSearch").click()
    expect(results).to_contain_text("0 eligible")
    expect(results).to_contain_text("Recall unavailable")
    loc("#cExclude").uncheck()
    expect(loc("#cExcludeId")).to_have_value("4")
    loc("#cQuerySource").select_option("")
    loc("#cEdit").select_option("1")
    loc("#cDelete").click()
    expect(loc("#cStatus")).to_contain_text("Deleted ID 1")
    expect(loc("#cFilter")).to_have_value("sport")
    loc("#cSearch").click()
    expect(results).to_contain_text("0 eligible")
    expect(results).not_to_contain_text("ID 2 (2)")
    loc("#closeCollections").click()
    print("PASS F1 browser, missing slots, exact scan, all lists, edits and zero eligible")
