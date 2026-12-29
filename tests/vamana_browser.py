"""Exercise real graph builds, traversal and comparison through Collections."""
from playwright.sync_api import expect

from collection_api import version
from trace_browser import playback


def run_vamana(page, origin, folder):
    loc = page.locator
    catalog = page.request.get(origin+"/collections").json()
    config = catalog["vamana"]
    created = page.request.post(origin+"/collections", data=dict(
        name="Directed graph", dimension=2, metric="euclidean", source="fixture")).json()
    base = origin+"/collections/"+created["collectionId"]
    rows = [dict(vector=[i,0], category="end" if i==7 else "bridge") for i in range(1,8)]
    stamp = page.request.post(base+"/vectors", data=dict(version(created), records=rows)).json()
    assert stamp["count"] == len(rows)

    def click(button, route):
        with page.expect_response(lambda r: r.url==base+"/"+route and r.request.method=="POST") as pending:
            loc("#"+button).click()
        assert pending.value.ok, pending.value.text()
        expect(loc("#collections")).to_have_js_property("inert",False)
        return pending.value.json()

    loc("#openCollections").click()
    expect(loc("#collections")).to_have_js_property("inert",False)
    loc("#collectionPicker").select_option(created["collectionId"])
    expect(loc("#cVersion")).to_contain_text("7 vectors")
    loc("#cMetric").select_option("cosine")
    expect(loc('#cMethod option[value="vamana"]')).to_have_js_property("disabled",True)
    loc("#cMetric").select_option("euclidean")
    loc("#cMethod").select_option("vamana")
    expect(loc("#cVamana")).to_be_visible()
    expect(loc("#cSearchList")).to_have_value(str(config["searchList"]))
    loc("#cVamana summary").click()
    for field, key in (("cDegree","R"),("cBuildList","constructionList"),("cAlpha","alpha")):
        expect(loc("#"+field)).to_have_value(str(config[key]))
    loc("#cVamanaSeed").fill("83")
    loc("#cDegree").fill("2")
    loc("#cBuildList").fill("7")
    loc("#cAlpha").fill("1.35")
    built = click("cBuild","indexes")
    assert built["state"]=="Ready" and built["entryId"]==4 and built["alpha"]==1.35
    expect(loc("#cIndexes")).to_contain_text("entry ID 4")
    loc("#cK").fill("1")
    loc("#cQuery").fill("7, 0")
    loc("#cSearchList").fill("1")
    loc("#cRecord").check()
    result = click("cSearch","search")
    assert result["buildId"]==built["buildId"] and result["visitedIds"]==[4,5,6,7]
    expect(loc("#cResults")).to_contain_text("Search list exhausted")
    expect(loc("#cResults")).to_contain_text("ID 7 (0)")
    panel = loc("#cReplay")
    playback(panel)
    expect(panel.locator("ol")).to_contain_text("edge · ID 4 → ID 5")
    expect(panel.get_by_role("status")).to_contain_text("Expanded 4, 5, 6, 7")
    panel.scroll_into_view_if_needed()
    page.screenshot(path=folder/"vamana.png")
    loc("#cSearchList").fill("7")
    expect(panel).to_be_hidden()
    loc("#cQuerySource").select_option("4")
    loc("#cExclude").check()
    loc("#cFilter").select_option("end")
    comparison = click("cCompare","compare")
    methods = {m["algorithm"]:m for m in comparison["methods"]}
    row = methods["vamana"]
    assert row["buildId"]==built["buildId"] and row["effectiveSearchList"]==7
    assert row["results"]==methods["bruteforce"]["results"] and row["recall"]==1
    expect(loc("#cResults")).to_contain_text("All nodes expanded")
    loc("#cDegree").fill("1")
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("Build "+config["label"])
    failed = click("cBuild","indexes")
    assert failed["state"]=="Failed" and "unreachable IDs" in failed["message"]
    expect(loc("#cStatus")).to_contain_text("unreachable IDs")
    loc("#cDegree").fill("2")
    loc("#cEdit").select_option("7")
    loc("#cDelete").click()
    expect(loc("#cIndexes")).to_contain_text("Stale")
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("stale")
    loc("#closeCollections").click()
    print("PASS Vamana settings, real directed edges, replay, breadth, filtered comparison, failure and deletion")
