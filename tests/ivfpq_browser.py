"""Exercise the local compressed search controls against a disposable collection."""
from playwright.sync_api import expect

from ivfpq_api import rows, version


def run_pq(page,origin,folder):
    loc=page.locator
    def post(path,**data):
        r=page.request.post(origin+path,data=data,headers={"Connection":"close"})
        assert r.ok, r.text()
        return r.json()
    config=page.request.get(origin+"/collections").json()["ivfpq"]
    created=post("/collections",name="PQ test",source="numeric",dimension=8,metric="euclidean")
    base="/collections/"+created["collectionId"]
    records=rows(config["representatives"]+44)
    saved=post(base+"/vectors",**version(created),records=records)
    for method in ("kdtree","hnsw"):
        assert post(base+"/indexes",**version(saved),type=method,metric="euclidean")["state"]=="Ready"
    loc("#openCollections").click()
    expect(loc("#collections")).to_have_js_property("inert", False)
    loc("#collectionPicker").select_option(created["collectionId"])
    expect(loc("#cVersion")).to_contain_text(f"{len(records)} vectors")
    loc("#cMethod").select_option("ivfpq")
    expect(loc("#cPqHint")).to_contain_text(str(config["representatives"]))
    expect(loc('#cMetric option[value="cosine"]')).to_have_js_property("disabled",True)
    loc("#cLists").fill("4")
    loc("#cProbes").fill("4")
    loc("#cGroups").fill("2")
    loc("#cK").fill("10")
    expect(loc("#cShortlist")).to_have_attribute("placeholder",str(config["shortlistFactor"]*10))
    loc("#cQuerySource").select_option("16")
    loc("#cExclude").check()
    loc("#cFilter").select_option("odd")
    loc("#cCompact").check()
    def perform(button,path):
        with page.expect_response(origin+base+"/"+path) as response:
            loc(button).click()
        assert response.value.ok, response.value.text()
        expect(loc("#collections")).to_have_js_property("inert", False)
        if path=="indexes":
            expect(loc("#cBuildProgress")).to_be_hidden()
        return response.value.json()
    built=perform("#cBuild","indexes")
    expect(loc("#cStatus")).to_contain_text(config["label"]+" · Ready")
    loc("#cShortlist").fill("9")
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("Shortlist must be at least k")
    loc("#cShortlist").fill("")
    loc("#cRecord").check()
    first=perform("#cSearch","search")
    assert first["buildId"]==built["buildId"] and first["reads"]==10*config["shortlistFactor"]
    results=loc("#cResults")
    for label in ("Approximate",str(first["reads"])+" rescored","bytes read"):
        expect(results).to_contain_text(label)
    loc("#cReplay").get_by_role("button",name="Finish").click()
    results.locator("summary").click()
    expect(results).to_contain_text(built["buildId"])
    expect(results).to_contain_text(built["partitionId"])
    expect(results).to_contain_text(built["modelId"])
    expect(results).to_contain_text("extra bytes for replay")
    results.scroll_into_view_if_needed()
    page.screenshot(path=folder/"pq-disk.png")
    loc("#cShortlist").fill(str(len(records)))
    comparison=perform("#cCompare","compare")
    expect(results.locator(":scope > div")).to_have_count(5)
    methods={m["algorithm"]:m for m in comparison["methods"]}
    assert methods["ivfpq"]["buildId"]==built["buildId"]
    assert methods["ivfpq"]["results"]==methods["ivfflat"]["results"]==methods["bruteforce"]["results"]
    loc("#cGroups").fill("4")
    loc("#cSearch").click()
    expect(loc("#cStatus")).to_contain_text("Build "+config["label"])
    loc("#cCompact").uncheck()
    other=perform("#cBuild","indexes")
    assert other["modelId"]!=built["modelId"] and other["partitionId"]==built["partitionId"]
    second=perform("#cSearch","search")
    assert second["buildId"]==other["buildId"] and not second["reads"]
    expect(results).not_to_contain_text("bytes read")
    # Reload after someone builds a different IVF-Flat partition.
    different=post(base+"/indexes",**version(saved),type="ivfflat",metric="euclidean",nlist=2,seed=18)
    assert different["state"]=="Ready" and different["buildId"]!=other["partitionId"]
    loc("#refreshCollections").click()
    expect(loc("#collections")).to_have_js_property("inert",False)
    loc("#cMetric").select_option("cosine")
    loc("#cMetric").select_option("euclidean")
    loc("#cMethod").select_option("ivfpq")
    expect(loc("#cLists")).to_have_value(str(other["nlist"]))
    expect(loc("#cIvfSeed")).to_have_value(str(other["seed"]))
    expect(loc("#cGroups")).to_have_value(str(other["groups"]))
    loc("#cQuerySource").select_option("16")
    loc("#cProbes").fill("3")
    pair=perform("#cCompare","compare")
    methods={r["algorithm"]:r for r in pair["methods"]}
    assert methods["ivfflat"]["buildId"]==methods["ivfpq"]["partitionId"]==other["partitionId"]
    assert methods["ivfflat"]["listsScanned"]==methods["ivfpq"]["listsScanned"]
    print("PASS browser restored matching IVF partition and probe settings after refresh and metric change")
    loc("#closeCollections").click()
    print("PASS IVF-PQ browser, disk and resident, shortlist, replay, comparison and rebuild")
