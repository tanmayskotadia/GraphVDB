"""Use the real local snapshot UI across two independent server processes."""
from playwright.sync_api import expect
from phase00 import vector_server
from snapshot_api import fixture, MIXED
from trace_browser import playback


def run_snapshots(browser, server, folder):
    storage=folder/"ui-snapshots"
    errors=[]

    def visit(port):
        origin=f"http://127.0.0.1:{port}"
        page=browser.new_page(viewport={"width":1280,"height":900})
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.route("**/*",lambda route:route.continue_() if route.request.url.startswith(origin+"/")
                   and not route.request.url.endswith("/status") else route.abort())
        page.goto(origin)
        page.locator("#openCollections").click()
        expect(page.locator("#collections")).to_have_js_property("inert",False)
        return page

    with vector_server(server,snapshot_dir=storage) as port:
        page=visit(port)
        loc=page.locator
        expect(loc("#snapshotRow")).to_be_hidden()
        loc("#cName").fill("Browser precision")
        loc("#cDims").fill("1")
        loc("#cDefaultMetric").select_option("euclidean")
        loc("#createCollection button").click()
        expect(loc("#cSaved")).to_contain_text("Never saved")
        loc("#cVectors").fill("1.00004\n1.00001")
        loc("#cCategory").fill("two")
        loc("#cSave").click()
        expect(loc("#cStatus")).to_contain_text("Inserted IDs 1, 2")
        loc("#cMethod").select_option("kdtree")
        loc("#cBuild").click()
        expect(loc("#cStatus")).to_contain_text("Ready")
        assert not storage.exists()

        # Commit another write after publication but before the browser receives the save reply.
        def edit(route):
            response=route.fetch()
            saved=response.json()
            path=route.request.url.removesuffix("/save")+"/vectors"
            added=page.request.post(path,headers={"Connection":"close"},data={
                "instanceId":saved["instanceId"],"revision":saved["revision"],"records":[{"vector":[9]}]})
            assert added.ok
            route.fulfill(response=response)
        page.route("**/save",edit,times=1)
        loc("#saveSnapshot").click()
        expect(loc("#cStatus")).to_contain_text("Saved revision 1")
        expect(loc("#cSaved")).to_contain_text("Last saved revision 1 · Unsaved changes")
        expect(loc("#cVersion")).to_contain_text("3 vectors")
        expect(loc("#snapshotPicker")).to_contain_text("Browser precision")
        page.screenshot(path=folder/"snapshot-dirty.png")
        prompts=[]
        def cancel(dialog):
            prompts.append(dialog.message)
            dialog.dismiss()
        page.once("dialog",cancel)
        loc("#openSnapshot").click()
        expect(loc("#collections")).to_have_js_property("inert",False)
        assert "Unsaved changes" in prompts[0]
        expect(loc("#cVersion")).to_contain_text("3 vectors")
        page.once("dialog",lambda dialog:dialog.accept())
        loc("#openSnapshot").click()
        expect(loc("#cStatus")).to_contain_text("Opened revision 1")
        expect(loc("#cVersion")).to_contain_text("2 vectors")
        expect(loc("#cSaved")).to_contain_text("Up to date")
        loc("#cMethod").select_option("hnsw")
        loc("#cBuild").click()
        expect(loc("#cStatus")).to_contain_text("Ready")
        expect(loc("#cSaved")).to_contain_text("Last saved revision 1 · Unsaved changes")
        loc("#saveSnapshot").click()
        expect(loc("#cSaved")).to_contain_text("Last saved revision 1 · Up to date")
        page.context.close()

    with vector_server(server,snapshot_dir=storage) as port:
        page=visit(port)
        loc=page.locator
        expect(loc("#cWorkspace")).to_be_hidden()
        expect(loc("#snapshotPicker option")).to_have_count(1)
        page.once("dialog",lambda dialog:dialog.accept())
        loc("#openSnapshot").click()
        expect(loc("#cStatus")).to_contain_text("Opened revision 1")
        expect(loc("#cSaved")).to_contain_text("Last saved revision 1 · Up to date")
        expect(loc("#cIndexes")).to_contain_text("Ready")
        expect(loc("#cIndexes")).to_contain_text("HNSW")
        loc("#cFilter").select_option("two")
        loc("#cQuery").fill("1")
        loc("#cMethod").select_option("kdtree")
        loc("#cRecord").check()
        loc("#cSearch").click()
        expect(loc("#cResults")).to_contain_text("ID 2")
        text=loc("#cResults").inner_text()
        assert text.index("ID 2")<text.index("ID 1"),text
        replay=loc("#cReplay")
        assert "Final IDs 2, 1" in playback(replay)
        # A second client opens the same revision. Its fresh instance must invalidate the old trace.
        origin=f"http://127.0.0.1:{port}"
        entry,=page.request.get(origin+"/snapshots").json()
        live,=page.request.get(origin+"/collections").json()["collections"]
        opened=page.request.post(origin+"/snapshots/open",data={
            "handle":entry["handle"],"checksum":entry["checksum"],"confirm":True,
            "instanceId":live["instanceId"],"revision":live["revision"]})
        assert opened.ok and opened.json()["instanceId"]!=live["instanceId"]
        replay.get_by_role("button",name="Back").click()
        expect(replay).to_be_hidden()
        expect(loc("#cResults")).to_be_empty()
        expect(loc("#cStatus")).to_contain_text("Data or index changed")
        loc("#refreshCollections").click()
        expect(loc("#collections")).to_have_js_property("inert", False)
        expect(loc("#cSaved")).to_contain_text("Up to date")
        print("PASS new index settings require save, filtered replay rejected after same-revision reopen")
        loc("#cVersion").scroll_into_view_if_needed()
        page.screenshot(path=folder/"snapshot-open.png")
        loc("#cVectors").fill("10")
        loc("#cSave").click()
        expect(loc("#cStatus")).to_contain_text("Inserted IDs 3")
        expect(loc("#cSaved")).to_contain_text("Unsaved changes")
        loc("#saveSnapshot").click()
        expect(loc("#cStatus")).to_contain_text("Saved revision 2")
        expect(loc("#cSaved")).to_contain_text("Last saved revision 2 · Up to date")
        assert not errors,errors
        page.context.close()
    print("PASS manual save, late edit, cancel, confirmed replacement, restart, filtered KD-Tree and resave")

    legacy=folder/"legacy"
    legacy.mkdir()
    handle="11-22-33-44"
    sample=legacy/(handle+".gvdb")
    data=fixture(handle,recipes=MIXED)
    sample.write_bytes(data)
    with vector_server(server,snapshot_dir=legacy) as port:
        page=visit(port)
        page.once("dialog",lambda dialog:dialog.accept())
        page.locator("#openSnapshot").click()
        expect(page.locator("#cStatus")).to_contain_text("Skipped unsupported index settings for vamana")
        expect(page.locator("#cIndexes")).to_contain_text("KD-Tree")
        expect(page.locator("#cIndexes")).not_to_contain_text("vamana")
        assert sample.read_bytes()==data and not errors
        page.context.close()
    print("PASS legacy snapshot reports skipped settings and retains supported indexes")
