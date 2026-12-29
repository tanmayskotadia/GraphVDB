"""Check the document controls on local HTML and the production static build."""
from playwright.sync_api import expect


def run_hybrid(page, origin, folder, label, model):
    loc = page.locator
    loc(".tab").nth(1).click()
    model.vectors["Item A12 <b>zinc</b>"] = [-1, 0]
    for count, text in enumerate(["Other text", "Item A12 <b>zinc</b>"], 1):
        loc("#docTitle").fill("Inventory")
        loc("#docCategory").fill("parts")
        loc("#docText").fill(text)
        loc("#insertDocBtn").click()
        expect(loc("#docCountLabel")).to_have_text(str(count))
    loc(".tab").nth(2).click()
    loc("#ragCategory").select_option("parts")
    loc("#ragDocument").select_option("")
    mode, dense = loc("#ragRetrieval"), loc("#ragDense")
    rerank = loc("#ragRerank")
    question, search = loc("#ragQuestion"), loc("#docSearchBtn")
    report, chips = loc(".rag-report"), loc(".ctx-chip")

    def submit(ask=False):
        with page.expect_response(origin + ("/doc/ask" if ask else "/doc/search")) as response:
            (loc("#askBtn") if ask else search).click()
        expect(search).to_be_enabled()
        assert response.value.ok, response.value.text()
        body = response.value.request.post_data_json
        result = response.value.json()
        print(label, body.get("retrieval"), result["denseAlgorithm"], [r["id"] for r in result["contexts"]])
        return body, result

    expect(search).to_have_text("Semantic search")
    mode.select_option("bm25")
    expect(dense).to_be_hidden()
    expect(rerank).to_be_hidden()
    question.fill("A12")
    body, result = submit()
    assert "denseAlgorithm" not in body
    assert "rerank" not in body
    hit, = result["contexts"]
    assert hit["distance"] is None
    expect(chips).to_contain_text(f"#{hit['id']} Inventory")
    expect(chips).to_contain_text(f"BM25 rank 1 · Score {hit['bm25Score']:.4f} · a12")
    expect(chips).not_to_contain_text("Distance")
    chips.click()
    expect(loc(".ctx-expand")).to_have_text("Item A12 <b>zinc</b>")
    expect(loc(".ctx-expand b")).to_have_count(0)
    _, answer = submit(True)
    expect(loc(".chat-a-text")).to_have_text(answer["answer"])
    expect(chips).to_contain_text("BM25 rank 1")
    mode.select_option("dense")
    expect(chips).to_have_count(0)
    question.fill("A12")
    for name in ["bruteforce", "hnsw"]:
        dense.select_option(name)
        _, result = submit()
        assert result["denseAlgorithm"] == name
        expect(report).to_contain_text(dense.locator("option:checked").inner_text())
        expect(chips.last).to_contain_text("Distance 2.000")
    mode.select_option("hybrid")
    expect(report).to_have_count(0)
    dense.select_option("ivfflat")
    expect(loc("#ragBuild")).to_be_visible()
    loc("#ragLists").fill("2")
    loc("#ragBuild").click()
    expect(loc("#ragIndexStatus")).to_have_text("Index ready")
    loc("#ragProbes").fill("1")
    body, result = submit()
    assert result["buildId"] == body["buildId"] and body["nprobe"] == 1
    if model.hosted:
        expect(rerank).to_be_hidden()
        assert "rerank" not in body
    else:
        expect(rerank).to_have_value("off")
        assert body["rerank"] == "off" and "rerank" not in result
    expect(report).to_contain_text("Hybrid · IVF-Flat")
    for key, ids in result["comparison"].items():
        expect(report).to_contain_text(f"{key.upper() if key=='bm25' else 'Dense'} · #{ids[0]}")
    expect(chips).to_have_count(2)
    expect(chips.last).to_contain_text("Outside the dense candidate list")
    expect(chips.last).to_contain_text(f"RRF {result['contexts'][1]['rrfScore']:.6f}")
    assert loc("#tab-rag").evaluate("panel => panel.scrollWidth <= panel.clientWidth")
    chips.last.scroll_into_view_if_needed()
    page.screenshot(path=folder / f"hybrid-{label}.png")
    loc("#ragProbes").fill("2")
    expect(report).to_have_count(0)
    _, result = submit()
    expect(chips.first).to_contain_text("Dense rank 2")
    expect(chips.first).to_contain_text("BM25 rank 1")
    if not model.hosted:
        rerank.select_option("require")
        expect(report).to_have_count(0)
        question.fill("Inventory\nItem A12 <b>zinc</b>")
        body, result = submit(True)
        info, best = result["rerank"], result["contexts"][0]
        assert body["rerank"] == "require" and info["status"] == "applied"
        expect(report).to_contain_text(f"Reranked · {info['device']} · {info['elapsedMs']:.1f} ms")
        expect(report).to_contain_text(info["model"] + " · " + info["revision"])
        expect(report.locator("b")).to_have_count(0)
        expect(chips.first).to_contain_text(f"Rank {best['fusedRank']} → {best['rank']}")
        expect(chips.first).to_contain_text(f"Logit {best['rerankScore']:.4f}")
        expect(chips.first).to_contain_text(f"{best['rerankTokens']} tokens")
        assert loc("#tab-rag").evaluate("panel => panel.scrollWidth <= panel.clientWidth")
        chips.first.scroll_into_view_if_needed()
        page.screenshot(path=folder / f"rerank-{label}.png")
        question.fill("missing score")
        with page.expect_response(origin + "/doc/search") as failure:
            search.click()
        assert failure.value.status == 503
        expect(loc("#chatHistory")).to_have_text(failure.value.json()["error"])
        expect(question).to_have_value("missing score")
        rerank.select_option("prefer")
        body, result = submit()
        assert body["rerank"] == "prefer" and result["rerank"]["status"] == "fallback"
        expect(report).to_contain_text(result["warnings"][-1])
        expect(report).not_to_contain_text("Reranked")
        expect(chips.first).not_to_contain_text("Logit")
        mode.select_option("dense")
        expect(rerank).to_be_hidden()
        expect(report).to_have_count(0)
        mode.select_option("hybrid")
        expect(rerank).to_have_value("off")
        print("PASS", label, "server-provided reranking, raw scores, escaped model, fallback and required error")
    question.fill("paraphrase")
    expect(report).to_have_count(0)
    submit()
    expect(report).to_contain_text("BM25 · No matches")
    expect(chips.first).to_contain_text("No matching terms")

    def change_before_delivery(route):
        response = route.fetch()
        assert response.ok and response.json()["retrieval"] == "hybrid"
        expect(search).to_be_disabled()
        mode.select_option("bm25")
        route.fulfill(response=response)

    page.route(origin+"/doc/search", change_before_delivery, times=1)
    with page.expect_response(origin+"/doc/search"):
        search.click()
    expect(dense).to_be_hidden()
    expect(search).to_be_enabled()
    expect(report).to_have_count(0)
    expect(chips).to_have_count(0)
    submit()
    expect(loc("#chatHistory")).to_contain_text("No matching passages.")
    mode.select_option("hybrid")
    question.fill("A12")
    submit()
    loc(".tab").nth(1).click()
    loc("#docList .del").first.click()
    expect(loc("#docCountLabel")).to_have_text("1")
    with page.expect_response(origin+"/status") as status:
        loc(".tab").nth(2).click()
    assert status.value.ok
    expect(report).to_have_count(0)
    expect(loc("#ragIndexStatus")).to_contain_text("Build the index")
    print("PASS", label, "BM25, hybrid, all dense indexes, comparison invalidation, nulls and escaped source")
