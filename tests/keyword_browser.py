"""Exercise the keyword selector, score labels and invalidation in both builds."""
from playwright.sync_api import expect

from keyword_api import K1, MODES, QUESTION, verify
from rag_api import EMBED, fixture_server


def run_keywords(browser, binary, folder, static=None):
    label = "static" if static else "local"
    with fixture_server(binary, bool(static)) as (port, model):
        origin = f"http://127.0.0.1:{port}"
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(6000)
        loc = page.locator

        def handle(route):
            if not route.request.url.startswith(origin + "/"):
                route.abort()
            elif static and route.request.url == origin + "/":
                route.fulfill(content_type="text/html; charset=utf-8",
                              body=static.replace("https://example.onrender.com", origin))
            else:
                route.continue_()

        page.route("**/*", handle)
        mode, question = loc("#ragRetrieval"), loc("#ragQuestion")
        lexical = loc("#ragLexical")
        chips, report = loc(".ctx-chip"), loc(".rag-report")

        def submit(method, texts, words=QUESTION, ask=False):
            mode.select_option(method)
            question.fill(words)
            expect(chips).to_have_count(0)
            expect(report).to_have_count(0)
            expect(loc("#ragDense")).to_be_hidden()
            expect(lexical).to_be_hidden()
            expect(lexical).to_be_disabled()
            expect(loc("#ragRerank")).to_be_hidden()
            with page.expect_response(origin + ("/doc/ask" if ask else "/doc/search")) as response:
                loc("#askBtn" if ask else "#docSearchBtn").click()
            expect(loc("#docSearchBtn")).to_be_enabled()
            body, data = response.value.request.post_data_json, response.value.json()
            assert body["retrieval"] == method and not {"lexicalMethod", "denseAlgorithm", "buildId", "nprobe", "rerank"} & body.keys()
            verify(data, texts, body)
            name = mode.locator("option:checked").inner_text()
            expect(report).to_have_text(name)
            expect(chips).to_have_count(len(data["contexts"]))
            for i, hit in enumerate(data["contexts"]):
                score = hit[method+"Score"]
                expect(chips.nth(i)).to_have_text(
                    f"{i+1}. #{hit['id']} Note {name} rank {i+1} · Score {score:.4f} · {', '.join(hit['matchedTerms'])}")
            if not data["contexts"]:
                expect(loc("#chatHistory")).to_contain_text("No matching passages.")
            if ask:
                expect(loc(".chat-a-text")).to_have_text(data["answer"])
            print(label, method, body["filter"], [row["id"] for row in data["contexts"]])

        try:
            page.goto(origin)
            loc("#docsTab").click()
            texts = {}
            model.vectors.update(dict(zip(K1, [[-1, 0], [0, 1], [1, 0]])))
            for i, text in enumerate(K1):
                loc("#docTitle").fill("Note")
                loc("#docCategory").fill("one" if i == 0 else "other")
                loc("#docText").fill(text)
                with page.expect_response(origin+"/doc/insert") as response:
                    loc("#insertDocBtn").click()
                texts[response.value.json()["ids"][0]] = text
                expect(loc("#docCountLabel")).to_have_text(str(i+1))
            first = next(iter(texts))
            loc("#ragTab").click()
            expect(mode).to_have_value("")
            expect(lexical).to_be_disabled()
            mode.select_option("hybrid")
            expect(lexical).to_be_visible()
            expect(lexical).to_be_enabled()
            expect(lexical).to_have_value("bm25")
            for method, order in (("bm25", [3, 1, 2]), ("tfidf", [1, 3, 2])):
                lexical.select_option(method)
                expect(chips).to_have_count(0)
                expect(report).to_have_count(0)
                name = lexical.locator("option:checked").inner_text()
                for ask in (False, True):
                    question.fill(QUESTION)
                    with page.expect_response(origin + ("/doc/ask" if ask else "/doc/search")) as response:
                        loc("#askBtn" if ask else "#docSearchBtn").click()
                    expect(loc("#docSearchBtn")).to_be_enabled()
                    body, data = response.value.request.post_data_json, response.value.json()
                    assert body["lexicalMethod"] == data["lexicalMethod"] == method
                    assert [row["id"] for row in data["contexts"]] == order
                    expect(report).to_contain_text(name + " · #1")
                    for i, hit in enumerate(data["contexts"]):
                        chip = chips.nth(i)
                        expect(chip).to_contain_text(f"Dense rank {hit['denseRank']}")
                        expect(chip).to_contain_text(f"{name} rank {hit[method+'Rank']} · Score {hit[method+'Score']:.4f}")
                        expect(chip).to_contain_text(", ".join(hit["matchedTerms"]))
                        expect(chip).to_contain_text(f"RRF {hit['rrfScore']:.6f}")
                        expect(chip).not_to_contain_text("BM25" if method == "tfidf" else "TF-IDF")
                    print(label, "hybrid", method, "ask" if ask else "search", order)
                chips.first.click()
                expect(loc(".ctx-expand").first).to_have_text(texts[order[0]])
                page.screenshot(path=folder/f"hybrid-{method}-{label}.png")
            loc("#ragCategory").select_option("other")
            question.fill("bluebird")
            loc("#docSearchBtn").click()
            expect(report).to_contain_text("TF-IDF · No matches")
            expect(chips.first).to_contain_text("No matching terms")
            expect(chips.first).not_to_contain_text("Score")
            loc("#ragCategory").select_option("")
            model.calls.clear()
            for method in MODES:
                submit(method, texts)
                chips.last.scroll_into_view_if_needed()
                page.screenshot(path=folder/f"{method}-{label}.png")
                submit(method, texts, ask=True)
            model.available = False
            subset = {key: text for key, text in texts.items() if key != first}
            loc("#ragCategory").select_option("other")
            expect(chips).to_have_count(0)
            for method in MODES:
                submit(method, subset)
                submit(method, subset, "bluebird")
            loc("#ragCategory").select_option("")
            submit("tfidf", texts)
            loc("#docsTab").click()
            page.get_by_role("button", name=f"Delete chunk {first}", exact=True).click()
            expect(loc("#docCountLabel")).to_have_text("2")
            loc("#ragTab").click()
            expect(chips).to_have_count(0)
            expect(report).to_have_count(0)
            for method in MODES:
                submit(method, subset)
                submit(method, subset, "bluebird")
            assert not any(body and body["model"] == EMBED for _, body in model.calls)
            assert not errors, errors
            print("PASS", label, "K1, both routes, offline filters and deletion")
        finally:
            page.context.close()
