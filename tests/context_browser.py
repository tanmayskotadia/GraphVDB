"""Drive contextual indexing on local HTML and the built static page."""
from playwright.sync_api import expect

from context_api import PausedProvider, fixture_server


def run_context(browser, binary, folder, static=None):
    hosted = bool(static)
    with fixture_server(binary, hosted, provider=PausedProvider, context_window=4096) as (port, model):
        origin = f"http://127.0.0.1:{port}"
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(12000)

        def route_request(route):
            if not route.request.url.startswith(origin+"/"):
                route.abort()
            elif hosted and route.request.url == origin+"/":
                route.fulfill(content_type="text/html; charset=utf-8",
                              body=static.replace("https://example.onrender.com", origin))
            else:
                route.continue_()

        page.route("**/*", route_request)
        loc = page.locator
        label = "static" if hosted else "local"
        try:
            page.goto(origin)
            docs, ask = loc(".tab").nth(1), loc(".tab").nth(2)
            docs.click()
            mode, status = loc("#contextMode"), loc("#insertStatus")
            button = loc("#reindexBtn")
            expect(mode).to_have_value("none")
            expect(button).to_be_hidden()
            expect(loc("#generationOptions")).to_be_hidden()
            mode.select_option("metadata")
            text = "  It rose by 12%.  "
            loc("#docTitle").fill("Yield")
            loc("#docText").fill(text)
            loc("#insertDocBtn").click()
            expect(loc("#docCountLabel")).to_have_text("1")
            details = loc(".index-details")
            expect(details).to_contain_text("Title and heading")
            details.locator("summary").click()
            expect(details.locator("p")).to_have_text("Search prefix\nYield")
            if hosted:
                expect(mode.locator("option")).to_have_count(2)
                expect(button).to_be_hidden()
                page.screenshot(path=folder / "context-static.png")
            else:
                expect(button).to_be_visible()
                ask.click()
                loc("#ragRetrieval").select_option("bm25")
                loc("#ragQuestion").fill("Yield")
                loc("#docSearchBtn").click()
                expect(loc(".ctx-chip")).to_have_count(1)
                docs.click()
                mode.select_option("generated")
                expect(loc("#generationOptions")).to_be_visible()
                expect(loc("#contextFallback")).not_to_be_checked()
                model.pause = "context"
                button.click()
                expect(button).to_have_text("Cancel")
                assert model.paused.wait(5)
                expect(loc(".ctx-chip")).to_have_count(1)
                with page.expect_response(lambda r: r.request.method == "DELETE") as cancel:
                    button.click()
                assert cancel.value.status == 202
                model.resume.set()
                expect(status).to_have_text("Reindex cancelled.")
                expect(loc(".ctx-chip")).to_have_count(1)
                model.pause = None
                model.replies = [dict(response=""), dict(response="False <b>prefix</b>"), dict(response="Period")]
                button.click()
                expect(status).to_contain_text("Invalid or incomplete")
                expect(loc(".ctx-chip")).to_have_count(1)
                button.click()
                expect(status).to_contain_text("Reindexed")
                expect(loc(".ctx-chip")).to_have_count(0)
                expect(details).to_contain_text("Generated context")
                expect(details).to_contain_text("1 generation call")
                details.locator("summary").click()
                expect(details.locator("p")).to_contain_text("False <b>prefix</b>")
                expect(details.locator("b")).to_have_count(0)
                assert loc(".dcard-preview").text_content() == text
                assert loc("#tab-docs").evaluate("p => p.scrollWidth <= p.clientWidth")
                page.screenshot(path=folder / "context-local.png")
                ask.click()
                loc("#ragQuestion").fill("False")
                loc("#askBtn").click()
                expect(loc(".ctx-chip")).to_have_count(1)
                loc(".ctx-chip").click()
                expect(loc(".ctx-expand")).to_contain_text("It rose")
                assert loc(".ctx-expand").text_content() == text
                docs.click()
                loc("#contextTemplate").select_option(index=1)
                expect(details).to_contain_text("False")
                button.click()
                expect(details).to_contain_text("Period")
                expect(button).to_have_text("Reindex")
                button.click()
                expect(details).to_contain_text("Cached")
                expect(status).to_contain_text("0 generation calls")
                model.replies = [dict(response=" ")]
                loc("#contextTemplate").select_option(index=0)
                loc("#contextFallback").check()
                button.click()
                expect(status).to_contain_text("Title fallback for #")
                expect(details).to_contain_text("Title and heading")
                expect(details).to_contain_text("Title fallback")
            assert not errors, errors
            print("PASS", label, "context choices, cost, preview, scoped actions and raw text")
        except Exception:
            page.screenshot(path=folder / f"context-{label}-failure.png")
            raise
        finally:
            model.resume.set()
            page.context.close()
