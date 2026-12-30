"""Phase 13 HTTP checks. Only the provider is simulated, on loopback."""
import json
import math
import re
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode

from rag_api import A, B, Contract, Provider, fixture_server


class ContextProvider(Provider):
    def do_GET(self):
        server = self.server
        if self.path not in ("/api/tags", "/api/ps"):
            return super().do_GET()
        self.respond(self.path.split("/")[-1], {"models": [dict(
            name=server.generator+":latest", digest=getattr(server, "digest", "local-v1"),
            size_vram=getattr(server, "vram", 0), context_length=getattr(server, "window", 4096))]})

    def do_POST(self):
        if self.path == "/api/show":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            return self.respond("show", {"model_info": {"general.architecture": "fixture",
                                "fixture.context_length": 2048, "tokenizer.ggml.model": "gpt2"}}, body)
        if self.path != "/api/generate":
            return super().do_POST()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("raw"):
            return self.respond("generate", {"response": "General answer"}, body)
        server = self.server
        if server.pause == "context":
            server.paused.set()
            if not server.resume.wait(30):
                self.send_error(503)
                return
        replies = getattr(server, "replies", [])
        result = dict(response="Generated subject", done=True, model=server.generator, done_reason="stop",
                      prompt_eval_count=80, eval_count=3)
        if replies:
            result.update(replies.pop(0))
        self.respond("generate", result, body)


class PausedProvider(ContextProvider):
    concurrent = True


def stamp(view):
    return {key: view[key] for key in ("instanceId", "revision")}


def prompts(model, path):
    return [body["prompt"] for route, body in model.calls if route == "/api/"+path]


def metadata(c):
    api, check, model = c.api, c.expect, c.model
    config = api("/items?versioned=1")["demo"]["documents"]
    check([m["value"] for m in config["contextModes"]], ["none", "metadata"], "generator opt-in")
    check(config["canReindex"], not model.hosted, "local reindex")
    text = "  It\trose by 12%.  "
    for mode in ("generated", "invented", 42, None):
        api("/doc/insert", dict(title="t", text=text, contextMode=mode), status=400)
    for args in (dict(contextFallback="metadata"), dict(templateVersion="x"), dict(heading=False),
                 dict(contextFallback=None), dict(contextFallback="silent")):
        api("/doc/insert", dict(title="t", text=text, **args), status=400)
    check(len(model.calls), 0, "invalid configurations cannot call models")
    a = api("/doc/insert", dict(title="Wheat", text=text))
    for heading, prefix in [("", "Rail"), ("Q2", "Rail\nQ2"), ("Rail", "Rail")]:
        result = api("/doc/insert", dict(title="Rail", heading=heading, text=text, contextMode="metadata"))
        check(result["generationCalls"], 0, "metadata cost")
        check(result["passages"][0]["prefix"], prefix, "exact metadata prefix")
    check([req["prompt"] for _, req in model.calls], [text, "Rail\n\n"+text, "Rail\nQ2\n\n"+text,
                                                      "Rail\n\n"+text], "legacy and metadata inputs")
    check(api("/doc/search", dict(question="Wheat", retrieval="bm25"))["contexts"], [], "raw terms")
    query = dict(question="Q2", retrieval="bm25")
    hit, = api("/doc/ask", query)["contexts"]
    check((hit["id"], hit["text"], hit["matchedTerms"]), (a["ids"][0]+2, text, ["q2"]), "original quotation")
    check("Q2\n\n"+text in model.calls[-1][1]["prompt"], False, "no prefix in prompt")
    # Independent BM25 calculation over the exact inputs the embedding endpoint saw.
    lengths = [len(re.findall(r"[a-z0-9]+", req["prompt"].lower())) for _, req in model.calls[:4]]
    expected = math.log(1+3.5/1.5) * 2.2 / (1+1.2*(.25+.75*lengths[2]/(sum(lengths)/4)))
    check(math.isclose(hit["bm25Score"], expected), True, "lexical lengths match embedding input")
    section = api("/doc/insert", dict(title="Corn", text="## April\n"+text, contextMode="metadata"))
    check(section["passages"][0]["prefix"], "Corn\nApril", "Markdown section")
    if model.hosted:
        check(api("/doc/search", query, session=B)["contexts"], [], "no foreign prefix")
        conn = HTTPConnection("127.0.0.1", c.port, timeout=5)
        try:
            conn.request("POST", "/doc/reindex", b"{}", {"X-VectorDB-Session": A})
            check(conn.getresponse().status, 404, "reindex route not installed")
        finally:
            conn.close()
    api(f"/doc/delete/{hit['id']}", method="DELETE")
    check(api("/doc/search", query)["contexts"], [], "retired prefix postings")


def generated(c):
    api, check, model = c.api, c.expect, c.model
    config = api("/items?versioned=1")["demo"]["documents"]
    first, second = [t["value"] for t in config["contextTemplates"]]
    text = "  It\trose by 12%.  "
    model.replies = [dict(response="  Wheat \n"), dict(response="InventedBlue <b>Rail</b>")]
    model.vectors["InventedBlue <b>Rail</b>\n\n"+text] = [0, 1]
    model.vectors["InventedBlue"] = [0, 1]
    data = dict(text=text, contextMode="generated")
    one, two = [api("/doc/insert", dict(data, title=t), capture=True) for t in ("Harvest", "Transit")]
    check(prompts(model, "embeddings"), ["Wheat\n\n"+text, "InventedBlue <b>Rail</b>\n\n"+text],
          "separate contexts for identical statements")
    for row in [one["passages"][0], two["passages"][0]]:
        check((row["contextMode"], row["templateVersion"], row["modelRevision"], row["contextWindow"],
               row["coverage"], row["generationCalls"]), ("generated", first, "local-v1", 2048, "full", 1),
              "actual model, revision, template, coverage and cost")
    for route, body in model.calls:
        if route == "/api/generate":
            check(body["raw"] and not body["stream"] and not body["truncate"] and not body["shift"], True, "no truncation")
            check([body["options"][k] for k in ("num_predict", "num_gpu", "num_ctx")], [64, 0, 2048], "CPU budget")
            check("<target>\n"+text+"\n</target>" in body["prompt"], True, "complete target")
    for method in ["bm25", "tfidf", "dense", "hybrid"]:
        query = dict(question="InventedBlue", retrieval=method, k=1)
        hit, = api("/doc/search", query)["contexts"]
        check(hit["id"], two["documentId"], "context reached both branches")
        if method == "hybrid":
            check((hit["denseRank"], hit["bm25Rank"]), (1, 1), "dense and lexical inputs agree")
    model.vectors["Rail"] = [0, 1]
    for args in [dict(retrieval="bm25"), dict(retrieval="tfidf"), {}]:
        hit, = api("/doc/ask", dict(question="Rail", k=1, **args))["contexts"]
        check(hit["id"], two["ids"][0], "Ask selected the misleading description")
        check(hit["text"], text, "only raw quoted text")
        check("InventedBlue" in prompts(model, "generate")[-1], False, "no generated evidence")
    source = api(f"/doc/source/{two['documentId']}?"+urlencode(stamp(two)))
    check(source["text"], text, "source")
    check("InventedBlue" in json.dumps([source, api("/doc/list")]), False, "prefix isolation")
    listing = lambda: api("/doc/list?details=1")
    before = listing()
    other = next(d for d in before["documents"] if d["id"] == two["documentId"])

    def rebuild(**extra):
        body = dict(stamp(listing()), documentId=one["documentId"], contextMode="generated")
        return api("/doc/reindex", dict(body, **extra))

    cached = rebuild()
    check((cached["ids"], cached["generationCalls"], cached["passages"][0]["cached"]),
          (one["ids"], 0, True), "cache scoped to published row")
    model.replies = [dict(response="Quarter"), dict(response="Other model"), dict(response="Revised"),
                     dict(response="Fresh")]
    changed = rebuild(templateVersion=second)
    check(changed["passages"][0]["prefix"], "Quarter", "changed template invalidates cache")
    check("Emphasize" in prompts(model, "generate")[-1], True, "different prompt")
    model.digest = "local-v2"
    check(rebuild(templateVersion=second)["passages"][0]["prefix"], "Other model", "changed model")
    edit = rebuild(templateVersion=second, title="Revised")
    check(edit["passages"][0]["prefix"], "Revised", "changed title")
    edited = rebuild(templateVersion=second, text="  It decreased.  ")
    check(edited["passages"][0]["prefix"], "Fresh", "changed source")
    check(edited["documentId"], one["documentId"], "parent unchanged")
    check(edited["ids"][0] > two["ids"][0], True, "new span has fresh ID")
    check(edited["passages"][0]["sourceRevision"], edited["revision"], "new source revision")
    check(next(d for d in listing()["documents"] if d["id"] == two["documentId"]), other, "unrelated parent")
    check(api("/doc/search", dict(question="Wheat", retrieval="bm25"))["contexts"], [], "old prefix retired")
    raw = rebuild(contextMode="none")
    check((raw["ids"], raw["generationCalls"], raw["passages"][0]["prefix"]), (edited["ids"], 0, ""),
          "explicit return to raw indexing")
    check(prompts(model, "embeddings")[-1], "  It decreased.  ", "raw embedding restored")
    check(api("/doc/search", dict(question="Fresh", retrieval="bm25"))["contexts"], [], "raw postings restored")
    api("/doc/reindex", dict(stamp(before), documentId=one["documentId"], contextMode="none"), status=409)
    for invalid in [dict(documentId=9999), dict(documentId=True), dict(revision="bad"),
                    dict(templateVersion="unknown"), dict(contextMode="generated", contextFallback="none")]:
        args = dict(stamp(listing()), documentId=one["documentId"], contextMode="none")
        api("/doc/reindex", dict(args, **invalid), status=404 if invalid.get("documentId") == 9999 else 400)

def failures(c):
    api, check, model = c.api, c.expect, c.model
    listing = lambda: api("/doc/list?details=1")
    doc = dict(title="Annual", text=" ".join(["retired"]+["row"]*250))
    source = api("/doc/insert", dict(doc, category="ops"))
    api("/doc/indexes", dict(stamp(source), type="ivfflat", nlist=1))
    before = listing()
    args = dict(stamp(source), documentId=source["documentId"], contextMode="generated")
    for invalid in (dict(response=" \n"), dict(response="x"*513), dict(eval_count=65), dict(eval_count=0),
                    dict(done_reason="length"), dict(model="wrong"), dict(done=False), dict(response=None),
                    dict(prompt_eval_count=2048), dict(eval_count=2.5)):
        model.replies = [dict(response="Leaked"), invalid]
        api("/doc/reindex", args, status=503)
        check(listing(), before, "bad second generation preserves revision, IVF, rows and previews")
    model.vram = 1
    api("/doc/insert", dict(doc, contextMode="generated"), status=503)
    model.vram, model.window = 0, 512
    api("/doc/insert", dict(doc, contextMode="generated"), status=503)
    model.window = 4096
    model.vectors["Generated subject\n\n"+" ".join(["row"]*31)] = [0]
    api("/doc/insert", dict(doc, contextMode="generated"), status=503)
    api("/doc/reindex", args, status=503)
    check(listing(), before, "bad second embedding preserves indexes")
    for mode in ("bm25", "tfidf"):
        check(api("/doc/search", dict(question="Leaked subject", retrieval=mode))["contexts"], [], "no leaked postings")
    check(api("/doc/search", dict(question="row", retrieval="dense", denseAlgorithm="ivfflat",
                                  buildId=before["ivfflat"]["buildId"]))["contexts"][0]["id"],
          source["ids"][0], "prior IVF query")
    model.vectors.clear()
    model.replies = [dict(response="Sales"), dict(response=" ")]
    result = api("/doc/reindex", dict(args, contextFallback="metadata"), capture=True)
    check(result["fallbackIds"], [source["ids"][1]], "only failed chunk")
    check(result["generationCalls"], 2, "includes failure")
    check([d["contextMode"] for d in result["passages"]], ["generated", "metadata"], "actual modes")
    check(prompts(model, "embeddings")[-2:], ["Sales\n\n"+" ".join(["retired"]+["row"]*249),
                                              "Annual\n\n"+" ".join(["row"]*31)], "fallback embedding")
    for i, word in enumerate(("Sales", "Annual")):
        hit, = api("/doc/search", dict(question=word, retrieval="bm25"))["contexts"]
        check(hit["id"], source["ids"][i], "fallback lexical input")
    check(listing()["ivfflat"]["ready"], False, "successful reindex invalidates IVF")
    # A larger source needs an excerpt but every target still fits.
    large = dict(title="Long", text=" ".join(["écho"]*500), contextMode="generated")
    result = api("/doc/insert", large)
    for row, prompt in zip(result["passages"], prompts(model, "generate")[-result["chunks"]:]):
        target = large["text"].encode()[row["startByte"]:row["endByte"]].decode()
        check(row["coverage"], "partial", "excerpt disclosed")
        check("Local excerpt (partial)" in prompt and "<target>\n"+target+"\n</target>" in prompt,
              True, "preserved whole target")
        check(len(prompt.encode()) + 66 <= row["contextWindow"], True, "prompt bound")
    previous = len(model.calls)
    too_big = api("/doc/insert", dict(large, text="a"*4096), status=503)
    check("complete target" in too_big["error"], True, "oversized target")
    check([p for p in model.calls[previous:] if p[0] == "/api/generate"], [], "no invalid generation")
    renewed = api("/doc/reindex", dict(args, **stamp(listing())))
    check(renewed["generationCalls"], 1, "retry only failed generation")
    api(f"/doc/delete/{source['ids'][0]}", method="DELETE")
    survivor = api("/doc/reindex", dict(args, **stamp(listing())))
    check(survivor["passages"][0]["coverage"], "partial", "deleted part excluded")
    check(survivor["generationCalls"], 1, "invalidated cached description")
    check("retired" in prompts(model, "generate")[-1], False, "no retired text used for generation")
    updated = api("/doc/reindex", dict(args, **stamp(listing()), contextMode="metadata"))
    check(updated["ids"], source["ids"][1:], "deleted sibling stays retired")


def jobs(c):
    api, check, model = c.api, c.expect, c.model
    listing = lambda: api("/doc/list?details=1")
    source = api("/doc/insert", dict(title="Wheat", text=" ".join(["area"]*251), contextMode="metadata"))
    args = dict(stamp(source), documentId=source["documentId"], contextMode="generated", **{"async": True})
    before = listing()
    api("/doc/reindex", args, session=None, status=400)

    def finish(path, code=200):
        for _ in range(100):
            result = api(path, status=(202, code))
            if result.get("status") not in ("running", "cancelling"):
                return result
            time.sleep(.02)
        raise AssertionError("job did not finish")

    for action in ("cancel", "conflict", "commit"):
        query = dict(question="Wheat", retrieval="hybrid")
        prior = api("/doc/search", query)
        check(sorted(prior["comparison"]["bm25"]), sorted(d["id"] for d in before["documents"]),
              "old metadata is searchable")
        model.pause = "context"
        model.paused.clear()
        model.resume.clear()
        start = len(prompts(model, "generate"))
        pending = api("/doc/reindex", args, status=202)
        path = "/doc/reindex/"+pending["jobId"]
        try:
            check(model.paused.wait(10), True, "worker reached generator")
            check(api(path, status=202)["status"], "running", "off-lock poll")
            api(path, session=B, status=404)
            api(path, {}, method="DELETE", session=B, status=404)
            api("/doc/reindex", args, status=409)
            api("/doc/insert", dict(title="Other", text="busy", contextMode="generated"), status=503)
            check(listing(), before, "prior view while generating")
            check(api("/doc/search", query), prior, "unchanged dense and BM25 results during rebuild")
            if action == "cancel":
                check(api(path, {}, method="DELETE", status=202)["status"], "cancelling", "accepted cancel")
            if action == "conflict":
                api(f"/doc/delete/{source['ids'][1]}", method="DELETE")
        finally:
            model.resume.set()
        result = finish(path, 409 if action == "conflict" else 200)
        check(len(prompts(model, "generate"))-start, 1, "stopped between chunks")
        if action == "cancel":
            check(result["status"], "cancelled", "cancelled")
            check(listing(), before, "cancelled job left old revision")
        elif action == "conflict":
            check("error" in result, True, "job conflict")
            before = listing()
            check(len(before["documents"]), 1, "stale job did not restore deletion")
            args.update(stamp(before))
        else:
            check(result["status"], "completed", "job committed")
            check(result["revision"], before["revision"]+1, "one revision")
            api(f"/doc/delete/{source['ids'][0]}", method="DELETE")
            finish(path, 409)


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    for case, hosted, window in [(metadata, True, 4096), (metadata, False, 0),
                                 (generated, False, 4096), (failures, False, 4096), (jobs, False, 4096)]:
        provider = PausedProvider if case == jobs else ContextProvider
        with fixture_server(binary, hosted, provider=provider, context_window=window) as (port, model):
            # A three-chunk import can make eleven successive loopback requests.
            contract = Contract(port, model, timeout=30)
            case(contract)
            print(f"PASS {case.__name__} hosted={hosted} ({contract.checks} checks, {contract.requests} requests)")
