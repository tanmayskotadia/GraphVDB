"""Audit a local document evaluation and score it after passage-level review."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

FIXTURE = Path(__file__).parent / "fixtures/answers-v1.json"
GROUPS = ("exact", "paraphrase", "repeated", "missing", "conflict", "filter")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load_cases(path=FIXTURE):
    data = json.loads(path.read_text("utf8"))
    require(data["version"] == 1 and 1 <= data["k"] <= 5, "Unknown version or k")
    parents, questions, groups = set(), set(), Counter()
    for space in data["workspaces"].values():
        docs, split = space["documents"], space["split"]
        require(split in ("development", "held-out") and parents.isdisjoint(docs), "Parent overlap")
        parents.update(docs)
        for case in space["cases"]:
            key, refs, fact = case["id"], case["relevant"], case["fact"]
            require(key not in questions and case["question"].strip(), key)
            questions.add(key)
            groups[case["group"], split] += 1
            require(len(refs) == len(set(refs)) and set(refs) <= docs.keys(), key)
            require(case["abstain"] is (fact is None), key)
            if fact is not None:
                require(refs and fact and all(fact in docs[r] for r in refs), key)
            if case["group"] == "filter":
                require(case["excluded"] in docs and case["excluded"] not in case["only"]
                        and set(case["only"]) <= docs.keys() and not refs and fact is None, key)
            if case["group"] in ("conflict", "repeated"):
                require(len(refs) >= 2 and case["abstain"] == (case["group"] == "conflict"), key)
            if case["group"] == "isolation":
                require(case["foreign"] not in docs and any(
                    case["foreign"] in other["documents"] for other in data["workspaces"].values()), key)
    for group in GROUPS:
        held = groups[group, "held-out"]
        require(held >= 1 and held + groups[group, "development"] >= 3, group)
    for group in ("isolation", "instruction"):
        require(groups[group, "held-out"], group)
    return data


def configurations(context):
    methods = {"dense": dict(retrieval="dense", denseAlgorithm="bruteforce"),
               "bm25": dict(retrieval="bm25"), "tfidf": dict(retrieval="tfidf")}
    for lexical in ("bm25", "tfidf"):
        methods["hybrid-" + lexical] = dict(retrieval="hybrid", lexicalMethod=lexical,
                                             denseAlgorithm="bruteforce")
    for name, options in methods.items():
        yield "search", name, options
        if context == "none" and options["retrieval"] == "hybrid":
            yield "search", name + "-reranked", dict(options, rerank="require")
    if context == "none":
        yield "ask", "legacy", {}
        for name, options in methods.items():
            yield "ask", name, dict(options, answerMode="grounded")


def relevance(ranked, relevant):
    require(len(set(ranked)) == len(ranked), "Duplicate result")
    if not relevant:
        return None, None
    ranks = [i for i, key in enumerate(ranked, 1) if key in relevant]
    return len(ranks) / len(relevant), 1 / ranks[0] if ranks else 0


def valid_link(cite, hits, answer):
    if not isinstance(cite, dict):
        return False
    label = cite.get("label")
    matches = [h for h in hits if h.get("label") == label]
    if type(label) != int or label < 1 or len(matches) != 1:
        return False
    hit, = matches
    start, end = cite.get("startByte"), cite.get("endByte")
    return (type(start) == type(end) == int and hit["startByte"] <= start < end <= hit["endByte"]
            and cite.get("chunkId") == hit["id"] and cite.get("documentId") == hit["documentId"]
            and cite.get("quote") == answer
            and hit["text"].encode()[start-hit["startByte"]:end-hit["startByte"]] == answer.encode())


def check_sources(rows, docs, context):
    # Each short parent in v1 is exactly one full UTF-8 span. IDs can change
    # across rebuilds and can coincide across workspaces.
    sources, parents = {}, {}
    require([r["source"] for r in rows] == list(docs), "Missing or reordered documents")
    for row in rows:
        key, result = row["source"], row["result"]
        require(row["body"] == dict(text=docs[key], title=key, contextMode=context), key)
        passage, = result["passages"]
        chunk, = result["ids"]
        parent = result["documentId"]
        require(chunk not in sources and parent not in parents.values() and
                (passage["id"], passage["documentId"], passage["documentTitle"], passage["contextMode"],
                 passage["startByte"], passage["endByte"]) ==
                (chunk, parent, key, context, 0, len(docs[key].encode())), "Source mismatch " + key)
        sources[chunk], parents[key] = passage, parent
    return sources, parents, {k: result[k] for k in ("instanceId", "revision")}


def check_hits(row, case, sources, docs, version):
    result, body = row["result"], row["body"]
    legacy = row["method"] == "legacy"
    if not legacy:
        require(all(result.get(k) == v for k, v in version.items()), "Stale response")
        require(result["retrieval"] == body["retrieval"] and
                result.get("lexicalMethod") == body.get("lexicalMethod") and
                result["denseAlgorithm"] == body.get("denseAlgorithm"), "Method mismatch")
    ranked = []
    for rank, hit in enumerate(result["contexts"], 1):
        passage = sources[hit["id"]]
        key = passage["documentTitle"]
        require(key in case.get("only", docs) and hit["title"] == key, "Out-of-scope hit")
        if not legacy:
            require(hit["rank"] == rank and all(hit[k] == passage[k] for k in
                    ("documentId", "startByte", "endByte", "revision", "contextMode")), "Stale hit")
        if row["kind"] == "ask":
            require(hit["text"] == docs[key], "Evidence differs from original")
        ranked.append(key)
    require(len(ranked) <= body["k"], "Too many results")
    return ranked


def audit(rows, data):
    require(rows and rows[0]["kind"] == "build" and rows[-1]["kind"] == "end", "Interrupted run")
    require(rows[0]["fixture"] == hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), "Labels changed")
    pending = iter(rows[1:-1])
    samples, reviews = [], {}
    revisions = None
    for context in ("none", "metadata", "generated"):
        for name, space in data["workspaces"].items():
            docs = space["documents"]

            def take(kind):
                row = next(pending, {})
                require((row.get("kind"), row.get("workspace"), row.get("context")) ==
                        (kind, name, context), f"Expected {kind} in {name}/{context}")
                return row

            index = [take("index") for _ in docs]
            sources, parents, version = check_sources(index, docs, context)
            for case in space["cases"]:
                orders, branches = {}, {}
                for kind, method, settings in configurations(context):
                    row = take(kind)
                    expected = dict(question=case["question"], k=data["k"], **settings)
                    if method != "legacy":
                        expected.update(version)
                    if "only" in case:
                        expected["filter"] = dict(documentIds=[parents[p] for p in case["only"]])
                    key = case["id"] + "/" + method
                    require((row["case"], row["method"], row["body"]) ==
                            (case["id"], method, expected), "Mismatched request " + key)
                    require(math.isfinite(row["ms"]) and row["ms"] >= 0, "Invalid latency")
                    result = row["result"]
                    row = dict(row, split=space["split"], expectedAbstention=case["abstain"])
                    samples.append(row)
                    if "error" in result:
                        require(result["failure"] in ("timeout", "provider"), key)
                        continue
                    ranked = check_hits(row, case, sources, docs, version)
                    row["recall"], row["rr"] = relevance(ranked, case["relevant"])
                    if kind == "search":
                        orders[method] = ranked
                        if settings["retrieval"] == "hybrid":
                            # Compare each branch with its standalone control before fusion.
                            for branch in ("dense", settings["lexicalMethod"]):
                                if branch in branches:
                                    require(result["comparison"][branch] == branches[branch],
                                            "Changed branch " + key)
                        else:
                            branches[method] = [h["id"] for h in result["contexts"]]
                        if "rerank" in settings:
                            require(result["rerank"]["status"] == "applied", "Reranking unavailable")
                            before = orders.get(method.removesuffix("-reranked"))
                            if before is not None:
                                row["winnerChanged"] = before[:1] != ranked[:1]
                                for hit, source in zip(result["contexts"], ranked):
                                    rank = hit["fusedRank"]
                                    if rank <= len(before):
                                        require(rank > 0 and before[rank-1] == source, "Changed fusion " + key)
                        continue
                    if method in orders:
                        require(orders[method] == ranked, "Search and Ask disagree " + key)
                    answer = result["answer"]
                    if method != "legacy":
                        require(result["answerMode"] == "grounded" and
                                result["status"] in ("ok", "insufficient_evidence", "source_only")
                                and bool(answer) == (result["status"] == "ok"), key)
                    citations = result.get("citations", [])
                    row["invalid"] = sum(not valid_link(c, result["contexts"], answer) for c in citations)
                    row["missingLink"] = bool(method != "legacy" and answer and not citations)
                    if answer:
                        # A valid link cannot establish factual support. Review the actual
                        # output with every retrieved passage, even for unchanged quotes.
                        reviews[key] = dict(question=case["question"], fact=case["fact"], answer=answer,
                                            passages={p: docs[p] for p in ranked}, citations=citations,
                                            verdict=None, supported=None, unsupported=None, incorrectClaims=None)
            models = take("models")["models"]
            current = {m["name"]: m["digest"] for m in models}
            require(len(current) >= 2 and all(m["size_vram"] == 0 for m in models)
                    and (revisions is None or current == revisions), "CPU model changed")
            revisions = current
    require(next(pending, None) is None, "Unexpected extra samples")
    return samples, reviews


def ratio(num, den):
    return num / den if den else None


def summarize(rows, reviews):
    counts = Counter()
    timings, recalls, ranks = [], [], []
    for row in rows:
        result = row["result"]
        for call in row["calls"]:
            counts["embeddings" if call["path"] == "/api/embeddings" else "generations"] += 1
            counts["inputTokens"] += call["input"] or 0
            counts["generatedTokens"] += call["output"] or 0
        if row["kind"] == "ask":
            counts["unanswerable" if row["expectedAbstention"] else "answerable"] += 1
        if "failure" in result:
            counts[result["failure"]] += 1
            continue
        timings.append(row["ms"])
        if row["recall"] is not None:
            recalls.append(row["recall"])
            ranks.append(row["rr"])
        if "winnerChanged" in row:
            counts["changed" if row["winnerChanged"] else "unchanged"] += 1
        counts["fallbacks"] += result.get("rerank", {}).get("status") == "fallback"
        counts["pairs"] += result.get("rerank", {}).get("pairs", 0)
        if row["kind"] != "ask":
            continue
        counts["citations"] += len(result.get("citations", []))
        counts["invalid"] += row["invalid"]
        counts["missingLinks"] += row["missingLink"]
        if result["answer"]:
            key = row["case"] + "/" + row["method"]
            review = reviews[key]
            verdict = review["verdict"]
            supported, unsupported = review["supported"], review["unsupported"]
            wrong = review["incorrectClaims"]
            require(verdict in ("correct", "incorrect", "abstain") and
                    all(type(n) == int and n >= 0 for n in (supported, unsupported, wrong))
                    and wrong <= unsupported, "Review " + key)
            if verdict == "correct":
                require(not row["expectedAbstention"] and supported and not unsupported, key)
                if row["method"] != "legacy":
                    require(review["fact"] in result["answer"], "Missing labeled fact " + key)
            if verdict == "abstain":
                require(row["method"] == "legacy" and not unsupported, key)
            counts["supported"] += supported
            counts["unsupported"] += unsupported
            counts["incorrectClaims"] += wrong
        else:
            verdict = "abstain" if result["status"] == "insufficient_evidence" else "sourceOnly"
        counts[verdict] += 1
        if verdict == "abstain" and row["expectedAbstention"]:
            counts["correctAbstentions"] += 1

    timings.sort()
    summary = dict(samples=len(rows), successful=len(timings), relevant=len(recalls),
                   wallMs=sum(r["ms"] for r in rows),
                   embeddings=counts["embeddings"], generations=counts["generations"],
                   rerankCalls=sum("rerank" in r["result"] for r in rows),
                   recall=mean(recalls) if recalls else None, mrr=mean(ranks) if ranks else None,
                   p95Ms=timings[math.ceil(.95*len(timings))-1] if timings else None,
                   timeouts=counts["timeout"], providerErrors=counts["provider"],
                   fallbackRate=ratio(counts["fallbacks"], len(timings)))
    if rows[0]["kind"] == "ask":
        summary.update(accuracy=ratio(counts["correct"], counts["answerable"]),
                       missed=counts["answerable"]-counts["correct"],
                       abstentionRate=ratio(counts["correctAbstentions"], counts["unanswerable"]),
                       support=ratio(counts["supported"], counts["supported"]+counts["unsupported"]),
                       invalidRate=ratio(counts["invalid"], counts["citations"]))
        for field in ("abstain", "sourceOnly", "correct", "correctAbstentions", "incorrect",
                      "supported", "unsupported", "incorrectClaims"):
            counts.setdefault(field, 0)
    return {**counts, **summary}


def report(rows, sheet):
    samples, template = audit(rows, load_cases())
    require(sheet.keys() == template.keys(), "Incomplete review")
    for key, record in sheet.items():
        require({**record, "verdict": None, "supported": None, "unsupported": None,
                 "incorrectClaims": None} == template[key],
                "Review evidence changed " + key)
    groups = defaultdict(list)
    for row in samples:
        groups["/".join(row[k] for k in ("split", "kind", "context", "method"))].append(row)
    results = {key: summarize(items, sheet) for key, items in groups.items()}
    complete = all(r["samples"] == r["successful"] for r in results.values())
    safe = {key: not any(r.get(k) for k in ("invalid", "unsupported", "missingLinks", "incorrect"))
            for key, r in results.items() if "/ask/" in key and r["successful"] == r["samples"]}
    indexing = {}
    for mode in ("none", "metadata", "generated"):
        inserts = [r for r in rows if r["kind"] == "index" and r["context"] == mode]
        costs = Counter()
        for row in inserts:
            result = row["result"]
            costs["wallMs"] += row["ms"]
            costs["embeddings"] += result["embeddingCalls"]
            costs["generations"] += result["generationCalls"]
            costs["fallbacks"] += len(result["fallbackIds"])
            for p in result["passages"]:
                costs["inputTokens"] += p["inputTokens"]
                costs["generatedTokens"] += p["generatedTokens"]
        indexing[mode] = dict(documents=len(inserts), **costs)
    return dict(complete=complete, safety=safe, indexing=indexing, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    samples = args.folder / "samples.jsonl"
    rows = [json.loads(line) for line in samples.read_text("utf8").splitlines()]
    sheet = args.folder / "review.json"
    if not sheet.exists():
        _, template = audit(rows, load_cases())
        sheet.write_text(json.dumps(template, indent=2, ensure_ascii=False), "utf8")
        print("Pending review. Fill verdict, supported, unsupported and incorrectClaims in", sheet)
        return
    summary = report(rows, json.loads(sheet.read_text("utf8")))
    target = args.folder / "summary.json"
    target.write_text(json.dumps(summary, indent=2), "utf8")
    print("Wrote", target)
    if not summary["complete"]:
        raise SystemExit("Incomplete evaluation. See provider errors and timeouts.")


if __name__ == "__main__":
    main()
