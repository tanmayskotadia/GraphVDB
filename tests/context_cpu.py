"""Opt-in Phase 13 comparison on installed local CPU models and synthetic notes."""
import argparse
from pathlib import Path

from hybrid_cpu import check_cpu, local_models, request
from phase00 import vector_server


def compare(port, model_port):
    status = request(port, "/status")
    assert status["provider"] == "Ollama" and status["ollamaAvailable"]
    config = request(port, "/items?versioned=1")["demo"]["documents"]
    text = "It rose by 12%."
    examples = [("Orion wheat harvest", "wheat harvest"), ("Orion railway traffic", "railway traffic")]
    documents = []
    for mode in config["contextModes"]:
        name = mode["value"]
        calls = 0
        ms = 0
        for i, (title, _) in enumerate(examples):
            if i == len(documents):
                result = request(port, "/doc/insert", dict(title=title, text=text, contextMode=name))
                documents.append(result["documentId"])
            else:
                view = request(port, "/doc/list?details=1")
                result = request(port, "/doc/reindex", dict(instanceId=view["instanceId"], revision=view["revision"],
                                                           documentId=documents[i], contextMode=name))
            row, = result["passages"]
            assert result["ids"] == [documents[i]] and row["contextMode"] == name
            calls += result["generationCalls"]
            ms += result["indexingMs"]
            print(name, title, row)
            if name == "generated":
                assert row["inputTokens"] + 64 <= row["contextWindow"]
                assert 0 < row["generatedTokens"] <= 64 and row["coverage"] == "full"
                assert row["modelRevision"] and row["prefix"]
                check_cpu(model_port, status["genModel"])
        check_cpu(model_port, status["embedModel"])
        assert calls == (len(examples) if name == "generated" else 0)
        print(name, "indexing ms", round(ms, 2), "generation calls", calls, "embeddings", len(examples))
        for method in ("dense", "bm25", "tfidf", "hybrid"):
            ranks = []
            for expected, (_, question) in zip(documents, examples):
                response = request(port, "/doc/search", dict(question=question, retrieval=method, k=len(examples)))
                ids = [hit["id"] for hit in response["contexts"]]
                print(name, method, question, ids)
                ranks.append(ids.index(expected)+1 if expected in ids else None)
            print(name, method, "first relevant ranks", ranks, "recall@1", ranks.count(1)/len(ranks))
    assert len(documents) == 2 and name == "generated"
    view = request(port, "/doc/list?details=1")
    assert len(set(row["prefix"] for row in view["documents"])) == 2
    assert all(row["preview"] == text for row in view["documents"])
    again = request(port, "/doc/reindex", dict(instanceId=view["instanceId"], revision=view["revision"],
                                               documentId=documents[0], contextMode=name))
    assert again["generationCalls"] == 0 and again["passages"][0]["cached"]
    print("PASS real CPU, identical statements, raw, metadata and generated retrieval, cache")

    # This document exceeds the conservative byte budget. Each individual
    # target still fits, including the output allowance and label.
    text = "\n".join(f"Annual agricultural production measurements for district {i} increased."
                     for i in range(65))
    long_doc = request(port, "/doc/insert", dict(title="County harvest", text=text, contextMode="generated"))
    assert long_doc["generationCalls"] == long_doc["chunks"] > 1
    for row in long_doc["passages"]:
        print("CPU long passage", row)
        assert row["coverage"] == "partial" and row["contextMode"] == "generated"
        assert row["inputTokens"] + 64 <= row["contextWindow"] and 0 < row["generatedTokens"] <= 64
        source = request(port, f"/doc/source/{row['id']}?instanceId={long_doc['instanceId']}&revision={long_doc['revision']}")
        assert source["text"] == text.encode()[row["startByte"]:row["endByte"]].decode()
    check_cpu(model_port, status["genModel"])
    print("PASS real CPU, partial source coverage and original spans", long_doc["chunks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    if not __debug__:
        parser.error("Run with assertions enabled")
    with local_models() as model, vector_server(parser.parse_args().binary.resolve(),
                                               model_port=model, context_window=4096) as server:
        compare(server, model)
