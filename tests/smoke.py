"""Opt-in live smoke test. --ai makes billable calls on a cloud deployment."""
import argparse
import json
from secrets import token_hex
from time import monotonic
from urllib.request import Request, urlopen


def run(base, ai):
    session, other = token_hex(16), token_hex(16)
    hosted = base.startswith("https://")

    def api(path, data=None, key=session, method=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(base.rstrip("/") + path, body, {
            "Content-Type": "application/json", "X-VectorDB-Session": key
        }, method=method)
        start = monotonic()
        with urlopen(req, timeout=210) as response:
            result = json.load(response)
        print(path.split("?")[0], round(monotonic() - start, 2), "s", flush=True)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(result["error"])
        return result

    assert api("/healthz")["ok"]
    status = api("/status")
    print("Provider", status["provider"], flush=True)
    items = api("/items")
    assert len(items) >= 20
    vector = ",".join(map(str, items[0]["embedding"]))
    for algo in ["hnsw", "bruteforce", "kdtree"]:
        hits = api(f"/search?v={vector}&algo={algo}&k=3")["results"]
        assert len(hits) == 3 and hits[0]["distance"] < 0.001
    marker = api("/insert", {"metadata": "Setup test", "category": "cs",
                             "embedding": items[0]["embedding"]})["id"]
    try:
        assert len(api("/items")) == len(items) + 1
        if hosted:
            assert all(row["id"] != marker for row in api("/items", key=other))
    finally:
        assert api(f"/delete/{marker}", method="DELETE")["ok"]
    if not ai:
        return
    assert status["ollamaAvailable"]
    sample = api("/doc/insert", {"title": "VectorDB smoke test",
        "text": "All Project Lanternbay planning meetings take place in the Bluebird 47 meeting room."})
    try:
        assert sample["dims"] == 768 and sample["chunks"] == 1
        if hosted:
            assert api("/doc/list", key=other) == []
        answer = api("/doc/ask", {"question": "Which room hosts the Project Lanternbay planning meetings? Give just the room name and number.", "k": 1})
        assert answer["contexts"][0]["id"] == sample["ids"][0]
        assert "bluebird" in answer["answer"].lower() and "47" in answer["answer"]
        print("Verified answer with", answer["model"], flush=True)
    finally:
        for i in sample["ids"]:
            assert api(f"/doc/delete/{i}", method="DELETE")["ok"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--ai", action="store_true")
    options = parser.parse_args()
    run(options.base, options.ai)
