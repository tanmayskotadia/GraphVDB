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
    view = api("/items?versioned=1")
    items, demo = view["items"], view["demo"]
    assert status["demoDims"] == demo["dimension"] and len(items) == status["demoCount"]
    assert all(len(item["embedding"]) == demo["dimension"] for item in items)
    if items:
        k = min(3, len(items), demo["maxK"])
        query = f"sourceId={items[0]['id']}&metric=euclidean&k={k}"
        methods = api("/benchmark?"+query)["methods"]
        reference = next(m for m in methods if m["algo"]=="bruteforce")["results"]
        assert len(reference) == k and reference[0]["distance"] == 0
        for method in methods:
            if method.get("buildRequired"):
                continue  # Don't trigger a large index build during a smoke test.
            assert method.get("status") != "error", method
            if method["exact"]:
                assert method["results"] == reference
    marker = api("/insert", {"metadata":"Setup test", "category":demo["encoder"]["groups"][0]["id"],
                             "instanceId":view["instanceId"], "revision":view["revision"],
                             "embedding":items[0]["embedding"] if items else [1]*demo["dimension"]})["id"]
    try:
        assert len(api("/items")) == len(items) + 1
        if hosted:
            assert all(row["id"] != marker for row in api("/items", key=other))
    finally:
        stamp = f"instanceId={view['instanceId']}&revision={view['revision']+1}"
        assert api(f"/delete/{marker}?{stamp}", method="DELETE")["ok"]
    if not ai:
        return
    assert status["ollamaAvailable"]
    sample = api("/doc/insert", {"title": "VectorDB smoke test",
        "text": "All Project Lanternbay planning meetings take place in the Bluebird 47 meeting room."})
    try:
        assert sample["dims"] > 0 and sample["chunks"] == 1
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
