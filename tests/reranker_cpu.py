"""Opt-in acceptance test. Run with the isolated worker interpreter and local model."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from reranker_api import QUESTION, ROOT, TEXTS, TITLE, application, exercise
from model import DEFAULT_DIR, FILES, MODEL, REVISION, CrossEncoder


def check_inputs(folder):
    from tokenizers import Tokenizer

    model = CrossEncoder(folder)
    reference = Tokenizer.from_file(str(folder / "tokenizer.json"))
    maximum = model.limit - reference.num_special_tokens_to_add(True) - 1
    boundary = "a " * maximum
    pairs = [(QUESTION, TITLE + "\n" + TEXTS[1]),
             ("Where is Zürich?", "Travel\n" + "word " * 2000),
             (boundary, "one"), (boundary, "one two")]
    inputs, info = model.inputs(pairs)
    assert [item["truncated"] for item in info] == [False, True, False, True]
    reference.enable_padding(pad_id=model.pad_id)
    reference.enable_truncation(max_length=model.limit, strategy="only_second")
    for i, encoded in enumerate(reference.encode_batch(pairs)):
        assert inputs["input_ids"][i].tolist() == encoded.ids
        assert inputs["token_type_ids"][i].tolist() == encoded.type_ids
        assert inputs["attention_mask"][i].tolist() == encoded.attention_mask
        assert info[i]["tokens"] == sum(encoded.attention_mask)
    for invalid in ([], pairs * 2, [(boundary + "a", "one")]):
        try:
            model.inputs(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid batch or oversized question accepted")
    print("PASS 14c full question, title, separators, padding and token types match only_second",
          maximum, "question tokens at boundary", info)

    # Hold one run until the worker signals cancellation on its own RunOptions.
    def wait_for_cancel(outputs, feed, options):
        end = time.monotonic() + 2
        while not options.terminate and time.monotonic() < end:
            time.sleep(0.005)
        assert options.terminate
        raise TimeoutError("cancelled")

    with patch.object(model.session, "run", side_effect=wait_for_cancel) as run:
        try:
            model.predict(pairs[:1], deadline=time.perf_counter() + 0.2)
        except TimeoutError:
            run.assert_called_once()
        else:
            raise AssertionError("inference continued past deadline")
    assert math.isfinite(model.predict(pairs[:1])[0]["score"])
    print("PASS 14c in-flight cancellation signal and fresh ONNX run after timeout")


def predict(info, query, rows, status=200, **extra):
    connection = HTTPConnection("127.0.0.1", info["port"], timeout=info["timeoutMs"] / 1000)
    try:
        connection.request("POST", "/score", json.dumps(dict(query=query, passages=rows, **extra)),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == status, response.status
        if status != 200:
            return
        result = json.load(response)
    finally:
        connection.close()
    scores = result["scores"]
    assert all(result[key] == info[key] for key in ("model", "revision", "device", "maxTokens"))
    assert result["batches"] == math.ceil(len(rows) / info["batchSize"])
    assert 0 < result["elapsedMs"] < info["timeoutMs"]
    assert [row["id"] for row in scores] == [row["id"] for row in rows]
    assert all(math.isfinite(row["score"]) and 0 < row["tokens"] <= info["maxTokens"] for row in scores)
    print(len(rows), "pairs", result)
    return scores


def check(info, binary):
    print("Loaded", json.dumps(info))
    assert info["model"] == MODEL and info["revision"] == info["tokenizerRevision"] == REVISION
    assert info["device"] == "CPU" and info["providers"] == ["CPUExecutionProvider"]
    assert info["maxTokens"] == 512 and info["batchSize"] == 4 and info["warmRssBytes"] > 0
    assert set(info["calibrationMs"]) == {"1", "4", "8"}
    assert 0 < info["timeoutMs"] == math.ceil(3 * max(info["calibrationMs"].values()))
    requirements = (ROOT / "reranker/requirements.txt").read_text().splitlines()
    for package, version in info["packages"].items():
        assert f"{package}=={version}" in requirements

    texts = [*TEXTS, "Tokyo is the capital of Japan.", "The library opens at noon."]
    rows = [dict(id=i, title=TITLE, text=text) for i, text in zip([17, 3, 42, 7], texts)]
    predict(info, "a " * 509, rows, status=400)
    predict(info, QUESTION, rows, status=504, deadlineMs=1)
    predict(info, QUESTION, [dict(id=1, text="x" * (128 * 1024))], status=413)
    single, = predict(info, QUESTION, [rows[1]])
    batch = predict(info, QUESTION, rows)
    assert max(batch, key=lambda row: row["score"])["id"] == 3
    assert math.isclose(single["score"], batch[1]["score"], abs_tol=1e-4)
    assert not any(row["truncated"] for row in batch)
    eight = rows + [dict(id=100+i, text="more words " * 500) for i in range(4)]
    other = predict(info, "What is the capital of Japan?", eight)
    assert max(other, key=lambda row: row["score"])["id"] == 42
    assert all(row["truncated"] and row["tokens"] == info["maxTokens"] for row in other[4:])
    with application(binary, info) as c:
        exercise(c)
        text = "Paris\t is the capital of France.\n" + "!" * 800
        key, = c.api("/doc/insert", dict(title=TITLE, text=text, contextMode="metadata"))["ids"]
        query = dict(question=QUESTION, retrieval="hybrid", rerank="require", filter=dict(documentIds=[key]))
        for route in ("/doc/search", "/doc/ask"):
            response = c.api(route, query)
            report = response["rerank"]
            assert all(report[key] == info[key] for key in ("model", "revision", "device", "maxTokens"))
            assert 0 < report["workerMs"] <= report["elapsedMs"]
            hit, = response["contexts"]
            assert (hit["fusedRank"], hit["rank"]) == (1, 1) and math.isfinite(hit["rerankScore"])
            c.expect((hit["id"], hit["rerankTokens"], hit["rerankTruncated"]),
                     (key, info["maxTokens"], True), "real worker truncation details")
        c.expect(hit["text"], text, "no truncation of original answer source")
        c.expect(text in c.model.calls[-1][1]["prompt"], True, "full text available for generation")
        print("PASS 14c real long pair on both routes, original answer text retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    if not __debug__:
        parser.error("Run without -O to enable assertions")
    args = parser.parse_args()
    check_inputs(args.model_dir)
    command = [sys.executable, ROOT / "reranker/worker.py", "--model-dir"]
    with TemporaryDirectory() as tmp:
        absent = subprocess.run([*command, tmp], capture_output=True)
        assert absent.returncode and b"FileNotFoundError" in absent.stderr and not absent.stdout
        folder = Path(tmp) / "model"
        folder.mkdir()
        for name in FILES:
            shutil.copyfile(args.model_dir / Path(name).name, folder / Path(name).name)
        tokenizer = folder / "tokenizer.json"
        tokenizer.write_bytes(b"{}")
        corrupt = subprocess.run([*command, folder], capture_output=True)
        assert corrupt.returncode and b"Checksum mismatch for tokenizer.json" in corrupt.stderr
        print("PASS missing model and corrupt tokenizer rejected")
        shutil.copyfile(args.model_dir / tokenizer.name, tokenizer)
        with subprocess.Popen([*command, folder], text=True, stdout=subprocess.PIPE) as worker:
            try:
                ready = worker.stdout.readline()
                if not ready:
                    raise RuntimeError("Worker failed to start. Check the isolated environment and model files.")
                # Make a second load impossible without touching the installed model.
                folder.rename(Path(tmp) / "offline")
                check(json.loads(ready), args.binary.resolve())
                assert worker.poll() is None
            finally:
                worker.terminate()
                worker.wait(timeout=10)
    print("PASS 14b real CPU cross-encoder, one worker for all requests")


if __name__ == "__main__":
    main()
