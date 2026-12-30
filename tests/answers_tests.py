"""Offline evaluation regressions. Use only the disposable rag_server and local doubles."""
import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from answers_cpu import measure, run_space
from answers_eval import FIXTURE, audit, configurations, load_cases, relevance, report, summarize, valid_link
from grounded_api import GroundedProvider
from rag_api import A, B, Contract, fixture_server


class Metrics(unittest.TestCase):
    def test_labels(self):
        data = load_cases()
        with TemporaryDirectory() as folder:
            fixture = Path(folder) / "bad.json"
            for change in ("parent", "fact", "split", "filter", "group"):
                spaces = load_cases()["workspaces"]
                east = spaces["east"]
                if change == "parent":
                    east["documents"]["parcel"] = "Another note."
                elif change == "fact":
                    east["cases"][0]["fact"] = "99"
                elif change == "split":
                    east["split"] = spaces["west"]["split"] = "development"
                elif change == "filter":
                    east["cases"][5]["only"].append("locker")
                else:
                    east["cases"].pop(0)
                fixture.write_text(json.dumps(dict(data, workspaces=spaces)), "utf8")
                with self.assertRaises(ValueError, msg=change):
                    load_cases(fixture)

    def test_ranks_and_latency(self):
        self.assertEqual(relevance([9, 1, 3], [1, 2, 3]), (2/3, .5))
        self.assertEqual(relevance([], [1]), (0, 0))
        self.assertEqual(relevance([1], []), (None, None))
        with self.assertRaises(ValueError):
            relevance([1, 1], [1])
        rows = [dict(kind="search", result={}, calls=[], ms=i, recall=None, rr=None)
                for i in range(100, 0, -1)]
        result = summarize(rows, {})
        self.assertEqual(result["p95Ms"], 95)
        self.assertIsNone(result["mrr"])

    def test_spans(self):
        text = "Café. Meet on Friday."
        answer = "Meet on Friday."
        hit = dict(id=8, documentId=2, label=1, text=text, startByte=0, endByte=len(text.encode()))
        cite = dict(label=1, documentId=2, chunkId=8, startByte=7, endByte=hit["endByte"], quote=answer)
        self.assertTrue(valid_link(cite, [hit], answer))
        for change in [dict(documentId=7), dict(label=3), dict(startByte=6), dict(chunkId=7),
                       dict(endByte=900), dict(quote="A generated prefix.")]:
            self.assertFalse(valid_link(dict(cite, **change), [hit], answer))
        self.assertFalse(valid_link(cite, [hit, hit], answer))

    def test_failures_are_not_abstentions(self):
        base = dict(kind="ask", calls=[], ms=1, expectedAbstention=True, recall=None, rr=None,
                    invalid=0, missingLink=False)
        rows = [dict(base, result=dict(answer="", status=status))
                for status in ("insufficient_evidence", "source_only")]
        for failure in (TimeoutError(), RuntimeError("503")):
            with patch("answers_cpu.request", side_effect=failure):
                rows.append(dict(base, **measure(0, SimpleNamespace(), "/doc/ask", {})))
        result = summarize(rows, {})
        self.assertEqual(result["abstentionRate"], .25)
        self.assertEqual((result["timeouts"], result["providerErrors"], result["sourceOnly"]), (1, 1, 1))
        for key in ("accuracy", "support", "invalidRate"):
            self.assertIsNone(result[key])

    def test_answer_denominators(self):
        row = dict(kind="ask", case="question", method="legacy", expectedAbstention=False,
                   ms=2, calls=[], recall=1, rr=.5, missingLink=False, invalid=1,
                   result=dict(answer="A claim and an invention.", citations=[{}, {}]))
        review = {"question/legacy": dict(verdict="incorrect", supported=1,
                                          unsupported=1, incorrectClaims=1)}
        result = summarize([row], review)
        self.assertEqual((result["support"], result["invalidRate"]), (.5, .5))
        self.assertEqual((result["accuracy"], result["missed"], result["incorrectClaims"]), (0, 1, 1))
        self.assertIsNone(result["abstentionRate"])
        review["question/legacy"]["verdict"] = "correct"
        with self.assertRaises(ValueError):
            summarize([row], review)


class Routes(unittest.TestCase):
    def test_isolation(self):
        spaces = load_cases()["workspaces"]
        case = next(c for c in spaces["east"]["cases"] if c["group"] == "isolation")
        with fixture_server(BINARY, True, provider=GroundedProvider) as (port, model):
            api = Contract(port, model).api
            for session, text in [(A, spaces["east"]["documents"]["memo"]),
                                  (B, spaces["west"]["documents"][case["foreign"]])]:
                doc = api("/doc/insert", dict(title="Notice", text=text), session=session)
                self.assertEqual(doc["ids"], [1])
            for kind, method, options in configurations("none"):
                if "rerank" in options:
                    continue  # The hosted gateway has no pair scorer.
                body = dict(question=case["question"], k=3, **options)
                for session, expected in [(A, "east"), (B, "west")]:
                    reply = api("/doc/" + kind, body, session=session)
                    for hit in reply["contexts"]:
                        if kind == "ask":
                            self.assertIn(hit["text"], spaces[expected]["documents"].values())
                    if method in ("bm25", "tfidf"):
                        self.assertEqual(len(reply["contexts"]), int(session == B))
                    if session == A and kind == "ask" and method != "legacy":
                        self.assertEqual(reply["status"], "insufficient_evidence")

    def test_matrix_and_review(self):
        data = load_cases()
        rows = [dict(kind="build", fixture=hashlib.sha256(FIXTURE.read_bytes()).hexdigest())]
        for context in ("none", "metadata", "generated"):
            for name, space in data["workspaces"].items():
                with fixture_server(BINARY, False, provider=GroundedProvider, context_window=4096) as (port, _):
                    with redirect_stdout(io.StringIO()):
                        run_space(port, SimpleNamespace(), name, space, context, data["k"],
                                  lambda **row: rows.append(row))
                rows.append(dict(kind="models", workspace=name, context=context,
                                 models=[dict(name=m, size_vram=0, digest="stub") for m in ("a", "b")]))
        rows.append(dict(kind="end"))
        samples, sheet = audit(rows, data)
        self.assertEqual(len(samples), 460)
        with self.assertRaises(ValueError):
            report(rows, sheet)
        for entry in sheet.values():
            entry.update(verdict="incorrect", supported=0, unsupported=1, incorrectClaims=0)
        result = report(rows, sheet)
        self.assertTrue(result["complete"])
        self.assertFalse(result["safety"]["held-out/ask/none/legacy"])
        self.assertEqual(result["indexing"]["generated"]["generations"], 25)
        hybrid = next(r for r in rows if r.get("method") == "hybrid-tfidf")
        with patch.dict(hybrid["result"]["comparison"], dense=[]):
            with self.assertRaisesRegex(ValueError, "Changed branch"):
                audit(rows, data)
        with patch.dict(hybrid["body"], k=5):
            with self.assertRaisesRegex(ValueError, "Mismatched request"):
                audit(rows, data)
        for damaged in (rows[:-1], rows[:9]+rows[10:], rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                audit(damaged, data)
        sheet[next(iter(sheet))]["answer"] = "Changed"
        with self.assertRaises(ValueError):
            report(rows, sheet)
        rows[1]["result"]["passages"][0]["endByte"] -= 1
        with self.assertRaises(ValueError):
            audit(rows, data)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
