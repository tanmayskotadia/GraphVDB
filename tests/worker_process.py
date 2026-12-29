"""Fault injection stays in the test process, outside the worker protocol."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers/fixture"))
from server import Fixture, serve


class Controlled(Fixture):
    def execute(self, request):
        op = request["op"]
        with (self.root/"calls").open("a") as log:
            print(json.dumps(request), file=log)
        control = self.root/"fault"
        mode = control.read_text() if control.exists() else ""
        if mode == "pause-"+op:
            (self.root/"paused").touch()
            stop = time.monotonic()+10
            while not (self.root/"resume").exists() and time.monotonic() < stop:
                time.sleep(.01)
        if op == "search" and mode == "crash":
            os._exit(9)
        reply = super().execute(request)
        if op in ("capabilities", "status"):
            if mode == "bad-handle":
                reply["active"] = None
            if mode == "changed-exact":
                reply["capabilities"]["exact"] = False
            if mode == "space":
                reply["capabilities"]["freeBytes"] = 0
            if mode == "device":
                reply["capabilities"]["device"] = "unsupported"
            if mode in ("memory","scratch"):
                limits = reply["capabilities"]["limits"].copy()
                limits[mode+"Bytes"] = 1
                reply["capabilities"]["limits"] = limits
            if mode == "limits":
                reply["capabilities"]["limits"] = dict(reply["capabilities"]["limits"], maxDimension=1)
        if op == "search":
            if mode == "late":
                time.sleep(1)
            if mode == "extra":
                reply["ids"] = [42, 666]
            if mode == "wrong-set":
                reply["rows"][0] = 1
            if mode == "unknown":
                reply["rows"][0] = request["manifest"]["count"]
            if mode == "duplicate":
                reply["rows"][1] = reply["rows"][0]
            if mode == "nonfinite":
                reply["scores"][0] = float("inf")
            if mode == "negative":
                reply["scores"][0] = -1
            if mode == "units":
                reply["scoreKind"] = "cosine"
            if mode == "request":
                reply["requestId"] = "previous"
            if mode == "order":
                reply["rows"].reverse()
                reply["scores"] = [0, 1]
            if mode in ("dimension", "buildId", "revision", "instanceId", "settings", "metric"):
                reply["manifest"] = dict(request["manifest"], **{mode: "wrong"})
        return reply


if __name__ == "__main__":
    serve(Controlled(Path(sys.argv[1])), int(sys.argv[2]))
