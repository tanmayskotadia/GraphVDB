"""The hosted Python adapter must pass the real template and token counts through."""
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"deploy/aws/sagemaker"))
import serve


def main():
    request = dict(model="llama3.2:1b", prompt="test")
    reply = dict(model=request["model"], done=True, done_reason="stop", response="{}",
                 prompt_eval_count=173, eval_count=2)
    with patch.object(serve, "ollama", return_value=dict(reply, context=[123])) as call:
        assert serve.invoke(request) == {"response": "{}"}
        assert call.call_args.args[1]["options"] == serve.options
        for operation, limit in (("measure", 1), ("extract", 96)):
            assert serve.invoke(dict(request, grounded=operation)) == reply
            path, body = call.call_args.args
            assert path == "generate" and body["prompt"] == request["prompt"]
            assert not body.get("raw") and not body["shift"] and not body["truncate"]
            assert body["format"] == "json" and not body["stream"]
            assert body["options"] == dict(serve.options, temperature=0, num_gpu=0, num_predict=limit)
            assert body["options"]["num_ctx"] == 2048
        for invalid in (dict(grounded="general"), dict(grounded="measure", model="nomic-embed-text"),
                        dict(grounded="extract", prompt="x"*32001)):
            try:
                serve.invoke(dict(request, **invalid))
            except ValueError:
                continue
            raise AssertionError("invalid hosted input accepted")
        assert call.call_count == 3
        for invalid in (dict(done=False), dict(done_reason="length"), dict(model="other"), dict(response=" ")):
            call.return_value = dict(reply, **invalid)
            try:
                serve.invoke(request)
            except RuntimeError:
                continue
            raise AssertionError("incomplete general response accepted")
        call.side_effect = HTTPError("", 400, "over budget", {}, None)
        assert serve.invoke(dict(request, grounded="measure")) == {"status": "source_only"}
    print("PASS hosted CPU template, output reservation, character cap and legacy response")


if __name__ == "__main__":
    main()
