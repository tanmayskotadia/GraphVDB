"""Pinned English pair classifier. Only the explicit download command uses the network."""
import hashlib
import json
import time
from pathlib import Path
from threading import Timer
from urllib.request import urlopen


MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "onnx/model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
}
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "build/reranker/model"
BATCH_SIZE = 4


def verify(path, expected):
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / Path(name).name
        if not path.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            path.write_bytes(data)
        verify(path, digest)
        print("Verified", name, digest)


class CrossEncoder:
    model_id = MODEL
    revision = REVISION

    def __init__(self, folder):
        for name, digest in FILES.items():
            verify(folder / Path(name).name, digest)

        import onnxruntime as ort
        from tokenizers import Tokenizer

        config = json.loads((folder / "config.json").read_bytes())
        tokens = json.loads((folder / "tokenizer_config.json").read_bytes())
        self.limit = min(config["max_position_embeddings"], tokens["model_max_length"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.pad_id = config["pad_token_id"]

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.providers = self.session.get_providers()
        self.device = ort.get_device()
        if self.providers != ["CPUExecutionProvider"] or self.device != "CPU":
            raise RuntimeError("Use the CPU-only ONNX Runtime package")

    def inputs(self, pairs):
        import numpy as np

        if not 1 <= len(pairs) <= BATCH_SIZE:
            raise ValueError("Invalid model batch size")
        # Keep the tokenizer's BERT pair layout. Slice just the passage, retaining
        # its final separator without building every possible overflow window.
        encoded = self.tokenizer.encode_batch(pairs)
        shape = (len(encoded), min(self.limit, max(map(len, encoded))))
        ids = np.full(shape, self.pad_id, dtype=np.int64)
        mask = np.zeros(shape, dtype=np.int64)
        types = np.zeros(shape, dtype=np.int64)
        info = []
        for i, e in enumerate(encoded):
            length = min(len(e), self.limit)
            # The last retained content token must belong to the second sequence.
            sequences = e.sequence_ids
            if sequences[1] != 0 or sequences[length-2] != 1:
                raise ValueError("A complete question and passage token must fit")
            token_ids, type_ids = e.ids, e.type_ids
            ids[i, :length] = token_ids[:length-1] + [token_ids[-1]]
            types[i, :length] = type_ids[:length-1] + [type_ids[-1]]
            mask[i, :length] = 1
            info.append(dict(tokens=length, truncated=len(e) > length))
        return dict(input_ids=ids, attention_mask=mask, token_type_ids=types), info

    def predict(self, pairs, deadline=None):
        import numpy as np
        import onnxruntime as ort

        inputs, info = self.inputs(pairs)
        options = ort.RunOptions()
        timer = None
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("Scoring deadline expired")
            timer = Timer(remaining, setattr, args=(options, "terminate", True))
            timer.start()
        try:
            logits, = self.session.run(["logits"], inputs, options)
        finally:
            if timer:
                timer.cancel()
        if logits.shape != (len(pairs), 1) or not np.isfinite(logits).all():
            raise RuntimeError("Invalid classifier output")
        return [dict(score=float(row[0]), **details) for row, details in zip(logits, info, strict=True)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and verify the pinned CPU model")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    download(parser.parse_args().model_dir)
