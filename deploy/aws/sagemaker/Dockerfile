FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm AS models
RUN apt-get update && apt-get install -y --no-install-recommends curl zstd ca-certificates
RUN curl -fsSL --retry 4 https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-linux-amd64.tar.zst -o /tmp/ollama.tar.zst \
 && echo "af4d3fd9162092b20626fcf1c28903d45fffe4b32a58a10343121467122a802d  /tmp/ollama.tar.zst" | sha256sum -c - \
 && tar --zstd -xf /tmp/ollama.tar.zst -C /usr --exclude='*cuda*' --exclude='*vulkan*' --exclude='*rocm*' \
 && rm /tmp/ollama.tar.zst
ENV OLLAMA_MODELS=/models OLLAMA_NO_CLOUD=1
RUN set -eu; ollama serve >/tmp/ollama.log 2>&1 & pid=$!; \
    curl -fsS --retry 20 --retry-delay 1 --retry-connrefused http://127.0.0.1:11434/api/version || { cat /tmp/ollama.log; exit 1; }; \
    ollama pull nomic-embed-text >/tmp/pull.log 2>&1 || { tail -c 1000 /tmp/pull.log; exit 1; }; \
    ollama pull llama3.2:1b >/tmp/pull.log 2>&1 || { tail -c 1000 /tmp/pull.log; exit 1; }; \
    ollama list | grep '0a109f422b47'; ollama list | grep 'baf6a787fdff'; kill "$pid"

FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=models /usr/bin/ollama /usr/bin/ollama
COPY --from=models /usr/lib/ollama /usr/lib/ollama
COPY --from=models /models /models
ENV HOME=/tmp OLLAMA_MODELS=/models OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1 \
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=2 \
    OLLAMA_KEEP_ALIVE=-1 OLLAMA_CONTEXT_LENGTH=2048
COPY serve.py /app/serve.py
ENTRYPOINT ["python","-u","/app/serve.py"]
