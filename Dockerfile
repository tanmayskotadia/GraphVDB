FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev
WORKDIR /src
COPY backend/ backend/
COPY third_party/ third_party/
RUN g++ -std=c++17 -O2 -pthread -DCPPHTTPLIB_OPENSSL_SUPPORT backend/main.cpp -lssl -lcrypto -o /vectordb

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /vectordb /usr/local/bin/vectordb
WORKDIR /app
COPY config/demo.json config/demo.json
COPY frontend/index.html frontend/index.html
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/vectordb"]
