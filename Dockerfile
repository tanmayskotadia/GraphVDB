FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev
WORKDIR /src
COPY main.cpp httplib.h vector_engine.h document_search.h document_context.h document_grounding.h collection_data.h compact.h ivfpq.h vamana.h collections.h collection_api.h collection_json.h snapshots.h json.hpp ./
COPY adapters/*.h ./adapters/
RUN g++ -std=c++17 -O2 -pthread -DCPPHTTPLIB_OPENSSL_SUPPORT main.cpp -lssl -lcrypto -o /graphvdb

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /graphvdb /usr/local/bin/graphvdb
COPY demo.json /demo.json
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/graphvdb"]
