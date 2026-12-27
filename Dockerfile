FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev
WORKDIR /src
COPY main.cpp httplib.h ./
RUN g++ -std=c++17 -O2 -pthread -DCPPHTTPLIB_OPENSSL_SUPPORT main.cpp -lssl -lcrypto -o /graphvdb

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /graphvdb /usr/local/bin/graphvdb
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/graphvdb"]
