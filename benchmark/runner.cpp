// Local, single-threaded worker. Run via run.py in a disposable directory.
#include "../collections.h"
#include "../json.hpp"
#include "reference.h"
#include "memory.h"
#include <tuple>

using Json = nlohmann::json;
using oracle::Point;

std::vector<Point> load(const char* file, int count, int dims, const std::string& metric) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const int one = 1;
    if (*reinterpret_cast<const char*>(&one) != 1)
        throw std::runtime_error("Expected a little-endian CPU");
    std::ifstream input(file, std::ios::binary);
    std::vector<Point> rows;
    for (int i = 0; i < count; ++i) {
        Point row(dims);
        if (!input.read(reinterpret_cast<char*>(row.data()), dims * sizeof(float)))
            throw std::runtime_error(std::string("Short input: ") + file);
        validateVector(row, dims);
        if (metric == "cosine" && std::all_of(row.begin(), row.end(), [](float x){return x == 0;}))
            throw std::runtime_error("Zero cosine vector");
        rows.push_back(std::move(row));
    }
    if (input.peek() != EOF) throw std::runtime_error("Unexpected trailing bytes");
    return rows;
}

// Independent arithmetic, unrounded full sort, then a prefix for each k.
void truth(const std::vector<Point>& train, const std::vector<Point>& queries,
           const std::string& metric, const std::vector<int>& ks) {
    for (size_t i = 0; i < queries.size(); ++i) {
        auto best = oracle::reference(train, queries[i], metric, *std::max_element(ks.begin(), ks.end()), 0, 0, false);
        for (int k : ks) {
            Json row = {{"queryId", i+1}, {"k", k}};
            for (const auto& hit : best) {
                row["ids"].push_back(hit.id);
                row["distances"].push_back(double(hit.distance));
                if (int(row["ids"].size()) == k) break;
            }
            std::cout << row.dump() << '\n';
        }
    }
}

using namespace collections;
using Clock = std::chrono::steady_clock;

long long microsSince(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

// Exercise the actual shared starter store (scan, incremental tree, lazy graph).
void demo() {
    const auto items = Json::parse(std::ifstream("demo.json")).at("items");
    const int dims = items.at(0).at("embedding").size();
    VectorDB db(dims);
    auto before = memoryUsage();
    auto start = Clock::now();
    for (const auto& item : items)
        db.insert(item.at("metadata"), item.at("category"), item.at("embedding"), cosine);
    auto importUs = microsSince(start);
    VectorDB::Query request;
    request.sourceId = 1;
    auto result = db.execute(request, true);
    const auto& graph = result.methods.at(2).graph.value();
    const auto& ivf = result.methods.back().ivf;
    Json report = {{"count",db.size()}, {"dimension",dims}, {"metric",graph.metric},
                   {"before",before}, {"combined",memoryUsage()}, {"importUs",importUs},
                   {"buildId",graph.buildId}, {"revision",graph.revision}, {"graphBuildUs",graph.buildUs}};
    if (ivf) report["ivfflat"] = {{"buildId",ivf->id},{"buildUs",ivf->buildUs},{"indexBytes",ivf->index.indexBytes()}};
    else report["ivfError"] = result.methods.back().error;
    std::cout << report.dump() << '\n';
}

std::string label(const Method& m) {
    return m.algorithm == "ivfflat" ? "ivfflat@" + std::to_string(m.nprobe) : m.algorithm;
}

void measure(const Collection& db, const Version& version, const Json& protocol,
             const std::vector<Point>& warm, const std::vector<Point>& queries,
             const std::vector<int>& ks, std::vector<Method> methods) {
    struct Sample {
        int k, run;
        std::string method;
        size_t query;
        Ranking result;
    };
    std::vector<Sample> samples;
    Json schedule = Json::array();
    // Only Read::run's internal steady clock interval goes into samples.
    const auto initialOrder = methods;
    for (int k : ks) {
        methods = initialOrder;
        for (int run = 1; run <= protocol.at("repeats").get<int>(); ++run) {
            for (const auto& method : methods) {
                size_t warmed = 0;
                for (const auto& point : warm) {
                    Read(db, version, db.metric, k, point).run<false>(method);
                    ++warmed;
                }
                const size_t first = samples.size();
                for (size_t i = 0; i < queries.size(); ++i) {
                    Read read(db, version, db.metric, k, queries[i]);
                    samples.push_back({k, run, label(method), i, read.run<false>(method)});
                }
                schedule.push_back({{"run",run}, {"k",k}, {"method",label(method)},
                                    {"warmups",warmed}, {"measured",samples.size()-first}});
            }
            std::rotate(methods.begin(), methods.begin()+1, methods.end());
        }
    }
    std::cout << schedule.dump() << '\n';
    // One diagnostic pass per distinct query/configuration, outside all timings.
    using Key = std::tuple<int, std::string, size_t>;
    std::map<Key, std::pair<Ranking, size_t>> diagnostics;
    for (const auto& method : methods) {
        for (int k : ks) {
            for (size_t i = 0; i < queries.size(); ++i) {
                size_t count = 0;
                auto observed = Read(db, version, db.metric, k, queries[i]).run(method, &count);
                diagnostics.emplace(Key{k,label(method),i}, std::make_pair(std::move(observed),count));
            }
        }
    }
    for (const auto& sample : samples) {
        const auto& r = sample.result;
        const auto& [observed, count] = diagnostics.at({sample.k,sample.method,sample.query});
        if (observed.hits != r.hits || observed.buildId != r.buildId)
            throw std::logic_error("Diagnostic pass changed results");
        Json row = {{"method",sample.method}, {"k",sample.k}, {"run",sample.run},
                    {"queryId",sample.query+1}, {"latencyUs",double(r.ns)/1000},
                    {"buildId", r.buildId.empty() ? Json(nullptr) : Json(r.buildId)},
                    {"distanceEvaluations",count}, {"ids",Json::array()}, {"distances",Json::array()}};
        if (r.ivfBuild) {
            row["nlist"] = r.ivfBuild->ivf->summary().centers.size();
            row["nprobe"] = observed.probes.scanned.size();
            row["listsScanned"] = observed.probes.scanned;
            row["candidatesEvaluated"] = observed.probes.candidates;
            row["exact"] = row["nlist"] == row["nprobe"];
        }
        if (r.breadth) row["efSearch"] = r.breadth;
        for (const auto& [distance,id] : r.hits) {
            row["ids"].push_back(id);
            row["distances"].push_back(double(distance));
        }
        std::cout << row.dump() << '\n';
    }
}

void benchmark(const std::string& mode, std::vector<Point> train, const Json& data) {
    const Json settings = Json::parse(std::ifstream("settings.json"));
    const auto& protocol = data.at("protocol");
    const int dims = data.at("dimension");
    const std::string metric = data.at("metric");
    const size_t count = train.size();
    Collection db("1","benchmark","synthetic",metric,dims);
    Json profile = {{"mode",mode}, {"beforeImport",memoryUsage()}, {"metric",metric},
                    {"vectorBytes",count*dims*sizeof(float)}, {"idBytes",count*sizeof(int)},
                    {"recordOverheadBytes",count*(sizeof(VectorItem)-sizeof(int)+sizeof(decltype(Data::rows)::value_type))},
                    {"diskIndexBytes",0}};
    auto start = Clock::now();
    std::vector<VectorItem> rows;
    rows.reserve(count);
    for (auto& point : train)
        rows.push_back({int(rows.size()+1), "", "", std::move(point)});
    train.clear();
    auto snapshot = db.publish(db.prepareInsert(*db.snapshot(), std::move(rows)));
    profile["importUs"] = microsSince(start);
    profile["instanceId"] = snapshot->instanceId;
    profile["revision"] = snapshot->revision;
    profile["afterImport"] = memoryUsage();

    HnswSettings config;
    config.seed = settings.at("graphSeed");
    const int breadth = settings.at("efSearch").is_null() ? VectorDB::defaultEfSearch :
                        settings.at("efSearch").get<int>();
    std::vector<Method> methods;
    const IVFFlat::Info* trainingReport = nullptr;
    for (std::string name : {"bruteforce","kdtree","hnsw","ivfflat"}) {
        if (name == "ivfflat" && !IVFFlat::supports(metric)) continue;
        if (mode != "combined" && mode != name) continue;
        Method method{name,{},breadth};
        Json info = {{"buildId",nullptr}, {"buildUs",nullptr}, {"indexBytes",0}};
        if (name != "bruteforce") {
            auto build = db.finishBuild(db.beginBuild(*snapshot, {name,metric,config,settings.at("nlist")}));
            if (build.state != State::Ready)
                throw std::runtime_error(name + " build " + build.id + " failed: " + build.error);
            method.buildId = build.id;
            info["buildId"] = build.id;
            info["buildUs"] = build.buildUs;
            if (build.index->tree) {
                info["indexBytes"] = sizeof(Index) + sizeof(KDTree) + count*sizeof(KDNode);
                info["fullTraversal"] = KDTree::fullTraversal(distanceFor(metric));
            } else if (build.index->ivf) {
                const auto& index = *build.index->ivf;
                const auto& training = index.summary();
                info["indexBytes"] = sizeof(Index) + index.indexBytes();
                info["nlist"] = training.centers.size();
                info["seed"] = training.seed;
                trainingReport = &training;
                info["iterations"] = training.iterations;
                info["stopReason"] = training.stopReason;
                info["reseeds"] = training.reseeds;
            } else {
                info["indexBytes"] = sizeof(Index) + build.index->graph->indexBytes();
                info["M"] = config.M;
                info["efConstruction"] = config.efConstruction;
                info["seed"] = config.seed;
                info["efSearch"] = breadth;
            }
        }
        profile["methods"][name] = info;
        if (name == "ivfflat") {
            for (int probes : settings.at("probes")) {
                method.nprobe = probes;
                methods.push_back(method);
            }
        } else methods.push_back(method);
    }
    if (methods.empty()) throw std::runtime_error("Unknown profile mode");
    profile["afterBuild"] = memoryUsage();
    // The collection owns this build for the whole run. Keep potentially large
    // JSON copies of its training data out of the build memory measurement.
    if (trainingReport) {
        auto& report = profile["methods"]["ivfflat"];
        report["centers"] = trainingReport->centers;
        report["trainingIds"] = trainingReport->trainingIds;
        report["listSizes"] = trainingReport->listSizes;
    }
    std::cout << profile.dump() << std::endl;
    if (mode == "combined") {
        auto queries = load("queries.f32", protocol.at("measured"), dims, metric);
        auto warm = load("warmup.f32", protocol.at("warmups"), dims, metric);
        measure(db, *snapshot, protocol, warm, queries, protocol.at("ks"), methods);
    }
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Use run.py");
    const std::string mode = argv[1];
    if (mode == "demo") { demo(); return 0; }
    const auto data = Json::parse(std::ifstream("workload.json"));
    const auto& protocol = data.at("protocol");
    const int dims = data.at("dimension");
    const std::string metric = data.at("metric");
    collections::validateMetric(metric);
    auto train = load("train.f32", data.at("count"), dims, metric);
    const auto ks = protocol.at("ks").get<std::vector<int>>();
    if (mode == "truth") {
        truth(train, load("queries.f32", protocol.at("measured"), dims, metric), metric, ks);
        return 0;
    }
    benchmark(mode, std::move(train), data);
} catch (const std::exception& e) {
    std::cerr << "Benchmark failed: " << e.what() << '\n';
    return 1;
}
