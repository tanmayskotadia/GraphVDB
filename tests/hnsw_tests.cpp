#include "../vector_engine.h"
// Keep the checks and their operations active in release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <set>

using Query = VectorDB::Query;

static auto ids(const VectorDB::SearchOut& out) {
    std::vector<int> result;
    for (const auto& h : out.hits) result.push_back(h.id);
    return result;
}

static void deletion() {
    VectorDB db(2);
    Query q;
    q.vector = {1, 3};
    q.diagnostics = true;
    std::set<int> alive;
    HNSW direct;
    for (int i = 1; i <= 20; ++i) {
        std::vector<float> v{float(i), float(21-i)};
        alive.insert(db.insert("", "", v, cosine));
        direct.insert({i, "", "", v});
    }
    std::string previous;
    std::cout << "H1 seed " << q.settings.seed << " insert 1..20, remove";
    for (;;) {
        const auto info = db.hnswInfo(q);
        assert(info.nodes.size() == alive.size());
        for (const auto& edge : info.edges)
            assert(alive.count(edge.src) && alive.count(edge.dst));
        HNSW fresh;
        auto items = db.all();
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b){return a.id < b.id;});
        for (const auto& item : items) fresh.insert(item);
        const auto result = db.execute(q, true);
        const auto& graph = result.methods.at(2);
        assert(graph.graph->revision == result.version.revision && graph.graph->buildId != previous);
        previous = graph.graph->buildId;
        assert(ids(graph) == ids(result.methods.front()));
        assert(graph.trace->visited.size() == alive.size());
        auto expected = fresh.knn(q.vector, q.k, q.efSearch);
        assert(expected.size() == graph.hits.size());
        for (size_t i = 0; i < expected.size(); ++i) assert(expected[i].second == graph.hits[i].id);
        if (alive.empty()) {
            assert(info.entryPoint == -1 && info.topLayer == -1 && info.components == 0);
            assert(graph.hits.empty() && graph.trace->stopReason == "empty");
            break;
        }
        assert(info.components == 1 && !info.unreachable);
        int id = info.entryPoint;
        std::cout << ' ' << id << std::flush;
        assert(alive.erase(id) && db.remove(id));
        direct.remove(direct.getInfo().entryPoint);
        assert(direct.getInfo().nodes.size() == alive.size());
        assert(direct.knn(q.vector, 20, 50).size() == alive.size());
    }
    std::cout << " -> empty. All ranks match fresh and exact.\n";
}

static void settings() {
    HNSW tied(euclidean);
    // A higher ID may be the entry even when every distance is equal.
    tied.insert({9,"","",{1,0}});
    tied.insert({1,"","",{1,0}});
    assert(tied.knn({1,0},1,1).front().second==1);
    VectorDB db(2);
    db.insert("","",{1,1},cosine);
    db.insert("","",{2,1},cosine);
    Query q;
    q.vector = {1,0};
    auto run = [&] { return db.execute(q, false).methods.front(); };
    std::set<std::string> builds;
    for (auto metric : {"cosine","euclidean","manhattan"}) {
        q.metric = metric;
        auto out = run();
        assert(out.graph->metric == metric && !out.trace);
        assert(builds.insert(out.graph->buildId).second);
        q.efSearch = 1;
        q.excludeId = 1;
        q.diagnostics = true;
        auto replay = run();
        assert(replay.effectiveEfSearch == q.k+1 && replay.graph->buildId == out.graph->buildId);
        assert(replay.trace->distanceCount >= replay.trace->visited.size());
        assert(ids(replay) == std::vector<int>{2});
        q = Query{};
        q.vector = {1,0};
    }
    assert(builds.count(run().graph->buildId));
    q.settings.M = 4;
    assert(builds.insert(run().graph->buildId).second);
    q.settings.efConstruction = 40;
    assert(builds.insert(run().graph->buildId).second);
    ++q.settings.seed;
    const auto valid = run().graph->buildId;
    assert(builds.insert(valid).second);
    q.settings.M = 1;
    try { run(); assert(false); } catch (const std::invalid_argument&) {}
    q.settings.M = 4;
    assert(run().graph->buildId == valid);
}

static void disconnected() {
    VectorDB db(2);
    Query q;
    q.metric = "euclidean";
    q.vector = {0,0};
    for (int i = 1; i <= 10; ++i)
        db.insert("", "", {float(i <= 5 ? 0 : 10),0}, cosine);
    auto valid = db.execute(q, false).methods.front().graph.value();
    // With two tight groups, pruning can sever every cross-group link.
    // The exact level sequence depends on the standard library.
    bool rejected = false;
    for (unsigned seed = 1; seed <= 32 && !rejected; ++seed) {
        q.settings = {2,20,seed};
        HNSW graph(euclidean, q.settings);
        for (int i = 1; i <= 10; ++i)
            graph.insert({i,"","",{float(i <= 5 ? 0 : 10),0}});
        if (graph.getInfo().components == 1) continue;
        try { db.execute(q, false); }
        catch (const VectorDB::InvalidGraph& error) {
            rejected = std::string(error.what()).find("2 components") != std::string::npos;
        }
    }
    assert(rejected);
    auto partial = db.execute(q, true);
    assert(partial.methods.size() == 4 && !partial.methods[2].error.empty());
    assert(!partial.methods[2].buildRequired && partial.methods[0].hits.size() == 5);
    q.settings = {};
    auto old = db.execute(q, false).methods.front();
    assert(old.graph->buildId == valid.buildId && old.hits.size() == 5);
    std::cout << "PASS disconnected candidate rejected, previous valid graph preserved\n";
}

static void sweep() {
    VectorDB db(16);
    std::mt19937 rng(123);
    auto draw = [&] {
        std::vector<float> v(16);
        for (float& x : v) x = int(rng()%201)-100;
        return v;
    };
    for (int i = 1; i <= 256; ++i) db.insert("", "", draw(), cosine);
    Query q;
    q.vector = draw();
    q.metric = "euclidean";
    auto requiresBuild = [&] {
        try { db.execute(q, false); assert(false); } catch (const VectorDB::GraphRequired&) {}
        auto comparison = db.execute(q, true);
        assert(comparison.methods.size()==4 && comparison.methods[2].buildRequired &&
               comparison.methods[3].buildRequired);
        assert(comparison.methods[0].hits.size()==5 &&
               ids(comparison.methods[0])==ids(comparison.methods[1]));
        q.algo = "bruteforce";
        assert(db.execute(q, false).methods.front().hits.size() == 5);
        q.algo = "hnsw";
    };
    requiresBuild();
    std::vector<std::vector<float>> queries{q.vector};
    while (queries.size() < 48) queries.push_back(draw());
    q.diagnostics = true;
    std::cout << "data seed 123 insert 1..256, graph seed " << q.settings.seed << ", Euclidean k=5\n";
    for (const auto config : {HnswSettings{}, HnswSettings{4,16}, HnswSettings{4,200}}) {
        q.settings = config;
        q.build = true;
        const auto info = db.execute(q, false).methods.back().graph.value();
        q.build = false;
        for (int breadth : {10,25,50,100}) {
            q.efSearch = breadth;
            int misses = 0, visited = 0;
            std::cout << "M=" << config.M << " efConstruction=" << config.efConstruction
                      << " buildUs=" << info.buildUs << " vector+link bytes=" << info.payloadBytes
                      << " unreachable=" << info.unreachable << " efSearch=" << breadth << " missed(query:ID)";
            int n = 0;
            for (const auto& v : queries) {
                ++n;
                q.vector = v;
                const auto result = db.execute(q, true);
                const auto& graph = result.methods.at(2);
                assert(graph.graph->buildId == info.buildId && graph.effectiveEfSearch == breadth);
                auto found = ids(graph);
                visited += int(graph.trace->visited.size());
                for (int id : ids(result.methods.front())) {
                    if (std::find(found.begin(), found.end(), id) == found.end()) {
                        ++misses;
                        std::cout << ' ' << n << ':' << id;
                    }
                }
            }
            std::cout << " recall=" << 1.0-misses/double(queries.size()*q.k)
                      << " mean visited=" << double(visited)/queries.size() << '\n';
        }
    }
    assert(db.remove(db.hnswInfo(q).entryPoint));
    requiresBuild();
    q.build = true;
    assert(db.execute(q,false).methods.back().graph->nodeCount == 255);
}

int main() {
    deletion();
    settings();
    disconnected();
    sweep();
    std::cout << "PASS HNSW H1, settings, explicit builds, recall sweep\n";
}
