#include "../backend/vector_engine.h"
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
            const auto& flat = result.methods.at(3);
            assert(flat.error.empty() && flat.exact && flat.hits.empty() && !flat.ivf);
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

static void validation() {
    HNSW graph(collectionCosine), control(collectionCosine);
    auto reject = [&](auto work) {
        try { work(); assert(false); } catch (const std::invalid_argument&) {}
    };
    reject([&]{ graph.insert({1,"","",{}}); });
    reject([&]{ graph.insert({1,"","",{0,0}}); });
    reject([&]{ graph.insert({1,"","",{NAN,1}}); });
    assert(!graph.size());
    for (int id=1; id<=48; ++id) {
        VectorItem v{id,"","",{float(id),1}};
        graph.insert(v);
        control.insert(v);
        reject([&]{ graph.insert(v); });
        reject([&]{ graph.insert({id+1,"","",{1}}); });
        reject([&]{ graph.insert({id+1,"","",{INFINITY,1}}); });
        assert(graph.size()==control.size());
    }
    // Failed inserts must not advance the random sequence for layer selection.
    auto observed=graph.getInfo(), expected=control.getInfo();
    assert(observed.nodesPerLayer==expected.nodesPerLayer && observed.entryPoint==expected.entryPoint);
    assert(observed.edgesPerLayer==expected.edgesPerLayer && observed.components==expected.components);
    reject([&]{ graph.knn({1,2},0,10); });
    reject([&]{ graph.knn({1,2},1,0); });
    reject([&]{ graph.knn({1},1,10); });
    std::cout << "PASS HNSW validation before graph or random state changes\n";
}

static void exhaustedBaseLinks() {
    HNSW graph(euclidean);
    // More coincident points than available backlinks. Pruning favors smaller
    // IDs, so the only exact match may be unreachable from the base entry.
    for (int id=1; id<=80; ++id) graph.insert({id,"","",{1,1}});
    graph.insert({81,"","",{0,1}});
    auto info = graph.getInfo();
    assert(info.components==1 && info.unreachable>0);
    HnswTrace trace;
    SearchTrace log(1024);
    auto full = graph.knn({0,1},81,81,&trace,&log);
    assert(!log.truncated && trace.visited.size()==81 && trace.distanceCount>=81);
    assert(full.size()==81 && full.front()==Neighbor(0,81));
    for (int id=1; id<=80; ++id) assert(full[id]==Neighbor(1,id));
    assert(std::count_if(log.events.begin(),log.events.end(),[](const auto& e){
        return e.layer==0 && std::string(e.type)=="entry";
    })>1);
    assert(full==graph.knn({0,1},81,81));
    const std::set<int> rare{78,79,80,81};
    const Eligibility filter(rare);
    FilterBudget budget;
    auto bounded=graph.knn({0,1},4,4,&trace,nullptr,&filter,&budget);
    assert(bounded.size()<4 && budget.expanded==16 && budget.limit==16);
    auto hits=graph.knn({0,1},4,81,&trace,nullptr,&filter,&budget);
    assert((hits==std::vector<Neighbor>{{0,81},{1,78},{1,79},{1,80}}));
    assert(budget.expanded==81 && trace.visited.size()==81);
    graph.remove(81);
    graph.remove(info.entryPoint);
    auto live=graph.knn({0,1},81,81);
    assert(live.size()==graph.size() && live.back().second<=80);
    std::cout << "PASS HNSW directed dead ends, restart trace, breadth limits and deletion\n";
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

static void bulkLinks() {
    for (auto metric : {euclidean,collectionCosine,manhattan}) {
        std::vector<Record> rows;
        for (int i=1;i<=300;++i) {
            VectorItem item{i,"","",{float(i%11),float(i%7),1}};
            rows.push_back(std::make_shared<const VectorItem>(std::move(item)));
        }
        std::shuffle(rows.begin(),rows.end(),std::mt19937(913));
        for (bool sparse : {false,true}) {
            if (sparse) rows.front()=std::make_shared<const VectorItem>(
                VectorItem{std::numeric_limits<int>::max(),"","",{3,5,1}});
            HnswSettings cfg;
            cfg.M=4;
            cfg.efConstruction=24;
            HNSW incremental(metric,cfg), bulk(metric,cfg);
            for (const auto& item : rows) incremental.insert(item);
            bulk.insertAll(rows);
            auto edges=[](const HNSW& g) {
                std::set<std::tuple<int,int,int>> out;
                for (auto e : g.getInfo().edges) out.emplace(e.src,e.dst,e.lyr);
                return out;
            };
            assert(edges(bulk)==edges(incremental));
            for (const auto& item : rows) {
                HnswTrace a,b;
                assert(incremental.knn(item->emb,5,12,&a)==bulk.knn(item->emb,5,12,&b));
                assert(a.visited==b.visited && a.distanceCount==b.distanceCount);
            }
        }
    }
    std::cout << "PASS bulk and incremental graph links, ties, sparse IDs and search visits\n";
}

int main() {
    bulkLinks();
    deletion();
    settings();
    validation();
    exhaustedBaseLinks();
    disconnected();
    sweep();
    std::cout << "PASS HNSW H1, settings, explicit builds, recall sweep\n";
}
