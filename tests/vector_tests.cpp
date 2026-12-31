#include "../backend/vector_engine.h"

#include <iostream>
#include <stdexcept>

namespace {
int checks = 0;
const char* const methods[] = {"bruteforce", "kdtree", "hnsw"};

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
    ++checks;
}

void near(float actual, float expected, const std::string& label) {
    check(std::abs(actual - expected) <= 1e-5f,
          label + ": expected " + std::to_string(expected) +
          ", got " + std::to_string(actual));
}

void test_ordered_insertions() {
    KDTree tree(2);
    for (int id=1; id<=4096; ++id)
        tree.insert(VectorItem{id,"","",{float(id),0}});
    size_t visits = 0;
    auto hits = tree.knn({4096,0},3,euclidean,0,{},&visits);
    check(hits == std::vector<Neighbor>{{0,4096},{1,4095},{2,4094}}, "sorted KD insert ranks");
    check(visits < 512, "sorted KD inserts degenerated to a chain");
    KDTree duplicates(2);
    for (int id=1024; id>=1; --id) duplicates.insert(VectorItem{id,"","",{1,1}});
    check(duplicates.knn({1,1},2,manhattan) == std::vector<Neighbor>{{0,1},{0,2}}, "duplicate KD ties");
}

void test_metrics() {
    near(euclidean({1, 1}, {4, 5}), 5, "3-4-5 triangle");
    near(manhattan({1, 1}, {4, 5}), 7, "Manhattan distance");
    near(cosine({1, 0}, {-1, 0}), 2, "opposite directions");
    near(cosine({0, 0}, {1, 0}), 1, "legacy zero vector");
    near(cosine({0, 0}, {0, 0}), 1, "two legacy zero vectors");
}

void test_nearly_parallel() {
    constexpr float tilt = 1e-12f;
    const Score expected = Score(tilt)*tilt/2;
    for (auto distance : {cosine, collectionCosine}) {
        const auto score = distance({1,0},{1,tilt});
        check(std::abs(score-expected)<expected*1e-6L, "small cosine distance rounded away");
        check(distance({3,7},{15,35})==0, "positive multiples must tie");
    }
    VectorDB db(2);
    db.insert("tilted","",{1,tilt},cosine);
    db.insert("match","",{1,0},cosine);
    VectorDB::Query q;
    q.vector={1,0};
    q.nlist=q.nprobe=2;
    q.k=2;
    const auto result = db.execute(q,true);
    for (const auto& row : result.methods) {
        check(row.hits.size()==2 && row.hits[0].id==2 && row.hits[0].dist==0 &&
              row.hits[1].id==1 && row.hits[1].dist>0,
              row.algo + " near-parallel vector displaced exact match");
    }
}

void test_equal_angles() {
    // Reflect [1,0] across [x,y]. Both directions must have exactly the same
    // score, even when normalizing by the largest coordinate would round.
    for (int x=1; x<32; ++x) for (int y=1; y<=x; ++y) {
        const std::vector<float> query{float(x),float(y)};
        const std::vector<float> reflection{float(x*x-y*y),float(2*x*y)};
        check(collectionCosine(query,{1,0})==collectionCosine(query,reflection),
              "equally angled vectors split a tie");
    }
    const std::vector<float> query{5.f/7,1.f/7};
    check(collectionCosine(query,{-6.f/7,-3.f/7})==collectionCosine(query,{-10.f/7,-5.f/7}),
          "scaled vectors split a tie");
    const float tiny=std::numeric_limits<float>::denorm_min();
    const float huge=std::numeric_limits<float>::max();
    check(collectionCosine({tiny,tiny},{huge,huge})==0,"float32 exponent range");
}

// Plan fixture E1. These answers are hand-calculated, independent of the engine.
void test_neighbors() {
    struct Case {
        const char* metric;
        int id;
        float distance;
    };
    const Case cases[] = {{"cosine", 1, 0}, {"euclidean", 2, 1}, {"manhattan", 2, 1}};
    for (const auto& c : cases) {
        VectorDB db(2);
        const auto metric = getDistFn(c.metric);
        check(db.insert("A", "fixture", {3, 0}, metric) == 1, "A ID");
        check(db.insert("B", "fixture", {1, 1}, metric) == 2, "B ID");
        check(db.insert("C", "fixture", {0, 3}, metric) == 3, "C ID");
        for (auto method : methods) {
            const std::string label = std::string(method) + " " + c.metric;
            const auto result = db.search({1, 0}, 1, c.metric, method);
            check(result.algo == method && result.metric == c.metric, label + " selector");
            check(result.hits.size() == 1, label + " expected one hit");
            const auto& hit = result.hits.front();
            check(hit.id == c.id, label + " expected ID " + std::to_string(c.id) +
                  ", got " + std::to_string(hit.id));
            near(hit.dist, c.distance, label);
        }
    }
}

void test_mutations() {
    VectorDB db(2);
    const auto verify = [&](const std::vector<int>& expected) {
        check(db.size() == expected.size(), "live count");
        const auto graph = db.hnswInfo();
        check(graph.nodes.size() == expected.size(), "graph count");
        for (const auto& edge : graph.edges) {
            const auto live = [&](int id) {
                return std::find(expected.begin(), expected.end(), id) != expected.end();
            };
            check(live(edge.src) && live(edge.dst), "dangling graph edge");
        }
        for (auto method : methods) {
            const auto hits = db.search({1, 0}, 10, "euclidean", method).hits;
            std::vector<int> ids;
            for (const auto& hit : hits) ids.push_back(hit.id);
            check(ids == expected, std::string(method) + " live IDs or tie order");
        }
    };
    verify({});
    const int root = db.insert("root", "fixture", {1, 0}, euclidean);
    const int a = db.insert("a", "fixture", {3, 0}, euclidean);
    const int b = db.insert("b", "fixture", {3, 0}, euclidean);
    verify({root, a, b});
    check(db.remove(root) && !db.remove(root), "root removal");
    verify({a, b});
    check(db.remove(a) && db.remove(b), "remove last items");
    verify({});
    const int next = db.insert("next", "fixture", {2, 0}, euclidean);
    check(next > b, "unexpected ID reuse");
    verify({next});
}
void test_versioned_queries() {
    VectorDB db(2);
    check(db.version().revision == 0, "empty revision");
    const int a = db.insert("a", "fixture", {1.00004f, 0}, euclidean);
    const int b = db.insert("b", "fixture", {1.00001f, 0}, euclidean);
    const int c = db.insert("c", "fixture", {2, 0}, euclidean);
    check(db.remove(c) && !db.remove(c), "S1 cleanup");
    check(!db.insert("over quota", "fixture", {2, 0}, euclidean, 2), "quota rejected");
    const auto snapshot = db.version();
    check(snapshot.revision == 4 && snapshot.count == 2, "only committed writes advance revision");
    VectorDB::Query q;
    q.vector = {1, 0};
    q.metric = "euclidean";
    q.instanceId = snapshot.instanceId;
    q.revision = snapshot.revision;
    q.nlist = q.nprobe = 2;
    const auto compared = db.execute(q, true);
    check(compared.methods.size() == 4, "all methods ran");
    for (const auto& method : compared.methods) {
        check(method.hits.size() == 2 && method.hits[0].id == b && method.hits[1].id == a,
              method.algo + " S1 numeric order");
    }
    q.vector.clear();
    q.sourceId = a;
    q.k = 1;
    const auto included = db.execute(q, true);
    check(included.vector[0] == 1.00004f, "original float32 source");
    q.excludeId = a;
    const auto excluded = db.execute(q, true);
    for (const auto& method : included.methods) {
        check(method.hits.size() == 1 && method.hits[0].id == a && method.hits[0].dist == 0,
              method.algo + " S1 source ranking");
    }
    for (const auto& method : excluded.methods) {
        check(method.hits.size() == 1 && method.hits[0].id == b, method.algo + " exclusion");
    }
    check(db.remove(a), "remove stored ID");
    try {
        db.execute(q, true);
        check(false, "stale comparison accepted");
    } catch (const VectorDB::Stale&) { ++checks; }
    check(included.methods.front().hits.front().id == a, "old snapshot was mutated");
    q.revision = db.version().revision;
    try {
        db.execute(q, false);
        check(false, "deleted source accepted");
    } catch (const std::out_of_range&) { ++checks; }
}
} // namespace

int main() {
    try {
        test_metrics();
        test_nearly_parallel();
        test_equal_angles();
        test_ordered_insertions();
        test_neighbors();
        test_mutations();
        test_versioned_queries();
        std::cout << "PASS vector engine (" << checks << " checks)\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL vector engine: " << e.what() << '\n';
        return 1;
    }
}
