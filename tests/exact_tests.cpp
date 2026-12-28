// Independent arithmetic and ranking for the two exact demo methods.
#include "../vector_engine.h"

#include <iomanip>
#include <iostream>
#include <numeric>

namespace {
using Point = std::vector<float>;
struct Expected { int id; long double distance; };
const char* metrics[] = {"euclidean", "manhattan", "cosine"};
constexpr unsigned seed = 202602;
constexpr long double tolerance = 0.00001L;
int cases = 0;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

long double score(const Point& a, const Point& b, const std::string& metric) {
    if (metric == "cosine") {
        auto dot = [](const Point& x, const Point& y) {
            return std::inner_product(x.begin(), x.end(), y.begin(), 0.L,
                                       std::plus<>(), std::multiplies<long double>());
        };
        const auto aa = dot(a, a), bb = dot(b, b);
        if (aa < 1e-9L || bb < 1e-9L) return 1;
        // Equal directions at different scales must give exactly equal scores.
        const auto ab = dot(a, b);
        if (ab == 0) return 1;
        return 1 - std::copysign(1 / std::sqrt((aa * bb) / (ab * ab)), ab);
    }
    long double sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto delta = std::abs(static_cast<long double>(a[i]) - b[i]);
        sum += metric == "euclidean" ? delta * delta : delta;
    }
    return metric == "euclidean" ? std::sqrt(sum) : sum;
}

// Index i in the fixture has ID i+1, even after deletion.
std::vector<Expected> reference(const std::vector<Point>& rows, const Point& q,
                                const std::string& metric, int k, int excluded, int deleted) {
    std::vector<Expected> result;
    for (int id = 1; id <= int(rows.size()); ++id) {
        if (id != excluded && id != deleted)
            result.push_back({id, score(q, rows[id-1], metric)});
    }
    std::sort(result.begin(), result.end(), [](const Expected& a, const Expected& b) {
        if (a.distance == b.distance) return a.id < b.id;
        return a.distance < b.distance;
    });
    if (int(result.size()) > k) result.resize(k);
    return result;
}

const std::vector<Point> e1{{3,0}, {1,1}, {0,3}};
const std::vector<Point> e2{{.5f,1}, {.4f,.4f}};
const std::vector<Point> e3{{1,10}, {1,0}, {-1,0}};

void check_reference() {
    for (std::string m : metrics) {
        const auto a = reference(e1, {1,0}, m, 1, 0, 0).front();
        require(m == "cosine" ? a.id == 1 && a.distance == 0 :
                                a.id == 2 && a.distance == 1, "E1 reference");
        if (m == "cosine") continue;
        const auto t = reference(e3, {0,0}, m, 2, 0, 0);
        require(t[0].id == 2 && t[1].id == 3 && t[0].distance == 1 &&
                t[1].distance == 1, "E3 reference");
    }
    const auto c = reference(e2, {1,1}, "cosine", 2, 0, 0);
    require(c[0].id == 2 && std::abs(c[0].distance) <= tolerance && c[1].id == 1 &&
            std::abs(c[1].distance - 0.0513167L) <= tolerance, "E2 reference");
    const auto tie = reference({{-3,0},{0,-2},{0,-5}}, {-6,-6}, "cosine", 3, 0, 0);
    require(tie[0].id == 1 && tie[1].id == 2 && tie[2].id == 3 &&
            tie[0].distance == tie[2].distance, "equal angles at different scales");
    std::cout << "PASS independent E1, E2 and E3 arithmetic\n";
}

void print(const Point& p) {
    std::cerr << '[';
    for (auto n : p) std::cerr << ' ' << n;
    std::cerr << " ]";
}

void compare(VectorDB& db, const std::string& method, const std::vector<Point>& rows,
             const Point& query, int deleted, const std::string& label) {
    const int live = int(rows.size()) - (deleted != 0);
    for (auto metric : metrics) {
        std::vector<int> exclusions{0};
        if (live) exclusions.push_back(int(rows.size()));
        if (live > 1) exclusions.push_back(deleted ? 2 : 1);
        for (int excluded : exclusions) {
            for (int k : {1, std::max(1,live/2), std::max(1,live), live+3}) {
                VectorDB::Query q;
                q.vector = query;
                q.algo = method;
                q.k = k;
                q.metric = metric;
                q.excludeId = excluded;
                const auto expected = reference(rows, query, metric, k, excluded, deleted);
                const auto actual = db.execute(q, false).methods.front();
                ++cases;
                bool ok = actual.exact && expected.size() == actual.hits.size() &&
                          actual.fullTraversal == (method == "kdtree" && q.metric == "cosine");
                for (size_t i = 0; ok && i < expected.size(); ++i)
                    ok = expected[i].id == actual.hits[i].id &&
                         std::abs(expected[i].distance - actual.hits[i].dist) <= tolerance;
                if (ok) continue;
                std::cerr << std::setprecision(17) << label << " seed=" << seed << " "
                          << method << " " << metric << " k=" << k << " exclude=" << excluded
                          << " deleted=" << deleted << " query=";
                print(query);
                std::cerr << "\nInsertion order:";
                for (const auto& row : rows) print(row);
                std::cerr << "\nExpected ID/distance:";
                for (const auto& hit : expected) std::cerr << ' ' << hit.id << '/' << hit.distance;
                std::cerr << "\nActual ID/distance:";
                for (const auto& hit : actual.hits) std::cerr << ' ' << hit.id << '/' << hit.dist;
                std::cerr << '\n';
                throw std::runtime_error("exact ranking mismatch");
            }
        }
    }
}

void trial(const std::string& method, std::vector<Point> rows, const Point& query,
           const std::string& name) {
    VectorDB db(int(query.size()));
    for (const auto& p : rows) db.insert("", "", p, cosine);
    compare(db, method, rows, query, 0, name);
    if (rows.empty()) return;
    require(db.remove(1), "root removal");
    compare(db, method, rows, query, 1, name);
    rows.push_back(query);
    require(db.insert("", "", query, cosine) == int(rows.size()), "replacement reused deleted ID");
    compare(db, method, rows, query, 1, name);
}

void seeded(const std::string& method) {
    std::mt19937 rng(seed);
    for (int dims : {2, 16}) {
        auto point = [&] {
            Point p(dims);
            for (auto& x : p) x = int(rng() % 15) - 7;
            return p;
        };
        for (int i = 0; i < 64; ++i) {
            std::vector<Point> rows(2 + rng() % 30);
            for (auto& p : rows) p = point();
            if (i % 2 == 0) rows.back() = rows.front();
            trial(method, rows, point(), "seeded trial " + std::to_string(i));
        }
    }
    std::cout << "PASS 128 seeded datasets seed=" << seed << '\n';
}

template<class F>
void rejects(F run) {
    try { run(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid vector accepted");
}

void validation(const std::string& method) {
    rejects([]{ VectorDB invalid(0); });
    VectorDB db(2);
    for (const Point& bad : std::vector<Point>{{1}, {1,2,3}, {NAN,1}, {1,INFINITY}, {-INFINITY,0}}) {
        rejects([&]{ db.insert("", "", bad, cosine); });
        rejects([&]{ db.search(bad, 1, "cosine", method); });
    }
    require(db.version().revision == 0 && db.size() == 0, "invalid write changed state");
    require(db.insert("", "", {0,1}, cosine) == 1, "invalid write consumed ID");
    rejects([&]{ db.search({}, 1, "euclidean", method); });
    rejects([&]{ db.search({0,1}, 0, "euclidean", method); });
    rejects([&]{ db.search({0,1}, 1, "unknown", method); });
    for (auto metric : metrics) {
        rejects([&]{ getDistFn(metric)({1,NAN}, {1,0}); });
        rejects([&]{ getDistFn(metric)({1}, {1,0}); });
        rejects([&]{ db.search({1,NAN}, 1, metric, method); });
        rejects([&]{ db.search({1}, 1, metric, method); });
    }
    std::cout << "PASS validation before mutation\n";
}

void run(const std::string& method, const std::string& which) {
    cases = 0;
    if (which.empty() || which == "E1") trial(method, e1, {1,0}, "E1");
    if (which.empty() || which == "E2") trial(method, e2, {1,1}, "E2");
    if (which.empty() || which == "E3") trial(method, e3, {0,0}, "E3");
    if (which.empty() || which == "precision") {
        trial(method, {{1,.0001f},{1,0}}, {0,0}, "unrounded Euclidean");
        trial(method, {{1,.0001f},{1,0}}, {1,0}, "unrounded cosine");
        trial(method, {{1,1e-8f},{1,0}}, {0,0}, "unrounded Manhattan");
        trial(method, {{-3,0},{0,-2},{0,-5}}, {-6,-6}, "equal angles");
    }
    if (which.empty()) {
        trial(method, {}, {0,0}, "empty");
        trial(method, {{0,0}}, {0,0}, "singleton");
        trial(method, {{2,3},{2,3},{2,3},{0,0}}, {2,3}, "duplicates");
        trial(method, {{0,0},{1e-6f,0},{0,1}}, {1,0}, "demo near zero");
        validation(method);
    }
    if (which.empty() || which == "seeded") seeded(method);
    require(cases > 0, "no cases selected");
    std::cout << "PASS " << method << " " << cases << " exact comparisons\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        check_reference();
        for (std::string method : {"bruteforce", "kdtree"})
            if (argc < 2 || argv[1] == method) run(method, argc < 3 ? "" : argv[2]);
        require(cases > 0, "no method selected");
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
