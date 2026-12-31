// Exercise the real handlers with a loopback-only model endpoint. The production
// entry point and deployment configuration checks remain in the normal build.
#define VECTORDB_NO_MAIN
#include "../backend/main.cpp"

#include <stdexcept>

namespace {
// Local fixture only. An exact title and source slice wins regardless of rank.
retrieval::PairBatch scoreFixture(const std::string& question,
                                  const std::vector<retrieval::PairPassage>& passages) {
    std::vector<retrieval::PairScore> scores;
    for (const auto& p : passages)
        scores.push_back({p.id, question == p.title + "\n" + p.text ? 1.0 : 0.0, 12, false});
    std::reverse(scores.begin(), scores.end());
    if (question == "missing score" && !scores.empty()) scores.pop_back();
    return {scores, "test <b>scorer</b>", "fixture-v1", "CPU", 100, 1};
}

DocumentDB::Snapshot insertFixture(DocumentDB& docs, const DocumentDB::Snapshot& base,
                                   const std::string& category, const std::string& text,
                                   const std::vector<float>& vector, const std::string& model, int dims) {
    auto source = std::make_shared<const DocumentSource>(DocumentSource{
        base->nextId, "fixture", category, text, base->revision + 1, {}});
    auto rows = DocumentDB::draft(base, source, chunkText(text));
    rows[0].vector = std::make_shared<const VectorItem>(VectorItem{rows[0].id, source->title, category, vector});
    return docs.commitBatch(base, std::move(rows), model, dims, {});
}

void check_numeric_documents() {
    DocumentDB docs;
    std::vector<float> query(768);
    query[0] = 1;
    auto insert = [&](float x) {
        auto v = query;
        v[0] = x;
        v[1] = std::sqrt(1.0f-x*x);
        auto base = docs.pin();
        auto view = insertFixture(docs, base, "", "text", v, "fixture", 768);
        return view->nextId-1;
    };
    insert(1);
    insert(0.3f);   // inclusive cutoff
    insert(0.28f);  // outside the cutoff
    for (int i = 0; i < 6; ++i) insert(-1);
    auto verify = [&](std::vector<int> ids) {
        auto view = docs.pin();
        std::string method;
        auto hits = view->search(query, 5, {}, method);
        if (method != (view->store.size() < 10 ? "bruteforce" : "hnsw"))
            throw std::runtime_error("Wrong document method");
        if (hits.size() != ids.size() || hits.front().first != 0 || hits.back().first != 0.7f)
            throw std::runtime_error("Document cutoff changed");
        for (size_t i = 0; i < ids.size(); ++i)
            if (hits[i].second != ids[i]) throw std::runtime_error("Document ranking changed");
    };
    verify({1,2});
    int added = insert(0.8f);
    verify({1,added,2});
    docs.remove(added, docs.pin());
    verify({1,2});
    auto base = docs.pin();
    auto tryInsert = [&](const std::string& model, int dims) {
        return insertFixture(docs, base, "", "text", query, model, dims);
    };
    if (tryInsert("other", 768) || tryInsert("fixture", 16) || docs.pin() != base)
        throw std::runtime_error("Model or dimension mismatch published");
    docs.reset();
    if (tryInsert("fixture", 768) || docs.pin()->instanceId == base->instanceId || !docs.pin()->store.empty())
        throw std::runtime_error("Reset retained a stale view");
    std::cerr << "PASS model identity, dimension and reset checks\n";
    std::cerr << "PASS numeric DocumentDB 9/10/9 chunks and cosine cutoff without a provider\n";
}

void check_document_indexes() {
    DocumentDB docs;
    const std::vector<float> query{1,0};
    auto insert = [&](const std::string& category, std::vector<float> vector) {
        auto base = docs.pin();
        return insertFixture(docs, base, category, "needle", vector, "fixture", 2);
    };
    for (int i = 0; i < 12; ++i) insert("other", query);
    auto opposite = insert("x", {-1,0});
    auto base = insert("x", {0,1});
    auto built = docs.buildIVF(base, 3);
    if (!built || built->revision != base->revision || built->ivf->index.distanceMetric() != "cosine")
        throw std::runtime_error("Wrong document build");
    DocFilter subset;
    subset.category = "x";
    const int id = opposite->nextId - 1;
    subset.documentIds = std::unordered_set<int>{id, 1};
    auto ids = built->eligibleIds(subset);
    for (auto method : {"bruteforce", "hnsw", "ivfflat"}) {
        const auto hits = built->dense(query, 1, ids, method, 3);
        if (hits != std::vector<Neighbor>{{2, id}}) throw std::runtime_error("Filtered dense cutoff");
    }
    auto lexical = built->keywords.search("needle", ids, 1);
    if (lexical.size() != 1 || lexical.front().id != id ||
        std::abs(lexical.front().score - std::log(4.0/3)) > 1e-14)
        throw std::runtime_error("Wrong filtered statistics");
    if (!docs.remove(id, built) || docs.pin()->ivf || docs.buildIVF(built, 2) ||
        !docs.pin()->eligibleIds(subset).empty() || !built->ivf)
        throw std::runtime_error("Stale document build survived a deletion");
    auto rebuilt = docs.buildIVF(docs.pin(), 2);
    if (!rebuilt || rebuilt->ivf->id == built->ivf->id || insert("x", query)->ivf)
        throw std::runtime_error("Stale document build survived an insert");
    std::cerr << "PASS 12b/c filtered postings and dense indexes, distance 2, stale publication and rebuild\n";
}

void check_workspaces() {
    Workspaces spaces;
    httplib::Request req;
    req.method = "GET";
    req.path = "/doc/list";
    req.set_header("X-VectorDB-Session", std::string(32, 'a'));
    httplib::Response res;

    // Age disposable records directly instead of sleeping or changing the clock.
    auto first = spaces.acquire(req, res);
    if (!first) throw std::runtime_error("valid session rejected");
    std::weak_ptr<Workspace> previous = first;
    first->used -= std::chrono::minutes(29);
    first.reset();
    auto current = spaces.acquire(req, res);
    if (!current || current != previous.lock()) throw std::runtime_error("expired early");
    current->used -= std::chrono::minutes(31);
    if (spaces.acquire(req, res) != current) throw std::runtime_error("evicted in-use workspace");
    current->used -= std::chrono::minutes(31);
    current.reset();
    if (!spaces.acquire(req, res) || !previous.expired())
        throw std::runtime_error("idle workspace retained");

    req.method = "POST";
    req.path = "/doc/search";
    for (char session : {'a', 'b', 'c', 'd', 'e'}) {
        req.headers.clear();
        req.set_header("X-VectorDB-Session", std::string(32, session));
        if (session != 'e') {
            for (int i = 0; i < 30; ++i) {
                httplib::Response allowed;
                if (!spaces.acquire(req, allowed)) throw std::runtime_error("quota reached early");
            }
        }
        httplib::Response blocked;
        if (spaces.acquire(req, blocked) || blocked.status != 429)
            throw std::runtime_error("hourly session or process quota exceeded");
    }
    std::cerr << "PASS hosted expiry, in-flight pinning and 30/120 POST limits\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (hosted && modelOrigin != "test")) return 1;
    const int port = std::stoi(argv[1]);
    if (port < 1 || port > 65535) return 1;
    check_numeric_documents();
    check_document_indexes();
    if (hosted) check_workspaces();
    Workspaces spaces;
    ModelClient models("http://127.0.0.1:" + std::to_string(port), "fixture");
    httplib::Server server;
    configureServer(server, spaces, models, hosted ? nullptr : scoreFixture);
    const int bound = server.bind_to_any_port("127.0.0.1");
    if (bound < 1) return 1;
    std::cout << "fixture " << bound << std::endl;
    return server.listen_after_bind() ? 0 : 1;
}
