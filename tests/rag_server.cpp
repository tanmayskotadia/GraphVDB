// Exercise the real handlers with a loopback-only model endpoint. The production
// entry point and deployment configuration checks remain in the normal build.
#define GRAPHVDB_NO_MAIN
#include "../main.cpp"

#include <stdexcept>

namespace {
void check_numeric_documents() {
    DocumentDB docs;
    std::vector<float> query(768);
    query[0] = 1;
    auto insert = [&](float x) {
        auto v = query;
        v[0] = x;
        v[1] = std::sqrt(1.0f-x*x);
        auto base = docs.pin();
        auto view = docs.insertBatch(base, "fixture", "", "text", chunkText("text"), {v}, "fixture", 768);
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
        return docs.insertBatch(base, "fixture", "", "text", chunkText("text"), {query}, model, dims);
    };
    if (tryInsert("other", 768) || tryInsert("fixture", 16) || docs.pin() != base)
        throw std::runtime_error("Model or dimension mismatch published");
    docs.reset();
    if (tryInsert("fixture", 768) || docs.pin()->instanceId == base->instanceId || !docs.pin()->store.empty())
        throw std::runtime_error("Reset retained a stale view");
    std::cerr << "PASS model identity, dimension and reset checks\n";
    std::cerr << "PASS numeric DocumentDB 9/10/9 chunks and cosine cutoff without a provider\n";
}

void check_workspaces() {
    Workspaces spaces;
    httplib::Request req;
    req.method = "GET";
    req.path = "/doc/list";
    req.set_header("X-GraphVDB-Session", std::string(32, 'a'));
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
        req.set_header("X-GraphVDB-Session", std::string(32, session));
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
    if (hosted) check_workspaces();
    Workspaces spaces;
    ModelClient models("http://127.0.0.1:" + std::to_string(port), "fixture");
    httplib::Server server;
    configureServer(server, spaces, models);
    const int bound = server.bind_to_any_port("127.0.0.1");
    if (bound < 1) return 1;
    std::cout << "fixture " << bound << std::endl;
    return server.listen_after_bind() ? 0 : 1;
}
