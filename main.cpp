#include "httplib.h"
#include "collection_api.h"
#include <iostream>
#include <charconv>
#include <limits>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <mutex>
#include <unordered_map>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <cstdlib>
#include <memory>
#include <regex>

static std::string env(const char* name, const std::string& fallback = "") {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

static const std::string modelOrigin = env("MODEL_ORIGIN");
static const bool hosted = !modelOrigin.empty();
static const std::string portSetting = env("PORT","8080");
static const std::string appOrigin = env("APP_ORIGIN", "http://localhost:" + portSetting);

using collections::Json;

struct DemoConfig {
    Json encoder;
    std::vector<VectorItem> items;
    int dimension;

    explicit DemoConfig(const std::string& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("Cannot open " + path);
        auto config = collections::parse(std::string(std::istreambuf_iterator<char>(file), {}));
        encoder = config.at("encoder");
        const auto& weights = encoder.at("weights");
        const auto& groups = encoder.at("groups");
        if (!weights.is_array() || weights.empty() || !groups.is_array() || groups.empty())
            throw std::runtime_error("Expected encoder groups and weights");
        auto check = [](const Json& value) {
            if (!value.is_number() || std::abs(value.get<double>()) > VectorDB::coordinateLimit)
                throw std::runtime_error("Invalid demo coordinate");
        };
        check(encoder.at("baseline"));
        check(encoder.at("floor"));
        for (const auto& w : weights) check(w);
        std::set<std::string> ids;
        for (const auto& group : groups) {
            auto id = collections::text(group, "id");
            collections::text(group, "label");
            if (!ids.insert(id).second || !group.at("keywords").is_array())
                throw std::runtime_error("Invalid demo group");
            for (const auto& word : group.at("keywords"))
                if (!word.is_string() || word == "") throw std::runtime_error("Invalid demo keyword");
        }
        dimension = int(weights.size() * groups.size());
        const auto& records = config.at("items");
        if (!records.is_array() || (hosted && records.size() > VectorDB::demoLimit))
            throw std::runtime_error("Invalid demo record list");
        for (const auto& item : records) {
            auto category = collections::text(item, "category");
            const auto& vector = item.at("embedding");
            if (!ids.count(category) || !vector.is_array() || vector.size() != size_t(dimension))
                throw std::runtime_error("Invalid demo category or dimension");
            for (const auto& x : vector) check(x);
            items.push_back({0,collections::text(item,"metadata"),category,vector.get<std::vector<float>>()});
        }
    }
};

const DemoConfig& demoConfig() {
    static const DemoConfig config(env("GRAPHVDB_DEMO_FILE", "demo.json"));
    return config;
}

constexpr int docDefaultK = 3, docMaxK = 5, chunksPerInsert = 4, chunksPerSession = 24;
constexpr int idleMinutes = 30;

std::string jS(const std::string& s) {
    return Json(s).dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string jVec(const std::vector<float>& v, bool precise = false) {
    std::ostringstream ss; ss << '[';
    for (size_t i = 0; i < v.size(); i++) {
        if (i) ss << ',';
        if (precise) {
            char buffer[64];
            auto end = std::to_chars(buffer, buffer + sizeof buffer, v[i]).ptr;
            ss.write(buffer,end-buffer);
        } else ss << std::fixed << std::setprecision(4) << v[i];
    }
    return ss.str() + ']';
}

// Legacy routes return their existing error fields when a payload is malformed.
Json objectBody(const std::string& body) {
    try {
        auto parsed = collections::parse(body);
        if (parsed.is_object()) return parsed;
    } catch (const collections::Error&) {}
    return Json::object();
}

std::string stringField(const Json& body, const char* key) {
    auto it = body.find(key);
    return it != body.end() && it->is_string() ? it->get<std::string>() : "";
}

int documentK(const Json& body) {
    auto it = body.find("k");
    if (it == body.end() || !it->is_number_integer()) return docDefaultK;
    return int(std::clamp(it->get<double>(), 1.0, double(docMaxK)));
}

std::vector<float> embeddingField(const Json& body, size_t dims, float limit) {
    auto it = body.find("embedding");
    if (it == body.end() || !it->is_array() || it->size() != dims) return {};
    std::vector<float> v;
    v.reserve(dims);
    for (const auto& value : *it) {
        if (!value.is_number() || std::abs(value.get<double>()) > limit) return {};
        v.push_back(value.get<float>());
    }
    return v;
}

std::vector<float> demoVector(const std::string& input) {
    std::vector<float> values;
    std::istringstream stream(input);
    std::string token;
    if (input.empty() || input.back() == ',') return {};
    while (std::getline(stream, token, ',')) {
        auto first = token.find_first_not_of(" \r\n\t");
        if (first == std::string::npos || values.size() >= size_t(demoConfig().dimension)) return {};
        const auto end = token.data() + token.find_last_not_of(" \r\n\t") + 1;
        if (token[first] == '+') {
            ++first;
            if (first == token.size() || token[first] == '-') return {};
        }
        float value;
        auto parsed = std::from_chars(token.data()+first, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) ||
            std::abs(value) > VectorDB::coordinateLimit) return {};
        values.push_back(value);
    }
    return values;
}

template<typename T>
T parseNumber(const std::string& text, const char* field) {
    T number;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument(std::string("Invalid integer for ") + field);
    return number;
}

VectorDB::Query readQuery(const httplib::Request& req, bool graphOnly = false) {
    // httplib collapses identical key/value pairs, so also check the raw field count.
    if (req.target.find('?') != std::string::npos &&
        req.params.size() != 1 + std::size_t(std::count(req.target.begin(), req.target.end(), '&')))
        throw std::invalid_argument("Duplicate or empty query field");
    VectorDB::Query q;
    if (!graphOnly && req.has_param("v") == req.has_param("sourceId"))
        throw std::invalid_argument("Supply exactly one of v or sourceId");
    for (const auto& [key, value] : req.params) {
        if (req.get_param_value_count(key) != 1 || (value.empty() && key!="category"))
            throw std::invalid_argument("Duplicate or empty query field");
        if (key == "metric") q.metric = value;
        else if (key == "M") q.settings.M = parseNumber<int>(value, "M");
        else if (key == "efConstruction") q.settings.efConstruction = parseNumber<int>(value, "efConstruction");
        else if (key == "seed") q.settings.seed = parseNumber<std::uint32_t>(value, "seed");
        else if (key == "build" && (value == "0" || value == "1")) q.build = value == "1";
        else if (graphOnly) throw std::invalid_argument("Invalid graph parameter");
        else if (key == "category") q.category=value;
        else if (key == "nlist") q.nlist = parseNumber<int>(value, "nlist");
        else if (key == "nprobe") q.nprobe = parseNumber<int>(value, "nprobe");
        else if (key == "efSearch") q.efSearch = parseNumber<int>(value, "efSearch");
        else if (key == "diagnostics" && (value == "0" || value == "1")) q.diagnostics = value == "1";
        else if (key == "trace" && (value == "0" || value == "1")) {
            if (value == "1" && !req.has_param("traceLimit")) q.traceLimit = SearchTrace::maxEvents;
        } else if (key == "traceLimit") {
            q.traceLimit = parseNumber<int>(value,"traceLimit");
            if (req.get_param_value("trace") != "1" || q.traceLimit < 1 || q.traceLimit > SearchTrace::maxEvents)
                throw std::invalid_argument("Invalid trace limit or tracing disabled");
        }
        else if (key == "v") {
            q.vector = demoVector(value);
            if (q.vector.size() != size_t(demoConfig().dimension))
                throw std::invalid_argument("Expected " + std::to_string(demoConfig().dimension) + " finite coordinates in v");
        }
        else if (key == "algo") q.algo = value;
        else if (key == "k") q.k = parseNumber<int>(value, "k");
        else if (key == "revision") q.revision = parseNumber<std::uint64_t>(value, "revision");
        else if (key == "instanceId") {
            if (value.size() > 128 || value.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
                throw std::invalid_argument("Invalid instanceId");
            q.instanceId = value;
        } else if (key == "sourceId" || key == "excludeId") {
            const int id = parseNumber<int>(value, key.c_str());
            if (id < 1) throw std::invalid_argument("IDs must be positive");
            (key == "sourceId" ? q.sourceId : q.excludeId) = id;
        } else throw std::invalid_argument("Unknown query field");
    }
    return q;
}

void writeVersion(std::ostream& out, const VectorDB::Version& v) {
    out << "\"instanceId\":" << jS(v.instanceId) << ",\"revision\":" << v.revision;
}

void writeGraph(std::ostream& out, const VectorDB::BuildInfo& graph) {
    out << "\"instanceId\":" << jS(graph.instanceId) << ",\"revision\":" << graph.revision
        << ",\"buildId\":" << jS(graph.buildId) << ",\"metric\":" << jS(graph.metric)
        << ",\"M\":" << graph.settings.M << ",\"baseCapacity\":" << 2*graph.settings.M
        << ",\"efConstruction\":" << graph.settings.efConstruction
        << ",\"seed\":" << graph.settings.seed << ",\"buildUs\":" << graph.buildUs
        << ",\"payloadBytes\":" << graph.payloadBytes
        << ",\"components\":" << graph.components << ",\"unreachable\":" << graph.unreachable
        << ",\"entryPoint\":" << graph.entryPoint
        << ",\"topLayer\":" << graph.topLayer << ",\"nodeCount\":" << graph.nodeCount;
    auto counts = [&](const char* name, const std::vector<int>& values) {
        out << ',' << jS(name) << ":[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i) out << ',';
            out << values[i];
        }
        out << ']';
    };
    counts("nodesPerLayer", graph.nodesPerLayer);
    counts("edgesPerLayer", graph.edgesPerLayer);
}

void graphError(httplib::Response& res, const VectorDB::GraphRequired& e) {
    res.status = 422;
    res.set_content("{\"error\":" + jS(e.what()) + ",\"buildRequired\":true}", "application/json");
}

void writeMethod(std::ostream& out, const VectorDB::SearchOut& method, const VectorDB::Query& q) {
    if (!method.error.empty()) {
        out << "\"algo\":" << jS(method.algo) << ",\"status\":\"error\",\"message\":" << jS(method.error)
            << ",\"buildRequired\":" << (method.buildRequired ? "true" : "false");
        return;
    }
    out << "\"algo\":" << jS(method.algo) << ",\"latencyUs\":" << method.us
        << ",\"exact\":" << (method.exact ? "true" : "false")
        << ",\"fullTraversal\":" << (method.fullTraversal ? "true" : "false")
        << ",\"results\":[";
    for (size_t i = 0; i < method.hits.size(); ++i) {
        const auto& h = method.hits[i];
        if (i) out << ',';
        out << "{\"id\":" << h.id << ",\"metadata\":" << jS(h.meta)
            << ",\"category\":" << jS(h.cat) << ",\"distance\":" << h.dist
            << ",\"embedding\":" << jVec(h.emb) << '}';
    }
    out << ']';
    auto report=collections::coverage(method.requestedK,method.eligibleCount,method.hits.size(),method.budget);
    if (q.category) report["distanceEvaluations"]=method.distanceEvaluations;
    if (method.algo=="ivfflat" && !method.ivf) report["ivfflat"]=collections::emptyProbes();
    for (const auto& field:report.items()) out << ',' << jS(field.key()) << ':' << field.value().dump();
    if (method.ivf) {
        const auto& build = *method.ivf;
        auto info = collections::ivfDetails(build.index,method.probes,method.eligibleCount);
        info["buildId"] = build.id;
        info["buildUs"] = build.buildUs;
        out << ",\"ivfflat\":" << info.dump() << ",\"buildId\":" << jS(build.id);
    }
    if (method.eligibleCount && (method.ivf || method.recall))
        out << ",\"recall\":" << (method.recall ? collections::Json(*method.recall).dump() : "null")
            << ",\"missingIds\":" << collections::Json(method.missingIds).dump();
    if (method.replay) {
        auto id = method.graph ? method.graph->buildId : method.ivf ? method.ivf->id : "";
        out << ",\"trace\":" << collections::describeTrace(*method.replay,method.algo,id,
            method.ivf ? &method.ivf->index : nullptr,method.missingIds).dump();
    }
    if (method.graph) {
        out << ",\"hnsw\":{";
        writeGraph(out, *method.graph);
        out << ",\"efSearch\":" << q.efSearch << ",\"effectiveEfSearch\":" << method.effectiveEfSearch;
        if (method.trace) {
            const auto& t = *method.trace;
            out << ",\"diagnostics\":{\"visitedNodes\":" << t.visited.size()
                << ",\"distanceCount\":" << t.distanceCount << ",\"stopReason\":" << jS(t.stopReason) << '}';
        }
        out << '}';
    }
}

void handleQuery(const httplib::Request& req, httplib::Response& res, VectorDB& db, bool compare) {
    auto error = [&](int status, const char* message) {
        res.status = status;
        res.set_content("{\"error\":" + jS(message) + "}", "application/json");
    };
    try {
        const auto q = readQuery(req);
        if (compare && q.traceLimit) throw std::invalid_argument("Tracing is available on Search only");
        const auto result = db.execute(q, compare);
        std::ostringstream out;
        out << '{' << std::setprecision(std::numeric_limits<Score>::max_digits10);
        writeVersion(out, result.version);
        out << ",\"metric\":" << jS(q.metric) << ",\"k\":" << q.k;
        if (q.sourceId) out << ",\"sourceId\":" << q.sourceId;
        if (q.excludeId) out << ",\"excludeId\":" << q.excludeId;
        if (q.category) out << ",\"filter\":{\"category\":" << jS(*q.category) << '}';
        out << ",\"vector\":" << jVec(result.vector,true) << ',';
        if (compare) {
            out << "\"itemCount\":" << result.version.count;
            out << ",\"eligibleCount\":" << result.methods.front().eligibleCount;
            for (const auto& method : result.methods) if (method.error.empty())
                out << ",\"" << method.algo << "Us\":" << method.us;
            out << ",\"methods\":[";
            for (size_t i = 0; i < result.methods.size(); ++i) {
                if (i) out << ',';
                out << '{';
                writeMethod(out, result.methods[i], q);
                out << '}';
            }
            out << ']';
        } else writeMethod(out, result.methods.front(), q);
        out << '}';
        res.set_content(out.str(), "application/json");
    } catch (const VectorDB::InvalidGraph& e) {
        error(422, e.what());
    } catch (const VectorDB::GraphRequired& e) {
        graphError(res, e);
    } catch (const VectorDB::Stale& e) {
        error(409, e.what());
    } catch (const std::out_of_range& e) {
        error(404, e.what());
    } catch (const std::invalid_argument& e) {
        error(400, e.what());
    }
}

void cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", appOrigin);
    res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, X-GraphVDB-Session");
    res.set_header("Cache-Control", "no-store");
}

// =====================================================================
//  TEXT CHUNKER
// =====================================================================

std::vector<std::string> chunkText(const std::string& text,
                                   int chunkWords = 250, int overlapWords = 30)
{
    std::istringstream ss(text);
    std::vector<std::string> words;
    std::string w;
    while (ss >> w) words.push_back(w);

    if (words.empty()) return {};
    if ((int)words.size() <= chunkWords) return {text};

    std::vector<std::string> chunks;
    int step = chunkWords - overlapWords;
    for (int i = 0; i < (int)words.size(); i += step) {
        int end = std::min(i + chunkWords, (int)words.size());
        std::string chunk;
        for (int j = i; j < end; j++) { if (j > i) chunk += ' '; chunk += words[j]; }
        chunks.push_back(chunk);
        if (end == (int)words.size()) break;
    }
    return chunks;
}

// =====================================================================
//  OLLAMA CLIENT  — wraps local Ollama REST API
//  Install:  https://ollama.com
//  Models:   ollama pull nomic-embed-text
//            ollama pull llama3.2
// =====================================================================

class ModelClient {
    const std::string origin, key;

    void configure(httplib::Client& cli) const {
        cli.set_connection_timeout(hosted ? 10 : 3, 0);
        cli.set_read_timeout(160, 0);
        if (hosted) {
            cli.set_default_headers({{"Authorization", "Bearer " + key}});
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            cli.set_ca_cert_path("/etc/ssl/certs/ca-certificates.crt");
            cli.enable_server_certificate_verification(true);
#endif
        }
    }

public:
    ModelClient(const std::string& endpoint, const std::string& apiKey)
        : origin(endpoint), key(apiKey) {}

    // Hosted inference has a fixed model contract. Local installations may use another pair.
    const std::string embedModel = hosted ? "nomic-embed-text" : env("OLLAMA_EMBED_MODEL","nomic-embed-text");
    const std::string genModel = hosted ? "llama3.2:1b" : env("OLLAMA_GEN_MODEL","llama3.2");
    const int embeddingDimensions = hosted ? 768 : parseNumber<int>(env("OLLAMA_EMBED_DIMS","768"),"OLLAMA_EMBED_DIMS");

    bool isAvailable() {
        httplib::Client cli(origin);
        configure(cli);
        cli.set_read_timeout(10, 0);
        auto res = cli.Get(hosted ? "/api/inference" : "/api/tags");
        return res && res->status == 200;
    }

    // Returns empty vector if Ollama is not running or model not found
    std::vector<float> embed(const std::string& text) {
        httplib::Client cli(origin);
        configure(cli);
        auto body = Json{{"model",embedModel},{"prompt",text}}.dump();
        auto res = cli.Post(hosted ? "/api/inference" : "/api/embeddings", body, "application/json");
        if (!res || res->status != 200) return {};
        return embeddingField(objectBody(res->body), embeddingDimensions, std::numeric_limits<float>::max());
    }

    // An unavailable generator returns an empty answer.
    std::string generate(const std::string& prompt) {
        httplib::Client cli(origin);
        configure(cli);
        cli.set_read_timeout(180, 0);
        auto body = Json{{"model",genModel},{"prompt",prompt},{"stream",false}}.dump();
        auto res = cli.Post(hosted ? "/api/inference" : "/api/generate", body, "application/json");
        if (!res || res->status != 200) return {};
        return stringField(objectBody(res->body), "response");
    }
};

// =====================================================================
//  DOCUMENT DATABASE  — HNSW over real Ollama embeddings
// =====================================================================

struct DocItem {
    int         id;
    std::string title;
    std::string text;
    std::vector<float> emb;
};

class DocumentDB {
    std::unordered_map<int, DocItem> store;
    HNSW       hnsw;
    BruteForce bf;       // brute force fallback for small sets
    std::mutex mu;
    int nextId = 1;
    int dims   = 0;      // determined from first inserted embedding

    // Preserve the existing float32 scores at the document retrieval cutoff.
    static Score documentCosine(const std::vector<float>& a, const std::vector<float>& b) {
        float dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += a[i]*b[i];
            na += a[i]*a[i];
            nb += b[i]*b[i];
        }
        if (na < 1e-9f || nb < 1e-9f) return 1;
        return 1.0f - dot / (std::sqrt(na) * std::sqrt(nb));
    }

public:
    DocumentDB() : hnsw(documentCosine) {}

    // Validate the entire document and recheck capacity under the publication lock.
    std::vector<int> insertBatch(std::vector<DocItem> chunks, size_t limit = 0) {
        std::lock_guard<std::mutex> lk(mu);
        if (chunks.empty() || (limit && store.size() + chunks.size() > limit)) return {};
        const auto dimension = dims ? size_t(dims) : chunks.front().emb.size();
        for (const auto& chunk : chunks) validateVector(chunk.emb, dimension);
        std::vector<int> ids;
        for (auto& item : chunks) {
            item.id = nextId++;
            auto vector = std::make_shared<const VectorItem>(VectorItem{item.id,item.title,"doc",item.emb});
            hnsw.insert(vector);
            bf.insert(vector);
            ids.push_back(item.id);
            store.emplace(item.id, std::move(item));
        }
        dims = int(dimension);
        return ids;
    }

    int insert(const std::string& title, const std::string& text, const std::vector<float>& emb) {
        return insertBatch({{0,title,text,emb}}).front();
    }

    // Semantic search — returns top-k most similar chunks
    std::vector<std::pair<float, DocItem>> search(
        const std::vector<float>& q, int k, float max_dist = 0.7f)
    {
        std::lock_guard<std::mutex> lk(mu);
        if (store.empty()) return {};
        validateVector(q,dims);
        auto raw = (store.size() < 10)
                   ? bf.knn(q, k, documentCosine)
                   : hnsw.knn(q, k, VectorDB::defaultEfSearch);
        std::vector<std::pair<float, DocItem>> out;
        for (auto& [d, id] : raw)
            if (store.count(id) && d <= max_dist) out.push_back({float(d), store[id]});
        return out;
    }

    bool remove(int id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!store.count(id)) return false;
        store.erase(id); hnsw.remove(id); bf.remove(id);
        return true;
    }

    std::vector<DocItem> all() {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<DocItem> r;
        for (auto& [id, v] : store) r.push_back(v);
        return r;
    }

    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return store.size();
    }

    int getDims() { std::lock_guard<std::mutex> lk(mu); return dims; }
};

// =====================================================================
//  DEMO DATA
// =====================================================================

void loadDemo(VectorDB& db) {
    for (const auto& item : demoConfig().items)
        db.insert(item.metadata,item.category,item.emb,cosine);
}

// =====================================================================
//  HTTP SERVER
// =====================================================================

struct Workspace {
    collections::Registry collections{demoConfig().dimension};
    DocumentDB docDB;
    std::chrono::steady_clock::time_point used;
    int requests = 0;
    Workspace() { loadDemo(collections.demo); }
};

// A tab's randomly generated key never goes into a URL or browser history.
// The local app retains its original single workspace.
class Workspaces {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<Workspace>> sessions;
    Clock::time_point hour = Clock::now();
    int requests = 0;
public:
    std::shared_ptr<Workspace> acquire(const httplib::Request& req, httplib::Response& res) {
        std::string id = hosted ? req.get_header_value("X-GraphVDB-Session") : "";
        if (hosted) {
            static const std::regex key("[a-f0-9]{32}");
            bool publicRead = req.method == "GET" && req.path.rfind("/doc/", 0) != 0;
            if (!(id.empty() && publicRead) && !std::regex_match(id, key)) {
                res.status = 400;
                res.set_content(R"({"error":"Missing session key"})", "application/json");
                return {};
            }
        }
        std::lock_guard<std::mutex> guard(mutex);
        auto now = Clock::now();
        if (hosted) {
            for (auto it = sessions.begin(); it != sessions.end();) {
                if (now - it->second->used > std::chrono::minutes(idleMinutes) && it->second.use_count() == 1)
                    it = sessions.erase(it);
                else ++it;
            }
            if (sessions.size() >= 128 && !sessions.count(id)) {
                res.status = 429;
                res.set_content(R"({"error":"Demo is busy. Try again later."})", "application/json");
                return {};
            }
        }
        auto& space = sessions[id];
        if (!space) space = std::make_shared<Workspace>();
        space->used = now;
        if (hosted && req.method == "POST" && req.path.rfind("/doc/", 0) == 0) {
            if (now - hour >= std::chrono::hours(1)) {
                hour = now;
                requests = 0;
                for (auto& entry : sessions) entry.second->requests = 0;
            }
            if (requests >= 120 || space->requests >= 30) {
                res.status = 429;
                res.set_content(R"({"error":"Hourly AI demo limit reached. Try again later."})", "application/json");
                return {};
            }
            ++requests;
            ++space->requests;
        }
        return space;
    }
};

// Both dependencies must outlive the handlers registered on svr.
void configureServer(httplib::Server& svr, Workspaces& workspaces, ModelClient& models) {
    if (hosted) {
        // Render handles browser keep-alive. Use a fresh upstream connection
        // so a bodyless DELETE cannot stall the next request to this server.
        svr.set_keep_alive_max_count(1);
        svr.set_payload_max_length(32768);
        svr.new_task_queue = [] { return new httplib::ThreadPool(8, 8, 32); };
    }
    svr.Get("/healthz", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"ok":true})", "application/json");
    });

    auto scoped = [&](auto handler) {
        return [&, handler](const httplib::Request& req, httplib::Response& res) {
            cors(res);
            auto space = workspaces.acquire(req, res);
            if (space) handler(req, res, space->collections.demo, space->docDB);
        };
    };

    if (!hosted) {
        auto store=std::make_shared<collections::snapshots::Store>(
            env("GRAPHVDB_SNAPSHOT_DIR",".graphvdb/snapshots"));
        auto local = [&,store](const httplib::Request& req, httplib::Response& res) {
            cors(res);
            if (auto space = workspaces.acquire(req, res))
                collections::handle(space->collections, *store, req, res);
        };
        svr.Get("/snapshots",local);
        svr.Post("/snapshots/open",local);
        svr.Get("/collections", local);
        svr.Post("/collections", local);
        svr.Get(R"(/collections/([^/]+)/(vectors|indexes))", local);
        svr.Post(R"(/collections/([^/]+)/(vectors|indexes|search|compare|save))", local);
        const char* itemPath = R"(/collections/([^/]+)/(vectors)/([^/]+))";
        svr.Put(itemPath, local);
        svr.Delete(itemPath, local);
    }

    // CORS preflight
    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        cors(res); res.status = 204;
    });

    // ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────

    svr.Get("/search", scoped([](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) { handleQuery(req, res, db, false); }));

    svr.Get("/benchmark", scoped([](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) { handleQuery(req, res, db, true); }));

    svr.Post("/insert", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        const auto body = objectBody(req.body);
        auto meta = stringField(body, "metadata"), cat = stringField(body,"category");
        auto emb = embeddingField(body, db.dims, VectorDB::coordinateLimit);
        if (meta.empty() || emb.empty() || (body.contains("category") && !body.at("category").is_string())) {
            res.set_content("{\"error\":\"invalid body\"}", "application/json"); return;
        }
        const bool tooLong = hosted && (meta.size() > 500 || cat.size() > 32);
        int id = tooLong ? 0 : db.insert(meta, cat, emb, cosine, hosted ? VectorDB::demoLimit : 0);
        if (!id) {
            res.set_content(R"({"error":"Demo vector limit reached"})", "application/json"); return;
        }
        res.set_content("{\"id\":" + std::to_string(id) + "}", "application/json");
    }));

    svr.Delete(R"(/delete/(\d+))", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        int id;
        try { id = parseNumber<int>(req.matches[1].str(), "id"); }
        catch (const std::invalid_argument&) {
            res.status = 400;
            res.set_content(R"({"error":"Invalid ID"})", "application/json");
            return;
        }
        bool ok = db.remove(id);
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json");
    }));

    svr.Get("/items", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        VectorDB::Version version;
        auto items = db.all(&version);
        const bool versioned = req.get_param_value("versioned") == "1";
        std::ostringstream ss;
        if (versioned) {
            ss << '{';
            writeVersion(ss, version);
            auto demo = collections::capabilities();
            const VectorDB::Query query;
            demo["dimension"] = db.dims;
            demo["ivfflat"]["nlist"] = IVFFlat::demoLists(items.size());
            demo["encoder"] = demoConfig().encoder;
            demo["coordinateLimit"] = VectorDB::coordinateLimit;
            demo["defaultAlgorithm"] = query.algo;
            demo["defaultMetric"] = query.metric;
            demo["documents"] = {{"provider",hosted ? "SageMaker" : "Ollama"},
                                 {"embedModel",models.embedModel},{"genModel",models.genModel},
                                 {"defaultK",docDefaultK},{"maxK",docMaxK}};
            if (hosted) {
                demo["documents"]["idleMinutes"] = idleMinutes;
                demo["documents"]["chunksPerInsert"] = chunksPerInsert;
            }
            ss << ",\"demo\":" << demo.dump();
            const HnswSettings defaults;
            ss << ",\"localCollections\":" << (hosted ? "false" : "true");
            ss << ",\"hnswDefaults\":{\"M\":" << defaults.M
               << ",\"efConstruction\":" << defaults.efConstruction
               << ",\"efSearch\":" << VectorDB::defaultEfSearch
               << ",\"minM\":" << HnswSettings::minM << ",\"maxM\":" << HnswSettings::maxM
               << ",\"maxBreadth\":" << HnswSettings::maxBreadth
               << ",\"autoBuildLimit\":" << VectorDB::demoLimit << "},\"items\":";
        }
        ss << '[';
        for (size_t i = 0; i < items.size(); i++) {
            if (i) ss << ',';
            auto& v = items[i];
            ss << "{\"id\":"        << v.id
               << ",\"metadata\":"  << jS(v.metadata)
               << ",\"category\":"  << jS(v.category)
               << ",\"embedding\":" << jVec(v.emb,versioned) << '}';
        }
        ss << ']';
        if (versioned) ss << '}';
        res.set_content(ss.str(), "application/json");
    }));

    svr.Get("/hnsw-info", scoped([](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        VectorDB::BuildInfo info;
        HNSW::GraphInfo gi;
        try {
            gi = db.hnswInfo(readQuery(req, true), &info);
        } catch (const VectorDB::InvalidGraph& e) {
            res.status = 422;
            res.set_content("{\"error\":" + jS(e.what()) + "}", "application/json");
            return;
        } catch (const VectorDB::GraphRequired& e) {
            return graphError(res, e);
        } catch (const std::invalid_argument& e) {
            res.status = 400;
            res.set_content("{\"error\":" + jS(e.what()) + "}", "application/json");
            return;
        }
        std::ostringstream ss;
        ss << '{';
        writeGraph(ss, info);
        ss << ",\"nodes\":[";
        for (size_t i = 0; i < gi.nodes.size(); i++) {
            if (i) ss << ',';
            auto& n = gi.nodes[i];
            ss << "{\"id\":" << n.id << ",\"metadata\":" << jS(n.metadata)
               << ",\"category\":" << jS(n.category) << ",\"maxLyr\":" << n.maxLyr << '}';
        }
        ss << "],\"edges\":[";
        for (size_t i = 0; i < gi.edges.size(); i++) {
            if (i) ss << ',';
            auto& e = gi.edges[i];
            ss << "{\"src\":" << e.src << ",\"dst\":" << e.dst << ",\"lyr\":" << e.lyr << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json");
    }));

    // ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────

    // POST /doc/insert  {"title":"...","text":"..."}
    // Chunks the text, embeds each chunk via Ollama, stores in DocumentDB
    svr.Post("/doc/insert", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& docDB) {
        const auto body = objectBody(req.body);
        auto title = stringField(body, "title");
        auto text = stringField(body, "text");
        auto chunks = chunkText(text);
        if (title.empty() || chunks.empty()) {
            res.set_content(R"({"error":"need title and text"})", "application/json");
            return;
        }
        auto overLimit = [&] {
            res.set_content(Json{{"error","Use a shorter title or document. Limit " +
                std::to_string(chunksPerInsert) + " chunks per insert and " +
                std::to_string(chunksPerSession) + " per session."}}.dump(), "application/json");
        };
        if (hosted && (chunks.size() > chunksPerInsert || docDB.size() + chunks.size() > chunksPerSession ||
                       title.size() > 300 || text.size() > 16000)) return overLimit();

        std::vector<DocItem> pending;
        for (size_t i = 0; i < chunks.size(); ++i) {
            auto emb = models.embed(chunks[i]);
            if (emb.empty()) {
                res.set_content(R"({"error":"Embedding unavailable. Please retry in a moment."})", "application/json");
                return;
            }
            std::string chunkTitle = chunks.size() > 1
                ? title + " [" + std::to_string(i+1) + "/" + std::to_string(chunks.size()) + "]"
                : title;
            pending.push_back({0,chunkTitle,chunks[i],std::move(emb)});
        }
        auto ids = docDB.insertBatch(std::move(pending), hosted ? chunksPerSession : 0);
        if (ids.empty()) return overLimit();

        std::ostringstream ss;
        ss << "{\"ids\":[";
        for (size_t i = 0; i < ids.size(); i++) { if (i) ss << ','; ss << ids[i]; }
        ss << "],\"chunks\":" << chunks.size()
           << ",\"dims\":"    << docDB.getDims() << '}';
        res.set_content(ss.str(), "application/json");
    }));

    // DELETE /doc/delete/123
    svr.Delete(R"(/doc/delete/(\d+))", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& docDB) {
        int id;
        try { id = parseNumber<int>(req.matches[1].str(), "id"); }
        catch (const std::invalid_argument&) {
            res.status = 400;
            res.set_content(R"({"error":"Invalid ID"})", "application/json");
            return;
        }
        bool ok = docDB.remove(id);
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json");
    }));

    // GET /doc/list
    svr.Get("/doc/list", scoped([&](const httplib::Request&, httplib::Response& res,
            VectorDB&, DocumentDB& docDB) {
        auto docs = docDB.all();
        std::ostringstream ss; ss << '[';
        for (size_t i = 0; i < docs.size(); i++) {
            if (i) ss << ',';
            // Truncate text preview to 120 chars
            const auto& content = docs[i].text;
            size_t end = 0;
            for (int chars = 0; end < content.size() && chars < 120; ++chars) {
                ++end;
                while (end < content.size() && (content[end] & 0xc0) == 0x80) ++end;
            }
            auto preview = content.substr(0,end);
            if (end < content.size()) preview += "…";
            ss << "{\"id\":" << docs[i].id
               << ",\"title\":" << jS(docs[i].title)
               << ",\"preview\":" << jS(preview)
               << ",\"words\":"  << (int)std::count(docs[i].text.begin(), docs[i].text.end(), ' ') + 1
               << '}';
        }
        ss << ']';
        res.set_content(ss.str(), "application/json");
    }));

    // POST /doc/search {"question":"...","k":3}
    // Fast retrieval for the UI visualizer
    svr.Post("/doc/search", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& docDB) {
        const auto body = objectBody(req.body);
        auto question = stringField(body, "question");
        int k = documentK(body);
        if (question.empty() || question.size() > 2000) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        auto qEmb = models.embed(question);
        if (qEmb.empty()) {
            res.set_content("{\"error\":\"Embedding unavailable. Please retry.\"}", "application/json"); return;
        }

        auto hits = docDB.search(qEmb, k);

        std::ostringstream ss;
        ss << "{\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "]}";
        res.set_content(ss.str(), "application/json");
    }));

    // POST /doc/ask  {"question":"...","k":3}
    // Full RAG pipeline: embed → retrieve → generate
    svr.Post("/doc/ask", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& docDB) {
        const auto body = objectBody(req.body);
        auto question = stringField(body, "question");
        int k = documentK(body);
        if (question.empty() || question.size() > 2000) {
            res.set_content("{\"error\":\"need question\"}", "application/json"); return;
        }

        // Step 1: embed the question
        auto qEmb = models.embed(question);
        if (qEmb.empty()) {
            res.set_content("{\"error\":\"Embedding unavailable. Please retry.\"}", "application/json"); return;
        }

        // Step 2: retrieve top-k relevant chunks
        auto hits = docDB.search(qEmb, k);

        // Step 3: build prompt
        std::ostringstream ctx;
        for (int i = 0; i < (int)hits.size(); i++) {
            ctx << "[" << (i+1) << "] " << hits[i].second.title << ":\n"
                << hits[i].second.text << "\n\n";
        }
        std::string prompt =
            "You are a helpful assistant. Answer the user's question directly. "
            "Use the provided context if it contains relevant information. "
            "If it doesn't, just use your own general knowledge. "
            "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
            "Just answer the question naturally.\n\n"
            "Context:\n" + ctx.str() +
            "Question: " + question + "\n\n"
            "Answer:";

        // Step 4: generate answer
        auto answer = models.generate(prompt);
        if (answer.empty()) {
            res.set_content(R"({"error":"Generation unavailable. Please retry in a moment."})", "application/json"); return;
        }

        // Step 5: return everything
        std::ostringstream ss;
        ss << "{\"answer\":" << jS(answer)
           << ",\"model\":"  << jS(models.genModel)
           << ",\"contexts\":[";
        for (size_t i = 0; i < hits.size(); i++) {
            if (i) ss << ',';
            ss << "{\"id\":"       << hits[i].second.id
               << ",\"title\":"    << jS(hits[i].second.title)
               << ",\"text\":"     << jS(hits[i].second.text)
               << ",\"distance\":" << std::fixed << std::setprecision(4) << hits[i].first << '}';
        }
        ss << "],\"docCount\":" << docDB.size() << '}';
        res.set_content(ss.str(), "application/json");
    }));

    // GET /status
    svr.Get("/status", scoped([&](const httplib::Request&, httplib::Response& res,
            VectorDB& db, DocumentDB& docDB) {
        bool up = models.isAvailable();
        std::ostringstream ss;
        ss << "{\"ollamaAvailable\":"  << (up ? "true" : "false")
           << R"(,"provider":)" << jS(hosted ? "SageMaker" : "Ollama")
           << ",\"embedModel\":"       << jS(models.embedModel)
           << ",\"genModel\":"         << jS(models.genModel)
           << ",\"docCount\":"         << docDB.size()
           << ",\"docDims\":"          << docDB.getDims()
           << ",\"demoDims\":"         << db.dims
           << ",\"demoCount\":"        << db.size() << '}';
        res.set_content(ss.str(), "application/json");
    }));

    svr.Get("/stats", scoped([&](const httplib::Request&, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        std::ostringstream ss;
        std::vector<std::string> builds;
        const auto version = db.version(&builds);
        ss << '{';
        writeVersion(ss, version);
        const auto methods = collections::capabilities();
        ss << ",\"count\":" << version.count
           << ",\"buildIds\":" << collections::Json(builds).dump()
           << ",\"dims\":" << db.dims
           << ",\"algorithms\":" << methods.at("algorithms").dump()
           << ",\"metrics\":" << methods.at("metrics").dump() << '}';
        res.set_content(ss.str(), "application/json");
    }));

    // Serve index.html
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        if (hosted) { res.set_content(R"({"service":"GraphVDB"})", "application/json"); return; }
        std::ifstream f("index.html");
        if (!f.is_open()) { res.status = 404; return; }
        res.set_content(
            std::string(std::istreambuf_iterator<char>(f),
                        std::istreambuf_iterator<char>()),
            "text/html");
    });
}

#ifndef GRAPHVDB_NO_MAIN
int main() try {
    const int port = parseNumber<int>(portSetting,"PORT");
    if (port < 1 || port > 65535) throw std::invalid_argument("PORT must be between 1 and 65535");
    const auto key = env("INFERENCE_KEY");
    if (hosted && (key.size() < 32 || modelOrigin.rfind("https://",0) != 0 ||
                   appOrigin.rfind("https://",0) != 0)) {
        std::cerr << "Missing HTTPS deployment configuration" << std::endl;
        return 1;
    }
    std::cout << "GraphVDB on port " << port << " using "
              << (hosted ? "SageMaker" : "local Ollama") << std::endl;

    demoConfig();
    Workspaces workspaces;
    ModelClient models(hosted ? modelOrigin : env("OLLAMA_URL","http://127.0.0.1:11434"), key);
    if (models.embeddingDimensions < 1) {
        std::cerr << "OLLAMA_EMBED_DIMS must be positive\n";
        return 1;
    }
    httplib::Server svr;
    configureServer(svr, workspaces, models);
    return svr.listen(hosted ? "0.0.0.0" : "127.0.0.1", port) ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "Cannot start GraphVDB: " << e.what() << '\n';
    return 1;
}
#endif
