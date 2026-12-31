#include "../third_party/httplib.h"
#include "collection_api.h"
#include "document_search.h"
#include "document_context.h"
#include "document_grounding.h"
#include <atomic>
#include <future>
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

// Refuse values which would quietly turn into a different (zero) coordinate
// when an encoded double is stored as float32.
static bool validCoordinate(const Json& value, float limit) {
    if (!value.is_number()) return false;
    const double x = value.get<double>();
    return std::isfinite(x) && std::abs(x) <= limit && (x == 0 || float(x) != 0);
}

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
            if (!validCoordinate(value, VectorDB::coordinateLimit))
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
                if (!word.is_string() || word.get_ref<const std::string&>().find_first_not_of(" \t\r\n")==std::string::npos)
                    throw std::runtime_error("Invalid demo keyword");
        }
        if (weights.size() > std::numeric_limits<int>::max()/groups.size())
            throw std::runtime_error("Demo dimension is too large");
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
    static const DemoConfig config(env("VECTORDB_DEMO_FILE", "config/demo.json"));
    return config;
}

constexpr int docDefaultK = 3, docMaxK = 5, chunksPerInsert = 4, chunksPerSession = 24;
constexpr size_t passageWords = 250, passageOverlap = 30, maxQuestionBytes = 2000;
constexpr size_t hostedTitleBytes = 300, hostedTextBytes = 16000, hostedCategoryBytes = 32;
constexpr size_t hostedMetadataBytes = 500;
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
        if (!validCoordinate(value,limit)) return {};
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
        double value;
        auto parsed = std::from_chars(token.data()+first, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) ||
            std::abs(value) > VectorDB::coordinateLimit || (value != 0 && float(value)==0)) return {};
        values.push_back(float(value));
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

void checkQueryKeys(const httplib::Request& req) {
    // httplib collapses identical key/value pairs, so also check the raw field count.
    if (req.target.find('?') != std::string::npos &&
        req.params.size() != 1 + std::size_t(std::count(req.target.begin(), req.target.end(), '&')))
        throw std::invalid_argument("Duplicate or empty query field");
    for (const auto& [key, value] : req.params)
        if (req.get_param_value_count(key) != 1 || (value.empty() && key!="category"))
            throw std::invalid_argument("Duplicate or empty query field");
}

// Unversioned deletes remain available to legacy clients. A misspelled or
// incomplete version must never silently turn into an unconditional delete.
void checkDeleteVersion(const httplib::Request& req) {
    checkQueryKeys(req);
    if (!req.params.empty() && (req.params.size()!=2 || !req.has_param("instanceId") || !req.has_param("revision")))
        throw std::invalid_argument("Expected one dataset instance and revision.");
}

VectorDB::Query readQuery(const httplib::Request& req, bool graphOnly = false) {
    checkQueryKeys(req);
    VectorDB::Query q;
    if (!graphOnly && req.has_param("v") == req.has_param("sourceId"))
        throw std::invalid_argument("Supply exactly one of v or sourceId");
    for (const auto& [key, value] : req.params) {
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
            << ",\"embedding\":" << jVec(h.emb,true) << '}';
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
    res.set_header("Access-Control-Allow-Headers", "Content-Type, X-VectorDB-Session");
    res.set_header("Cache-Control", "no-store");
}

// =====================================================================
//  TEXT CHUNKER
// =====================================================================

struct Passage {
    size_t startByte, endByte, words;
    std::string text;
    std::string heading;
    contextual::Description context;

    std::string retrievalText() const { return context.compose(text); }
};

// Use the same stream tokenization as legacy indexing. Byte offsets refer to
// the original string, including whitespace between words and at its edges.
std::vector<Passage> chunkText(const std::string& text,
                               size_t chunkWords = passageWords, size_t overlapWords = passageOverlap)
{
    if (overlapWords >= chunkWords) throw std::invalid_argument("Overlap must be smaller than the chunk.");
    std::istringstream stream(text);
    std::vector<size_t> starts;
    std::string word;
    while (stream >> std::ws && !stream.eof()) {
        starts.push_back(size_t(stream.tellg()));
        stream >> word;
    }
    if (starts.empty()) return {};
    if (starts.size() <= chunkWords) return {{0, text.size(), starts.size(), text}};

    std::vector<Passage> chunks;
    for (size_t first = 0; first < starts.size(); first += chunkWords - overlapWords) {
        const size_t end = std::min(first + chunkWords, starts.size());
        const size_t from = first ? starts[first] : 0;
        const size_t to = end == starts.size() ? text.size() : starts[end];
        std::istringstream window(text.substr(from, to - from));
        std::string normalized;
        while (window >> word) {
            if (!normalized.empty()) normalized += ' ';
            normalized += word;
        }
        chunks.push_back({from, to, end - first, std::move(normalized)});
        if (end == starts.size()) break;
    }
    return chunks;
}

// Only these locally authored failure messages may reach the browser.
struct ScoringError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Optional loopback worker. A missing or invalid configuration must never
// prevent normal retrieval from starting, including on a hosted server.
static retrieval::PairScorer localPairScorer() {
    if (hosted || env("VECTORDB_RERANK_PORT").empty()) return {};
    int port, timeout;
    try {
        port = parseNumber<int>(env("VECTORDB_RERANK_PORT"), "VECTORDB_RERANK_PORT");
        timeout = parseNumber<int>(env("VECTORDB_RERANK_TIMEOUT_MS"), "VECTORDB_RERANK_TIMEOUT_MS");
        if (port < 1 || port > 65535 || timeout < 1 || timeout > 60000)
            throw std::invalid_argument("Invalid reranker settings");
    } catch (const std::invalid_argument&) {
        std::cerr << "Local reranking disabled. Check worker port and timeout.\n";
        return {};
    }
    return [port, timeout](const std::string& question, const std::vector<retrieval::PairPassage>& passages) {
        using namespace std::chrono;
        const auto end = steady_clock::now() + milliseconds(timeout);
        // Both processes share the local clock. Queue time counts against the same deadline.
        const auto deadline = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count() + timeout;
        Json body = {{"query", question}, {"deadlineMs", deadline}, {"passages", Json::array()}};
        constexpr size_t maxBytes = 128 * 1024; // worker HTTP envelope, including JSON escaping
        size_t bytes = question.size();
        for (const auto& p : passages) {
            bytes += p.title.size() + p.text.size();
            if (bytes > maxBytes) throw ScoringError("The passage scoring request is too large.");
            body["passages"].push_back({{"id", p.id}, {"title", p.title}, {"text", p.text}});
        }
        const auto payload = body.dump();
        if (payload.size() > maxBytes) throw ScoringError("The passage scoring request is too large.");

        httplib::Client client("127.0.0.1", port);
        // httplib reports a timeout before the response line as Error::Read.
        // Round the socket wait up so it cannot expire just before our deadline
        // and look like an early disconnect. The deadline still gates results.
        const auto budget = std::chrono::ceil<milliseconds>(end - steady_clock::now());
        if (budget.count() <= 0) throw ScoringError("Passage scoring timed out.");
        client.set_connection_timeout(budget);
        client.set_read_timeout(budget);
        client.set_write_timeout(budget);
        client.set_max_timeout(budget);
        client.set_payload_max_length(16384);
        // Send the bounded body immediately. httplib otherwise waits up to a
        // second for 100 Continue on large bodies, even with a shorter budget.
        const httplib::Headers headers{{"Expect", ""}};
        auto response = client.Post("/score", headers, payload, "application/json");
        if (steady_clock::now() >= end || response.error() == httplib::Error::Timeout ||
            response.error() == httplib::Error::ConnectionTimeout || (response && response->status == 504))
            throw ScoringError("Passage scoring timed out.");
        if (response && response->status == 400)
            throw ScoringError("The scorer rejected the input.");
        if (!response || response->status != 200)
            throw ScoringError("The passage scorer is unavailable.");
        auto reply = collections::parse(response->body);
        const auto& rows = reply.at("scores");
        if (!rows.is_array() || rows.size() != passages.size())
            throw std::runtime_error("Invalid score batch");
        retrieval::PairBatch batch;
        batch.model = collections::text(reply, "model");
        batch.revision = collections::text(reply, "revision");
        batch.device = collections::text(reply, "device");
        batch.maxTokens = int(collections::number(reply, "maxTokens"));
        batch.batches = int(collections::number(reply, "batches", 1, passages.size()));
        if (batch.device != "CPU" || !reply.at("elapsedMs").is_number())
            throw std::runtime_error("Invalid worker metadata");
        batch.elapsedMs = reply.at("elapsedMs").get<double>();
        if (!std::isfinite(batch.elapsedMs) || batch.elapsedMs < 0 || batch.elapsedMs >= timeout)
            throw std::runtime_error("Invalid worker timing");
        for (const auto& row : rows) {
            if (!row.at("score").is_number() || !row.at("truncated").is_boolean())
                throw std::runtime_error("Invalid score");
            batch.scores.push_back({int(collections::number(row, "id")), row.at("score").get<double>(),
                                    int(collections::number(row, "tokens", 1, batch.maxTokens)),
                                    row.at("truncated").get<bool>()});
        }
        if (steady_clock::now() >= end) throw ScoringError("Passage scoring timed out.");
        return batch; // rerank validates the entire ID set and finite scores.
    };
}

// =====================================================================
//  OLLAMA CLIENT  — wraps local Ollama REST API
//  Install:  https://ollama.com
//  Models:   ollama pull nomic-embed-text
//            ollama pull llama3.2
// =====================================================================

class ModelClient {
    const std::string origin, key;
    std::mutex generator;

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

    Json localModel(const char* path) const {
        httplib::Client cli(origin);
        configure(cli);
        auto res = cli.Get(path);
        if (res && res->status == 200) {
            auto data = objectBody(res->body);
            if (data.contains("models") && data.at("models").is_array()) {
                for (const auto& row : data.at("models")) {
                    auto name = stringField(row, "name");
                    if ((name == genModel || name == genModel + ":latest") &&
                        !stringField(row, "digest").empty() && !row.contains("remote_model"))
                        return row;
                }
            }
        }
        throw contextual::GenerationError("Local context model unavailable. Check the installed model and retry.");
    }

public:
    ModelClient(const std::string& endpoint, const std::string& apiKey)
        : origin(endpoint), key(apiKey) {}

    // Hosted inference has a fixed model contract. Local installations may use another pair.
    const std::string embedModel = hosted ? "nomic-embed-text" : env("OLLAMA_EMBED_MODEL","nomic-embed-text");
    const std::string genModel = hosted ? "llama3.2:1b" : env("OLLAMA_GEN_MODEL","llama3.2");
    const int embeddingDimensions = hosted ? 768 : parseNumber<int>(env("OLLAMA_EMBED_DIMS","768"),"OLLAMA_EMBED_DIMS");
    const int contextWindow = hosted ? 0 : parseNumber<int>(env("VECTORDB_CONTEXT_WINDOW","0"),"VECTORDB_CONTEXT_WINDOW");

    bool contextEnabled() const {
        static const std::regex loopback(R"(http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?)");
        return contextWindow > contextual::outputTokens && std::regex_match(origin, loopback);
    }

    contextual::Description contextModel(const std::string& version) const {
        using contextual::GenerationError;
        if (!contextEnabled()) throw GenerationError("Context generation is disabled.");
        contextual::Description c;
        c.model = genModel;
        c.modelRevision = stringField(localModel("/api/tags"), "digest");
        c.templateVersion = version;
        httplib::Client cli(origin);
        configure(cli);
        auto res = cli.Post("/api/show", Json{{"model",genModel}}.dump(), "application/json");
        auto data = res && res->status == 200 ? objectBody(res->body) : Json::object();
        const auto& info = data["model_info"];
        auto key = stringField(info, "general.architecture") + ".context_length";
        if (data.contains("remote_model") || stringField(info, "tokenizer.ggml.model") != "gpt2" ||
            !info.contains(key) || !info.at(key).is_number_integer() || info.at(key) <= 0)
            throw GenerationError("Cannot verify the local byte-level tokenizer and context limit.");
        c.window = int(std::min<double>(contextWindow, info.at(key).get<double>()));
        return c;
    }

    void describe(const contextual::Prompt& prompt, contextual::Description& c) {
        using namespace contextual;
        std::unique_lock<std::mutex> lock(generator, std::try_to_lock);
        if (!lock) throw GenerationError("Generator is busy. Retry in a moment.");
        httplib::Client cli(origin);
        configure(cli);
        Json body = {{"model",genModel},{"prompt",prompt.text},{"stream",false},{"raw",true},
                     {"truncate",false},{"shift",false},
                     {"options",{{"num_gpu",0},{"num_ctx",c.window},{"num_predict",outputTokens},
                                 {"temperature",0},{"stop",{"\n","\""}}}}};
        c.coverage = prompt.coverage;
        ++c.calls;
        auto res = cli.Post("/api/generate", body.dump(), "application/json");
        auto data = res && res->status == 200 ? objectBody(res->body) : Json::object();
        auto validCount = [&](const char* key, int limit) {
            return data.contains(key) && data.at(key).is_number_integer() &&
                   data.at(key) > 0 && data.at(key) <= limit;
        };
        auto prefix = trim(stringField(data, "response"));
        if (stringField(data, "model") != genModel || data["done"] != true || data["done_reason"] != "stop" ||
            !validCount("prompt_eval_count", c.window - outputTokens) || !validCount("eval_count", outputTokens) ||
            prefix.empty() || prefix.size() > 512 || prefix.find_first_of("\r\n") != std::string::npos)
            throw GenerationError("Invalid or incomplete context description. Retry or choose metadata.");
        auto active = localModel("/api/ps");
        if (active["size_vram"] != 0 || active["digest"] != c.modelRevision ||
            !active["context_length"].is_number_integer() || active["context_length"] < c.window)
            throw GenerationError("Could not verify the CPU, model revision or running context window.");
        c.inputTokens = data["prompt_eval_count"];
        c.generatedTokens = data["eval_count"];
        c.prefix = std::move(prefix);
        c.mode = "generated";
    }

    bool isAvailable(std::vector<std::string>& missing) {
        httplib::Client cli(origin);
        configure(cli);
        cli.set_read_timeout(10, 0);
        auto res = cli.Get(hosted ? "/api/inference" : "/api/tags");
        if (!res || res->status != 200) return false;
        const auto data = objectBody(res->body);
        if (hosted || !data.contains("models")) return data.contains("ready") && data.at("ready")==true;
        const auto& tags=data.at("models");
        if (!tags.is_array()) return false;
        for (const auto& expected : {embedModel,genModel}) {
            if (std::none_of(tags.begin(),tags.end(),[&](const Json& tag) {
                auto name=stringField(tag,"name");
                return name==expected || name==expected+":latest";
            })) missing.push_back(expected);
        }
        return missing.empty();
    }

    // Every document index uses cosine. A zero vector has no direction, and
    // accepting it would produce arbitrary dense hits and break IVF training.
    std::vector<float> embed(const std::string& text) {
        httplib::Client cli(origin);
        configure(cli);
        auto body = Json{{"model",embedModel},{"prompt",text}}.dump();
        auto res = cli.Post(hosted ? "/api/inference" : "/api/embeddings", body, "application/json");
        if (!res || res->status != 200) return {};
        auto data = objectBody(res->body);
        if (data.contains("model") && data.at("model") != embedModel) return {};
        auto vector = embeddingField(data, embeddingDimensions, std::numeric_limits<float>::max());
        if (std::none_of(vector.begin(), vector.end(), [](float x) { return x != 0; })) return {};
        return vector;
    }

    // An unavailable generator returns an empty answer.
    std::string generate(const std::string& prompt) {
        std::unique_lock<std::mutex> lock(generator, std::defer_lock);
        if (contextEnabled()) lock.lock();
        httplib::Client cli(origin);
        configure(cli);
        cli.set_read_timeout(180, 0);
        auto body = Json{{"model",genModel},{"prompt",prompt},{"stream",false}}.dump();
        auto res = cli.Post(hosted ? "/api/inference" : "/api/generate", body, "application/json");
        if (!res || res->status != 200) return {};
        const auto data = objectBody(res->body);
        // Older providers return just the response string. Honor completion
        // and identity metadata when present instead of publishing partial text.
        if ((data.contains("model") && data.at("model") != genModel) ||
            (data.contains("done") && data.at("done") != true) ||
            (data.contains("done_reason") && data.at("done_reason") != "stop")) return {};
        const auto answer = stringField(data, "response");
        return contextual::trim(answer).empty() ? "" : answer;
    }

    // Ollama reports the count for the complete templated prompt. A one-token
    // preflight uses the same generator, tokenizer and template as extraction.
    // Discard its output and disable both truncation and context shifting.
    void extract(grounding::Evidence& evidence, Json& result, const std::function<bool()>& current) {
        using namespace grounding;
        using contextual::GenerationError;
        if (!evidence.answerable()) return;
        std::lock_guard<std::mutex> lock(generator);
        httplib::Client cli(origin);
        configure(cli);
        auto invoke = [&](const std::string& prompt, bool measure) {
            // A workspace can change while this request waits for the model
            // or between review calls. Stop sending stale source material.
            if (!current()) throw GenerationError("Documents changed. Refresh and retry.");
            Json body = {{"model",genModel},{"prompt",prompt},{"stream",false}};
            if (hosted) body["grounded"] = measure ? "measure" : "extract";
            else {
                body.update({{"format","json"},{"shift",false},{"truncate",false},
                             {"options",{{"num_ctx",window},{"num_predict",measure ? 1 : outputTokens},
                                         {"num_gpu",0},{"temperature",0}}}});
            }
            auto res = cli.Post(hosted ? "/api/inference" : "/api/generate",body.dump(),"application/json");
            if (res && res->status == 400 && measure) return Json{{"status","source_only"}};
            if (!res || res->status != 200) throw GenerationError("Document answer service unavailable. Please retry.");
            return objectBody(res->body);
        };
        int reviewBudget = window;
        auto checked = [&](std::string prompt, bool selection) -> Json {
            Json counts;
            for (;;) {
                // Bytes upper-bound the gateway's UTF-16 character count.
                if (prompt.size() <= gatewayLimit) {
                    counts = invoke(prompt,true);
                    if (counts["model"] == genModel && counts["done"] == true &&
                        counts["prompt_eval_count"].is_number_integer() && counts["prompt_eval_count"] > 0) {
                        if (counts["prompt_eval_count"] <= window-outputTokens) break;
                    } else if (counts["status"] != "source_only") return nullptr;
                }
                if (!selection || !evidence.shorten()) return nullptr;
                prompt = evidence.prompt();
            }
            if (!selection) {
                reviewBudget -= counts["prompt_eval_count"].get<int>();
                if (reviewBudget < 0) return nullptr;
            }
            auto reply = invoke(prompt,false);
            if (reply["model"] != genModel || reply["done"] != true ||
                reply["done_reason"] != "stop" || !reply["prompt_eval_count"].is_number_integer() ||
                reply["prompt_eval_count"] != counts["prompt_eval_count"] ||
                !reply["eval_count"].is_number_integer() || reply["eval_count"] <= 0 ||
                reply["eval_count"] > outputTokens) return nullptr;
            Json usage = {{"inputTokens",reply["prompt_eval_count"]},{"generatedTokens",reply["eval_count"]}};
            if (selection) result.update(usage);
            else result["reviews"].push_back(usage);
            return objectBody(stringField(reply,"response"));
        };
        auto sourceOnly = [&] {
            result["status"] = "source_only";
            result["warnings"].push_back("Could not verify the complete answer within the model budget.");
        };
        const auto claim = checked(evidence.prompt(),true);
        if (claim.is_null()) return sourceOnly();
        const auto* chosen = evidence.resolve(claim);
        if (!chosen) return;

        // Bound total CPU work for a single request. Never drop unchecked
        // alternatives to manufacture agreement.
        std::string answer;
        for (const auto& s : evidence.sources) {
            const auto review = checked(evidence.review(s),false);
            if (review.is_null()) return sourceOnly();
            auto detail = evidence.detail(s,review);
            if (!detail || (detail->empty() && chosen == &s)) return;
            if (detail->empty()) continue;
            if (!answer.empty() && answer != *detail) return;
            answer = std::move(*detail);
        }
        for (auto& row : result["contexts"])
            if (row["id"] == chosen->chunkId) row["label"] = chosen->label;
        result["status"] = "ok";
        result["answer"] = chosen->text;
        result["citations"].push_back({{"label",chosen->label},{"chunkId",chosen->chunkId},
            {"documentId",chosen->documentId},{"startByte",chosen->startByte},
            {"endByte",chosen->startByte+chosen->text.size()},{"quote",chosen->text}});
    }
};

// =====================================================================
//  DOCUMENT DATABASE
// =====================================================================

struct DocumentSource {
    int id;
    std::string title, category, text;
    std::uint64_t revision;
    std::string heading;
};

struct DocItem {
    int id;
    size_t ordinal;
    std::string title;
    Passage passage;
    std::shared_ptr<const DocumentSource> source;
    Record vector;

    std::string original() const {
        return source->text.substr(passage.startByte, passage.endByte - passage.startByte);
    }

    Json metadata() const {
        return {{"id", id}, {"documentId", source->id}, {"documentTitle", source->title},
                {"ordinal", ordinal}, {"category", source->category}, {"startByte", passage.startByte},
                {"endByte", passage.endByte}, {"revision", source->revision}, {"contextMode", passage.context.mode}};
    }

    Json indexing() const {
        const auto& c = passage.context;
        auto row = metadata();
        row.update({{"heading", passage.heading}, {"prefix", c.prefix}, {"sourceRevision", source->revision},
                    {"generationCalls", c.calls}, {"coverage", c.coverage}, {"contextModel", c.model},
                    {"modelRevision", c.modelRevision}, {"templateVersion", c.templateVersion},
                    {"inputTokens", c.inputTokens}, {"generatedTokens", c.generatedTokens},
                    {"contextWindow", c.window}, {"fallback", c.fallback}, {"cached", c.cached}});
        return row;
    }

    Json context(const retrieval::Hit& hit, size_t rank, bool details, const std::string& mode) const {
        Json row = {{"id", id}, {"title", title}, {"distance", nullptr}};
        if (hit.denseRank) {
            std::ostringstream rounded;
            rounded << std::fixed << std::setprecision(4) << hit.distance;
            row["distance"] = std::stod(rounded.str());
        }
        if (!details) return row;
        row.update(metadata());
        row["denseRank"] = hit.denseRank ? Json(hit.denseRank) : Json(nullptr);
        row["denseScore"] = hit.denseRank ? Json(hit.distance) : Json(nullptr);
        if (mode.empty()) return row;
        row["rank"] = rank;
        const bool tfidf = hit.lexicalMethod == retrieval::KeywordMethod::Tfidf;
        row["bm25Rank"] = !tfidf && hit.lexicalRank ? Json(hit.lexicalRank) : Json(nullptr);
        row["bm25Score"] = !tfidf && hit.lexicalRank ? Json(hit.lexicalScore) : Json(nullptr);
        row["tfidfRank"] = tfidf && hit.lexicalRank ? Json(hit.lexicalRank) : Json(nullptr);
        row["tfidfScore"] = tfidf && hit.lexicalRank ? Json(hit.lexicalScore) : Json(nullptr);
        row["matchedTerms"] = hit.matchedTerms;
        row["rrfScore"] = mode == "hybrid" ? Json(hit.rrfScore) : Json(nullptr);
        if (mode == "hybrid") row["fusedRank"] = hit.fusedRank;
        if (hit.pair) {
            row["rerankScore"] = hit.pair->score;
            row["rerankTokens"] = hit.pair->tokens;
            row["rerankTruncated"] = hit.pair->truncated;
        }
        return row;
    }
};

struct DocFilter {
    std::optional<std::string> category;
    std::optional<std::unordered_set<int>> documentIds;

    bool matches(const DocItem& item) const {
        return (!category || *category == item.source->category) &&
               (!documentIds || documentIds->count(item.source->id));
    }
};

enum class JobState { running, cancelled, committing };
struct IndexProgress {
    std::atomic<JobState> state{JobState::running};
    std::atomic<size_t> completed{0};
};

class DocumentDB {
    // Preserve float32 scores at the classic cutoff, but use the same
    // scale-independent calculation as the cosine collection indexes.
    static Score documentCosine(const std::vector<float>& a, const std::vector<float>& b) {
        return float(collectionCosine(a, b));
    }

public:
    struct DocumentIVF {
        std::string id = VectorDB::newInstance();
        IVFFlat index;

        DocumentIVF(const std::vector<Record>& rows, int nlist)
            : index(rows, "cosine", nlist, HnswSettings{}.seed) {}
    };

    struct View {
        std::string instanceId = VectorDB::newInstance();
        std::uint64_t revision = 0;
        int nextId = 1, dims = 0;
        std::string model;
        std::unordered_map<int, std::shared_ptr<const DocItem>> store;
        HNSW hnsw{documentCosine};
        BruteForce bf;
        retrieval::KeywordIndex keywords;
        std::shared_ptr<const DocumentIVF> ivf;

        Json version() const {
            return {{"instanceId", instanceId}, {"revision", revision}};
        }

        bool compatible(const std::string& name, int dimension) const {
            return !dims || (dims == dimension && model == name);
        }

        std::set<int> eligibleIds(const DocFilter& filter) const {
            std::set<int> ids;
            for (const auto& [id, item] : store)
                if (filter.matches(*item)) ids.insert(id);
            return ids;
        }

        std::string defaultAlgorithm() const {
            return store.size() < 10 ? "bruteforce" : "hnsw";
        }

        std::string buildId(const std::string& method) const {
            if (method == "hnsw") return instanceId + "-hnsw-" + std::to_string(revision);
            if (method == "ivfflat" && ivf) return ivf->id;
            return {};
        }

        Json ivfStatus() const {
            return {{"ready", bool(ivf)}, {"buildId", ivf ? Json(ivf->id) : Json(nullptr)},
                    {"nlist", ivf ? int(ivf->index.summary().centers.size()) : IVFFlat::demoLists(store.size())},
                    {"nprobe", IVFFlat::defaultProbes}, {"metric", "cosine"}};
        }

        std::vector<Neighbor> dense(const std::vector<float>& q, int depth, const std::set<int>& ids,
                                    const std::string& method, int nprobe) const {
            if (ids.empty()) return {};
            validateVector(q, dims);
            const Eligibility eligible(ids);
            if (method == "hnsw") {
                FilterBudget budget;
                return hnsw.knn(q, depth, VectorDB::defaultEfSearch, nullptr, nullptr,
                                ids.size() == store.size() ? nullptr : &eligible, &budget);
            }
            if (method == "ivfflat") {
                if (!ivf) throw std::invalid_argument("Build the document IVF-Flat index first.");
                IVFFlat::Probe work;
                return ivf->index.knnWhere(q, depth, nprobe, work, documentCosine,
                    [&](const Record& row) { return eligible.contains(row->id); });
            }
            if (method != "bruteforce") throw std::invalid_argument("Unknown document index.");
            if (ids.size() == store.size()) return bf.knn(q, depth, documentCosine);
            TopK best(depth);
            for (int id : ids) best.offer({documentCosine(q, store.at(id)->vector->emb), id});
            return best.sorted();
        }

        std::vector<Neighbor> search(const std::vector<float>& q, int k,
                                     const std::set<int>* filtered, std::string& method) const {
            if (dims) validateVector(q, dims);
            std::vector<Neighbor> hits;
            method = filtered ? "bruteforce" : defaultAlgorithm();
            if (filtered) {
                hits = dense(q, k, *filtered, method, 0);
            } else if (method == "bruteforce") {
                hits = bf.knn(q, k, documentCosine);
            } else {
                hits = hnsw.knn(q, k, VectorDB::defaultEfSearch);
            }
            hits.erase(std::remove_if(hits.begin(), hits.end(),
                [](const Neighbor& hit) { return hit.first > 0.7f; }), hits.end());
            return hits;
        }
    };
    using Snapshot = std::shared_ptr<const View>;

private:
    std::mutex mu;
    Snapshot current = std::make_shared<View>();

    // All indexes and the records become visible together, only if the
    // workspace still has the exact view used to stage this write.
    bool publish(const Snapshot& expected, Snapshot next) {
        std::lock_guard<std::mutex> lock(mu);
        if (current != expected) return false;
        current = std::move(next);
        return true;
    }

public:
    Snapshot pin() {
        std::lock_guard<std::mutex> lock(mu);
        return current;
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu);
        current = std::make_shared<View>();
    }

    Snapshot buildIVF(const Snapshot& base, int nlist) {
        std::vector<Record> rows;
        for (const auto& [id, item] : base->store) rows.push_back(item->vector);
        auto index = std::make_shared<const DocumentIVF>(rows, nlist);
        auto next = std::make_shared<View>(*base);
        next->ivf = std::move(index);
        return publish(base, next) ? next : nullptr;
    }

    // Stage stable identities before contacting the provider. A reindex copies
    // only live rows. Replacing the source text allocates fresh chunk IDs.
    static std::vector<DocItem> draft(const Snapshot& base, std::shared_ptr<const DocumentSource> source,
                                      std::vector<Passage> chunks) {
        std::vector<DocItem> rows;
        for (size_t i = 0; i < chunks.size(); ++i) {
            auto label = source->title;
            if (chunks.size() > 1)
                label += " [" + std::to_string(i+1) + "/" + std::to_string(chunks.size()) + "]";
            rows.push_back({base->nextId + int(i), i, std::move(label), std::move(chunks[i]), source, {}});
        }
        return rows;
    }

    Snapshot commitBatch(const Snapshot& base, std::vector<DocItem> rows, const std::string& model,
                         int dims, const std::vector<int>& replaced, IndexProgress* progress = nullptr) {
        if (rows.empty() || !base->compatible(model, dims) ||
            (hosted && (rows.size() > chunksPerInsert ||
                        base->store.size() + rows.size() > chunksPerSession))) return {};
        auto next = std::make_shared<View>(*base);
        next->model = model;
        next->dims = dims;
        next->ivf.reset();
        ++next->revision;
        for (int id : replaced) erase(*next, id);
        for (auto& row : rows) {
            const int id = row.id;
            validateVector(row.vector->emb, dims);
            next->nextId = std::max(next->nextId, id + 1);
            if (replaced.empty()) next->hnsw.insert(row.vector);
            next->bf.insert(row.vector);
            next->keywords.insert(id, row.passage.retrievalText());
            next->store.emplace(id, std::make_shared<const DocItem>(std::move(row)));
        }
        if (!replaced.empty()) rebuildGraph(*next);
        // Cancellation and the final publication have a single winner.
        auto running = JobState::running;
        if (progress && !progress->state.compare_exchange_strong(running, JobState::committing)) return {};
        return publish(base, next) ? next : nullptr;
    }

    // Removing a bridge can strand live passages. Rebuild once per batch,
    // in stable ID order, before publishing the new immutable view.
    static void rebuildGraph(View& next) {
        HNSW graph(documentCosine);
        for (int id : next.eligibleIds({})) graph.insert(next.store.at(id)->vector);
        next.hnsw = std::move(graph);
    }

    static void erase(View& next, int id) {
        next.keywords.remove(id);
        next.store.erase(id);
        next.bf.remove(id);
    }

    bool remove(int id, const Snapshot& base) {
        if (!base->store.count(id)) return false;
        auto next = std::make_shared<View>(*base);
        erase(*next, id);
        rebuildGraph(*next);
        next->ivf.reset();
        ++next->revision;
        return publish(base, next);
    }
};

// =====================================================================
//  DOCUMENT INDEXING
// =====================================================================

struct IndexResult {
    int status;
    Json data;
    static IndexResult error(int status, const std::string& message) {
        return {status, {{"error", message}}};
    }
    void send(httplib::Response& res) const {
        res.status = status;
        res.set_content(data.dump(), "application/json");
    }
};

struct DocumentBatch {
    DocumentDB::Snapshot base;
    std::vector<DocItem> rows;
    std::vector<int> replaced;
    bool details, fallback;
    std::string mode, version;

    DocumentBatch(DocumentDB::Snapshot view, const Json& body, bool reindex, bool detailed, bool enabled)
        : base(std::move(view)), details(detailed), fallback(body.contains("contextFallback") &&
          body.at("contextFallback") == "metadata"),
          mode(body.contains("contextMode") ? stringField(body, "contextMode") : "none"),
          version(body.contains("templateVersion") ? stringField(body, "templateVersion") : contextual::defaultTemplate) {
        const bool generated = mode == "generated";
        if ((!generated && mode != "none" && mode != "metadata") ||
            (body.contains("contextFallback") && !fallback && body.at("contextFallback") != "fail") ||
            (!generated && (fallback || body.contains("templateVersion"))) ||
            (version != contextual::defaultTemplate && version != contextual::sectionTemplate) ||
            (body.contains("heading") && !body.at("heading").is_string()) ||
            (body.contains("category") && !body.at("category").is_string()))
            throw std::invalid_argument("Invalid document options.");
        if (generated && !enabled)
            throw std::invalid_argument("Generated context is unavailable on this server.");

        auto title = stringField(body, "title"), text = stringField(body, "text");
        auto category = stringField(body, "category"), heading = contextual::trim(stringField(body, "heading"));
        int parent = base->nextId;
        if (reindex) {
            if (!body.contains("documentId") || !body.at("documentId").is_number_integer() ||
                body.at("documentId") < 1 || body.at("documentId") > std::numeric_limits<int>::max() ||
                !body.contains("contextMode") || body.contains("category") ||
                (body.contains("async") && !body.at("async").is_boolean()))
                throw std::invalid_argument("Expected a document ID and indexing mode.");
            parent = body.at("documentId");
            DocFilter filter;
            filter.documentIds = std::unordered_set<int>{parent};
            auto ids = base->eligibleIds(filter);
            if (ids.empty()) throw std::out_of_range("Document unavailable.");
            replaced.assign(ids.begin(), ids.end());
            const auto& old = base->store.at(replaced.front())->source;
            if (!body.contains("title")) title = old->title;
            if (!body.contains("heading")) heading = old->heading;
            if (!body.contains("text")) text = old->text;
            category = old->category;
            if (text == old->text) {
                if (contextual::trim(title).empty()) throw std::invalid_argument("Missing document title.");
                auto source = old;
                if (title != old->title || heading != old->heading)
                    source = std::make_shared<const DocumentSource>(DocumentSource{
                        parent,title,category,std::move(text),base->revision + 1,heading});
                for (int id : replaced) {
                    rows.push_back(*base->store.at(id));
                    auto& row = rows.back();
                    if (source != old) {
                        row.title = title + row.title.substr(old->title.size());
                        row.source = source;
                        row.passage.context = {};
                    }
                }
                return;
            }
        }
        if (contextual::trim(title).empty() || text.empty())
            throw std::invalid_argument("need title and text");
        auto chunks = chunkText(text);
        if (chunks.empty()) throw std::invalid_argument("need title and text");
        if (hosted && (chunks.size() > chunksPerInsert || base->store.size() + chunks.size() > chunksPerSession ||
                       title.size() > hostedTitleBytes || heading.size() > hostedTitleBytes ||
                       text.size() > hostedTextBytes || category.size() > hostedCategoryBytes))
            throw std::invalid_argument("Use a shorter title or document. Limit " +
                std::to_string(chunksPerInsert) + " chunks per insert and " +
                std::to_string(chunksPerSession) + " per session.");
        auto source = std::make_shared<const DocumentSource>(DocumentSource{
            parent, title, category, std::move(text), base->revision + 1, heading});
        rows = DocumentDB::draft(base, source, std::move(chunks));
    }

    // Consecutive live passages overlap. Never send deleted gaps to a
    // generator, or reuse a description after the available source shrinks.
    void locateSections() {
        for (size_t first = 0; first < rows.size();) {
            const auto& source = *rows[first].source;
            size_t start = rows[first].passage.startByte;
            size_t last = first;
            while (last + 1 < rows.size() && rows[last + 1].passage.startByte <= rows[last].passage.endByte)
                ++last;
            size_t end = rows[last].passage.endByte;
            auto live = std::string_view(source.text).substr(start, end-start);
            for (size_t i = first; i <= last; ++i) {
                auto& p = rows[i].passage;
                p.heading = contextual::headingAt(live, p.startByte - start, source.heading);
                if (p.context.availableStart != start || p.context.availableEnd != end) p.context = {};
                p.context.availableStart = start;
                p.context.availableEnd = end;
            }
            first = last + 1;
        }
    }

    IndexResult run(DocumentDB& db, ModelClient& models, IndexProgress& progress) {
        using namespace contextual;
        auto started = std::chrono::steady_clock::now();
        auto stale = [] { return IndexResult::error(409, "Documents changed. Refresh and retry."); };
        auto cancelled = [&] { return progress.state == JobState::cancelled; };
        auto stopped = [] { return IndexResult{200, {{"status","cancelled"}}}; };
        if (!base->compatible(models.embedModel, models.embeddingDimensions)) return stale();
        const auto& source = *rows.front().source;
        if (mode != "none") locateSections();
        Description generator;
        if (mode == "generated") {
            try {
                generator = models.contextModel(version);
            } catch (const GenerationError& error) {
                if (!fallback) return IndexResult::error(503, error.what());
            }
        }
        Json ids = Json::array(), fallbackIds = Json::array();
        int calls = 0;
        for (auto& row : rows) {
            if (cancelled()) return stopped();
            if (db.pin() != base) return stale();
            auto& p = row.passage;
            if (mode == "none") p.heading.clear();
            Description c;
            if (mode == "metadata") c.metadata(source.title, p.heading);
            if (mode == "generated") {
                // A committed row belongs to this pinned workspace, immutable
                // source revision and exact target. New drafts have no cache.
                const auto& old = p.context;
                if (old.mode == mode && old.model == generator.model && old.modelRevision == generator.modelRevision &&
                    old.templateVersion == version && old.window == generator.window) {
                    c = old;
                    c.cached = true;
                    c.calls = c.inputTokens = c.generatedTokens = 0;
                } else {
                    c = generator;
                    c.availableStart = old.availableStart;
                    c.availableEnd = old.availableEnd;
                    try {
                        if (!c.window) throw GenerationError("Missing generator.");
                        auto begin = c.availableStart;
                        auto live = std::string_view(source.text).substr(begin, c.availableEnd - begin);
                        const auto prompt = makePrompt(live, p.startByte-begin, p.endByte-begin,
                            source.title, p.heading, version, c.window, live.size() == source.text.size());
                        models.describe(prompt, c);
                    } catch (const GenerationError& error) {
                        if (!fallback) return IndexResult::error(503, error.what());
                        c.metadata(source.title, "");
                        c.fallback = true;
                        fallbackIds.push_back(row.id);
                    }
                }
            }
            if (cancelled()) return stopped();
            if (db.pin() != base) return stale();
            calls += c.calls;
            p.context = std::move(c);
            auto embedding = models.embed(p.retrievalText());
            if (embedding.empty())
                return IndexResult::error(details ? 503 : 200, "Embedding unavailable. Please retry in a moment.");
            row.vector = std::make_shared<const VectorItem>(VectorItem{
                row.id, row.title, source.category, std::move(embedding)});
            ids.push_back(row.id);
            ++progress.completed;
        }
        if (cancelled()) return stopped();
        auto view = db.commitBatch(base, std::move(rows), models.embedModel, models.embeddingDimensions,
                                   replaced, &progress);
        if (!view) return cancelled() ? stopped() : stale();
        Json result = {{"ids",ids},{"chunks",ids.size()},{"dims",view->dims}};
        if (details) {
            result.update(view->version());
            result["documentId"] = source.id;
            result["passages"] = Json::array();
            for (int id : ids) result["passages"].push_back(view->store.at(id)->indexing());
            result["generationCalls"] = calls;
            result["embeddingCalls"] = ids.size();
            result["fallbackIds"] = std::move(fallbackIds);
            result["indexingMs"] = std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now() - started).count();
        }
        return {200, std::move(result)};
    }
};

// One bounded, joinable local worker. The server owns it and joins it before
// releasing its models and workspace. Retain only the most recent job.
class ReindexJobs {
    std::mutex mu;
    std::string owner, id;
    size_t count = 0;
    std::shared_ptr<IndexProgress> progress;
    std::shared_future<IndexResult> result;

    bool busy() const {
        return result.valid() && result.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    }

public:
    IndexResult start(const std::string& session, DocumentBatch batch, DocumentDB& db, ModelClient& models) {
        if (!std::regex_match(session, std::regex("[a-f0-9]{32}")))
            return IndexResult::error(400, "A session key is required for a background job.");
        std::lock_guard<std::mutex> lock(mu);
        if (busy()) return IndexResult::error(409, "A reindex is already running. Retry shortly.");
        progress = std::make_shared<IndexProgress>();
        owner = session;
        id = VectorDB::newInstance();
        count = batch.rows.size();
        result = std::async(std::launch::async,
            [batch=std::move(batch),state=progress,&db,&models]() mutable {
                try {
                    auto work = std::move(batch);
                    return work.run(db, models, *state);
                } catch (const std::exception&) {
                    return IndexResult::error(503, "Reindex failed. Please retry.");
                }
            }).share();
        return {202, {{"jobId",id},{"total",count},{"status","running"}}};
    }

    IndexResult poll(const std::string& session, const std::string& job, bool cancel, DocumentDB& db) {
        std::lock_guard<std::mutex> lock(mu);
        if (job != id || session != owner || !result.valid())
            return IndexResult::error(404, "Reindex job unavailable.");
        if (busy()) {
            auto running = JobState::running;
            if (cancel) progress->state.compare_exchange_strong(running, JobState::cancelled);
            return {202, {{"jobId",id},{"total",count},{"completed",progress->completed.load()},
                          {"status",progress->state == JobState::cancelled ? "cancelling" : "running"}}};
        }
        auto reply = result.get();
        if (progress->state == JobState::cancelled) return {200, {{"status","cancelled"},{"jobId",id}}};
        if (reply.status == 200) {
            auto current = db.pin();
            if (reply.data.at("instanceId") != current->instanceId || reply.data.at("revision") != current->revision)
                return IndexResult::error(409, "Documents changed. Refresh and retry.");
            reply.data["status"] = "completed";
        }
        reply.data["jobId"] = id;
        return reply;
    }
};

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
        std::string id = hosted ? req.get_header_value("X-VectorDB-Session") : "";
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

// The workspace and model client must outlive the handlers registered on svr.
void configureServer(httplib::Server& svr, Workspaces& workspaces, ModelClient& models,
                     retrieval::PairScorer pairScorer = {}) {
    if (!hosted) {
        // CORS headers control reads. Check the browser's origin before a
        // cross-site write can touch the local workspace or invoke a model.
        svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
            using Decision=httplib::Server::HandlerResponse;
            if (!req.has_header("Origin")) return Decision::Unhandled;
            const auto origin=req.get_header_value("Origin");
            const auto suffix=req.local_port==80 ? std::string{} : ":"+std::to_string(req.local_port);
            if (req.get_header_value_count("Origin")==1 &&
                (origin==appOrigin || origin=="http://127.0.0.1"+suffix || origin=="http://localhost"+suffix))
                return Decision::Unhandled;
            res.status=403;
            res.set_content(R"({"error":"Open VectorDB from the local server or its configured app origin."})",
                            "application/json");
            return Decision::Handled;
        });
    }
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
            env("VECTORDB_SNAPSHOT_DIR",".vectordb/snapshots"));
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
        if (meta.find_first_not_of(" \t\r\n")==std::string::npos || emb.empty() ||
            (body.contains("category") && !body.at("category").is_string())) {
            res.set_content("{\"error\":\"invalid body\"}", "application/json"); return;
        }
        if (hosted && (meta.size()>hostedMetadataBytes || cat.size()>hostedCategoryBytes))
            return res.set_content(R"({"error":"Description or category exceeds the hosted byte limit."})","application/json");
        std::optional<VectorDB::Version> expected;
        if (body.contains("instanceId") || body.contains("revision")) {
            if (stringField(body,"instanceId").empty() || !body.contains("revision") ||
                !body.at("revision").is_number_unsigned()) {
                res.status = 400;
                return res.set_content(R"({"error":"Expected a dataset instance and revision."})","application/json");
            }
            expected = VectorDB::Version{stringField(body,"instanceId"),body.at("revision").get<std::uint64_t>()};
        }
        int id;
        try {
            id = db.insert(meta, cat, emb, cosine, hosted ? VectorDB::demoLimit : 0, expected);
        } catch (const VectorDB::Stale& e) {
            res.status = 409;
            return res.set_content(Json{{"error",e.what()}}.dump(),"application/json");
        }
        if (!id) {
            res.set_content(R"({"error":"Demo vector limit reached"})", "application/json"); return;
        }
        res.set_content("{\"id\":" + std::to_string(id) + "}", "application/json");
    }));

    svr.Delete(R"(/delete/(\d+))", scoped([&](const httplib::Request& req, httplib::Response& res,
            VectorDB& db, DocumentDB&) {
        bool ok;
        try {
            int id = parseNumber<int>(req.matches[1].str(), "id");
            std::optional<VectorDB::Version> expected;
            checkDeleteVersion(req);
            if (!req.params.empty()) {
                expected = VectorDB::Version{req.get_param_value("instanceId"),
                    parseNumber<std::uint64_t>(req.get_param_value("revision"),"revision")};
            }
            ok = db.remove(id, expected);
        } catch (const VectorDB::Stale& e) {
            res.status = 409;
            return res.set_content(Json{{"error",e.what()}}.dump(),"application/json");
        } catch (const std::invalid_argument& e) {
            res.status = 400;
            return res.set_content(Json{{"error",e.what()}}.dump(),"application/json");
        }
        res.set_content("{\"ok\":" + std::string(ok ? "true" : "false") + "}",
                        "application/json");
    }));

    svr.Get("/items", scoped([&,canRerank=bool(pairScorer)](const httplib::Request& req, httplib::Response& res,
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
            const Json bm25 = {{"value","bm25"},{"label","BM25"}};
            const Json tfidf = {{"value","tfidf"},{"label","TF-IDF"}};
            Json hybrid = {{"value","hybrid"},{"label","Hybrid"},{"usesDense",true},
                           {"lexicalMethods",Json::array({bm25,tfidf})}};
            if (canRerank) hybrid["rerankModes"] = Json::array({
                {{"value","off"},{"label","Reranking off"}},
                {{"value","prefer"},{"label","Prefer reranking"}},
                {{"value","require"},{"label","Require reranking"}}
            });
            demo["documents"] = {{"provider",hosted ? "SageMaker" : "Ollama"},
                                 {"embedModel",models.embedModel},{"genModel",models.genModel},
                                 {"retrievalModes", Json::array({
                                     {{"value",""},{"label","Semantic (classic)"}},
                                     {{"value","dense"},{"label","Dense"},{"usesDense",true}},
                                     bm25, tfidf, hybrid
                                 })},
                                 {"denseAlgorithms",{"bruteforce","hnsw","ivfflat"}},
                                 {"defaultK",docDefaultK},{"maxK",docMaxK}};
            auto& docs = demo["documents"];
            docs.update({{"chunkWords",passageWords},{"overlapWords",passageOverlap},
                         {"maxQuestionBytes",maxQuestionBytes}});
            docs["answerModes"] = Json::array({
                {{"value","general"},{"label","General answer"},{"hint","Ask AI may use general knowledge."}},
                {{"value","grounded"},{"label","Answer from my documents"},{"requiresCitation",true},
                 {"defaultRetrieval","dense"},{"hint","Open the number after a quote to see the original passage."}}
            });
            docs["contextModes"] = Json::array({
                {{"value","none"},{"label","Original text"}},
                {{"value","metadata"},{"label","Title and heading"}}
            });
            docs["canReindex"] = !hosted;
            if (models.contextEnabled()) {
                docs["contextModes"].push_back({{"value","generated"},{"label","Generated context"},
                                               {"fallback","metadata"}});
                docs["contextTemplates"] = Json::array({
                    {{"value",contextual::defaultTemplate},{"label","Subject"}},
                    {{"value",contextual::sectionTemplate},{"label","Section and time period"}}
                });
            }
            if (hosted) {
                demo["maxMetadataBytes"]=hostedMetadataBytes;
                demo["maxCategoryBytes"]=hostedCategoryBytes;
                demo["maxItems"]=VectorDB::demoLimit;
                demo["documents"]["idleMinutes"] = idleMinutes;
                demo["documents"]["chunksPerInsert"] = chunksPerInsert;
                docs.update({{"chunksPerSession",chunksPerSession},{"maxTitleBytes",hostedTitleBytes},
                             {"maxTextBytes",hostedTextBytes},{"maxCategoryBytes",hostedCategoryBytes}});
            }
            auto graphDefaults=std::move(demo.at("hnswDefaults"));
            demo.erase("hnswDefaults");
            ss << ",\"demo\":" << demo.dump();
            ss << ",\"localCollections\":" << (hosted ? "false" : "true");
            ss << ",\"hnswDefaults\":" << graphDefaults.dump() << ",\"items\":";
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

    auto docError = [](httplib::Response& res, int status, const std::string& message) {
        res.status = status;
        res.set_content(Json{{"error", message}}.dump(), "application/json");
    };
    auto stale = [docError](httplib::Response& res) {
        docError(res, 409, "Documents changed. Refresh and retry.");
    };
    auto matches = [](const Json& body, const DocumentDB::Snapshot& view) {
        return (!body.contains("instanceId") || body.at("instanceId") == view->instanceId) &&
               (!body.contains("revision") || body.at("revision") == view->revision);
    };

    auto jobs = std::make_shared<ReindexJobs>();
    auto indexDocument = scoped([&,jobs,docError,stale,matches](const httplib::Request& req,
            httplib::Response& res, VectorDB&, DocumentDB& db) {
        const bool reindex = req.path == "/doc/reindex";
        auto body = objectBody(req.body);
        const bool details = reindex || body.contains("category") || body.contains("heading") ||
            body.contains("contextMode") || body.contains("contextFallback") || body.contains("templateVersion") ||
            body.contains("instanceId") || body.contains("revision");
        if (reindex && (!body.contains("instanceId") || !body.at("instanceId").is_string() ||
                       !body.contains("revision") || !body.at("revision").is_number_unsigned()))
            return docError(res, 400, "Expected the document instance and revision.");
        auto base = db.pin();
        if (!matches(body, base)) return stale(res);
        try {
            DocumentBatch batch(base, body, reindex, details, models.contextEnabled());
            if (reindex && body.value("async", false))
                return jobs->start(req.get_header_value("X-VectorDB-Session"), std::move(batch), db, models).send(res);
            IndexProgress progress;
            batch.run(db, models, progress).send(res);
        } catch (const std::invalid_argument& e) {
            docError(res, details ? 400 : 200, e.what());
        } catch (const std::out_of_range& e) {
            docError(res, 404, e.what());
        }
    });
    svr.Post("/doc/insert", indexDocument);
    if (!hosted) {
        svr.Post("/doc/reindex", indexDocument);
        auto job = scoped([jobs](const httplib::Request& req, httplib::Response& res, VectorDB&, DocumentDB& db) {
            jobs->poll(req.get_header_value("X-VectorDB-Session"), req.matches[1].str(),
                       req.method == "DELETE", db).send(res);
        });
        svr.Get(R"(/doc/reindex/([^/]+))", job);
        svr.Delete(R"(/doc/reindex/([^/]+))", job);
    }

    svr.Delete(R"(/doc/delete/(\d+))", scoped([docError,stale](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& db) {
        try {
            checkDeleteVersion(req);
            int id = parseNumber<int>(req.matches[1].str(), "id");
            auto view = db.pin();
            if ((req.has_param("instanceId") && req.get_param_value("instanceId") != view->instanceId) ||
                (req.has_param("revision") && req.get_param_value("revision") != std::to_string(view->revision)))
                return stale(res);
            bool ok = db.remove(id, view);
            if (!ok && db.pin() != view) return stale(res);
            res.set_content(Json{{"ok", ok}}.dump(), "application/json");
        } catch (const std::invalid_argument& error) {
            docError(res, 400, error.what());
        }
    }));

    svr.Post("/doc/indexes", scoped([docError,stale,matches](const httplib::Request& req,
            httplib::Response& res, VectorDB&, DocumentDB& db) {
        const auto body = objectBody(req.body);
        auto base = db.pin();
        if (!body.contains("instanceId") || !body.contains("revision") ||
            stringField(body, "type") != "ivfflat" ||
            (body.contains("metric") && body.at("metric") != "cosine") ||
            !body.contains("nlist") || !body.at("nlist").is_number_integer() ||
            body.at("nlist") < 1 || body.at("nlist") > std::numeric_limits<int>::max())
            return docError(res, 400, "Expected a document version and a cosine IVF-Flat list count.");
        if (!matches(body, base)) return stale(res);
        try {
            auto view = db.buildIVF(base, body.at("nlist").get<int>());
            if (!view) return stale(res);
            auto result = view->version();
            result.update(view->ivfStatus());
            res.set_content(result.dump(), "application/json");
        } catch (const std::invalid_argument& e) {
            docError(res, 400, e.what());
        }
    }));

    svr.Get("/doc/list", scoped([](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& db) {
        auto view = db.pin();
        const bool details = req.get_param_value("details") == "1";
        Json rows = Json::array();
        // Keep multi-chunk documents in reading order across hash rebalances.
        for (const int id : view->eligibleIds({})) {
            const auto& item = view->store.at(id);
            const auto content = details ? item->original() : item->passage.text;
            size_t end = 0;
            for (int chars = 0; end < content.size() && chars < 120; ++chars) {
                ++end;
                while (end < content.size() && (content[end] & 0xc0) == 0x80) ++end;
            }
            auto preview = content.substr(0,end);
            if (end < content.size()) preview += "…";
            Json row = {{"id", id}, {"title", item->title}, {"preview", preview},
                        {"words", std::count(item->passage.text.begin(), item->passage.text.end(), ' ') + 1}};
            if (details) {
                row.update(item->indexing());
                row["words"] = item->passage.words;
            }
            rows.push_back(std::move(row));
        }
        if (details) {
            auto result = view->version();
            result["documents"] = std::move(rows);
            result["ivfflat"] = view->ivfStatus();
            res.set_content(result.dump(), "application/json");
        } else res.set_content(rows.dump(), "application/json");
    }));

    svr.Get(R"(/doc/source/(\d+))", scoped([docError,stale](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& db) {
        auto view = db.pin();
        if (req.get_param_value("instanceId") != view->instanceId ||
            req.get_param_value("revision") != std::to_string(view->revision)) return stale(res);
        try {
            auto it = view->store.find(parseNumber<int>(req.matches[1].str(), "id"));
            if (it == view->store.end()) return docError(res, 404, "Passage unavailable.");
            auto result = it->second->metadata();
            result["text"] = it->second->original();
            res.set_content(result.dump(), "application/json");
        } catch (const std::invalid_argument&) {
            docError(res, 400, "Invalid ID");
        }
    }));

    auto retrieve = [&,docError,stale,matches,pairScorer](const httplib::Request& req, httplib::Response& res,
            VectorDB&, DocumentDB& db) {
        const bool ask = req.path == "/doc/ask";
        const auto body = objectBody(req.body);
        const bool grounded = ask && stringField(body,"answerMode") == "grounded";
        // Filter/version-only requests already existed before the new ranking modes.
        const bool enhanced = body.contains("answerMode") || body.contains("rerank") ||
                              body.contains("retrieval") || body.contains("lexicalMethod") ||
                              body.contains("denseAlgorithm") || body.contains("nprobe") || body.contains("buildId");
        const bool details = enhanced || body.contains("filter") ||
                             body.contains("instanceId") || body.contains("revision");
        const auto mode = body.contains("retrieval") ? stringField(body, "retrieval") : "dense";
        const bool hybrid = mode == "hybrid";
        const bool useDense = mode == "dense" || hybrid;
        if (!hybrid && body.contains("lexicalMethod"))
            return docError(res, 400, "lexicalMethod requires hybrid retrieval.");
        const auto lexicalMethod = body.contains("lexicalMethod") ? stringField(body, "lexicalMethod")
                                                                  : (hybrid ? "bm25" : mode);
        const bool useKeywords = lexicalMethod == "bm25" || lexicalMethod == "tfidf";
        const auto scorer = lexicalMethod == "tfidf" ? retrieval::KeywordMethod::Tfidf : retrieval::KeywordMethod::BM25;
        const auto rerank = body.contains("rerank") ? stringField(body, "rerank") : "off";
        const auto question = stringField(body, "question");
        const int k = documentK(body);
        const bool keywordSearch = !ask && useKeywords && !useDense;
        if (!body.contains("question") || !body.at("question").is_string() ||
            question.size() > maxQuestionBytes || (!keywordSearch && contextual::trim(question).empty()))
            return docError(res, details ? 400 : 200, "need question");
        if ((mode != "dense" && !useKeywords) ||
            (!useDense && (body.contains("denseAlgorithm") || body.contains("buildId") || body.contains("nprobe"))) ||
            (body.contains("answerMode") && !grounded && (!ask || body.at("answerMode") != "general")) ||
            (rerank != "off" && (!hybrid || (rerank != "prefer" && rerank != "require"))) ||
            (details && body.contains("k") && (!body.at("k").is_number_integer() || body.at("k") != k)))
            return docError(res, 400, "Invalid retrieval options.");

        DocFilter filter;
        if (body.contains("filter")) {
            const auto& fields = body.at("filter");
            if (!fields.is_object() || fields.size() != fields.count("category") + fields.count("documentIds"))
                return docError(res, 400, "Invalid document filter.");
            if (fields.contains("category")) {
                if (!fields.at("category").is_string()) return docError(res, 400, "Invalid category.");
                filter.category = stringField(fields, "category");
            }
            if (fields.contains("documentIds")) {
                const auto& ids = fields.at("documentIds");
                if (!ids.is_array()) return docError(res, 400, "Invalid document IDs.");
                filter.documentIds.emplace();
                for (const auto& id : ids) {
                    if (!id.is_number_integer() || id < 1 || id > std::numeric_limits<int>::max())
                        return docError(res, 400, "Invalid document ID.");
                    filter.documentIds->insert(id.get<int>());
                }
            }
        }
        auto view = db.pin();
        if (!matches(body, view) || (useDense && !view->compatible(models.embedModel, models.embeddingDimensions)))
            return stale(res);
        std::string method = body.contains("denseAlgorithm") ? stringField(body, "denseAlgorithm")
                                                            : view->defaultAlgorithm();
        const bool ivf = method == "ivfflat";
        if ((!ivf && method != "bruteforce" && method != "hnsw") ||
            (body.contains("nprobe") && (!ivf || !body.at("nprobe").is_number_integer() ||
                                         body.at("nprobe") < 1)) ||
            (body.contains("buildId") && (method == "bruteforce" ||
                                          stringField(body, "buildId").empty())))
            return docError(res, 400, "Invalid dense index settings.");
        if ((ivf && !view->ivf) || (body.contains("buildId") && body.at("buildId") != view->buildId(method)))
            return docError(res, 409, "Document index unavailable or stale. Refresh and rebuild.");
        if (ivf && body.contains("nprobe") && body.at("nprobe") > view->ivf->index.summary().centers.size())
            return docError(res, 400, "nprobe exceeds the document index list count.");
        const int probes = body.value("nprobe", IVFFlat::defaultProbes);

        const bool filtered = filter.category || filter.documentIds;
        const auto ids = enhanced || filtered ? view->eligibleIds(filter) : std::set<int>{};
        const auto depth = retrieval::candidateDepth(ids.size(), k);
        Json result = {{"contexts", Json::array()}};
        if (details) result.update(view->version());
        const bool empty = ids.empty() && (enhanced || filtered);
        if (!empty && rerank == "require" && !pairScorer)
            return docError(res, 503, "Passage scoring is not configured.");
        std::vector<Neighbor> dense;
        std::vector<retrieval::LexicalHit> lexical;
        if (useDense && !empty) {
            auto embedding = models.embed(question);
            if (db.pin() != view) return stale(res);
            if (embedding.empty())
                return docError(res, details ? 503 : 200, "Embedding unavailable. Please retry.");
            try {
                dense = enhanced ? view->dense(embedding, int(depth), ids, method, probes)
                                 : view->search(embedding, k, filtered ? &ids : nullptr, method);
            } catch (const std::invalid_argument& e) {
                return docError(res, 503, e.what());
            }
        }
        if (useKeywords) lexical = view->keywords.search(question, ids, depth, scorer);
        if (details && useDense && !empty) result["denseAlgorithm"] = method;
        if (enhanced) {
            result["retrieval"] = mode;
            result["eligibleCount"] = ids.size();
            result["candidateDepth"] = depth;
            result["warnings"] = Json::array();
            if (!useDense || empty) result["denseAlgorithm"] = nullptr;
            else {
                if (method != "bruteforce") result["buildId"] = view->buildId(method);
                if (ivf) result["nprobe"] = probes;
                if (dense.size() < depth)
                    result["warnings"].push_back("The vector index returned fewer candidates than requested.");
            }
            if (useKeywords) result["tokenizer"] = retrieval::tokenizerVersion;
            if (hybrid) {
                result["lexicalMethod"] = lexicalMethod;
                Json branches = {{"dense",Json::array()}, {lexicalMethod,Json::array()}};
                for (size_t i = 0; i < size_t(k) && i < dense.size(); ++i)
                    branches["dense"].push_back(dense[i].second);
                for (size_t i = 0; i < size_t(k) && i < lexical.size(); ++i)
                    branches[lexicalMethod].push_back(lexical[i].id);
                result["comparison"] = std::move(branches);
            }
            if (ask) {
                result["answerMode"] = grounded ? "grounded" : "general";
                result["citations"] = Json::array();
            }
        }

        auto hits = retrieval::rank(dense, lexical, scorer);
        if (rerank != "off" && !hits.empty()) {
            const auto start = std::chrono::steady_clock::now();
            retrieval::PairBatch batch;
            std::string failure;
            try {
                if (!pairScorer) throw ScoringError("Passage scoring is not configured.");
                batch = retrieval::rerank(hits, question, pairScorer, [&](int id) {
                    const auto& item = *view->store.at(id);
                    return retrieval::PairPassage{id, item.source->title, item.original()};
                });
            } catch (const ScoringError& e) {
                failure = e.what();
            } catch (const std::exception&) {
                failure = "The passage scorer returned an invalid response.";
            }
            auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
            Json report = {{"mode", rerank}, {"elapsedMs", elapsed.count()}};
            if (failure.empty()) {
                report.update({{"status","applied"}, {"model",batch.model}, {"revision",batch.revision},
                               {"device",batch.device}, {"maxTokens",batch.maxTokens}, {"workerMs",batch.elapsedMs},
                               {"pairs",batch.scores.size()}, {"batches",batch.batches}});
            } else {
                if (rerank == "require") return docError(res, 503, failure);
                report.update({{"status","fallback"}, {"reason",failure}});
                result["warnings"].push_back(failure + " Kept the original hybrid order.");
            }
            result["rerank"] = std::move(report);
        }
        std::optional<grounding::Evidence> evidence;
        if (grounded) {
            evidence.emplace(question);
            for (size_t i = 0; i < hits.size() && !evidence->conflict; ++i) {
                const auto& item = *view->store.at(hits[i].id);
                evidence->consider(item.id,item.source->id,item.source->text,
                                   item.passage.startByte,item.passage.endByte,i < size_t(k));
            }
        }
        if (hits.size() > size_t(k)) hits.resize(k);
        std::ostringstream ctx;
        for (const auto& hit : hits) {
            const auto& item = *view->store.at(hit.id);
            auto row = item.context(hit, result["contexts"].size()+1, details, enhanced ? mode : "");
            if (hybrid && !hit.denseRank)
                row["reason"] = "Outside the dense candidate list.";
            if (hybrid && !hit.lexicalRank)
                row["reason"] = lexical.size() < depth ? "No matching terms." : "Outside the keyword candidate list.";
            if (grounded) row["text"] = item.original();
            else if (ask) {
                const auto evidence = item.passage.context.mode == "none" ? item.passage.text : item.original();
                row["text"] = details ? item.original() : evidence;
                ctx << "[" << result["contexts"].size()+1 << "] " << item.title << ":\n"
                    << evidence << "\n\n";
            }
            result["contexts"].push_back(std::move(row));
        }
        if (db.pin() != view) return stale(res);
        if (grounded) {
            result.update({{"answer",""},{"model",models.genModel},{"docCount",view->store.size()},
                           {"status","insufficient_evidence"}});
            try {
                models.extract(*evidence,result, [&] { return db.pin() == view; });
            } catch (const contextual::GenerationError& e) {
                if (db.pin() != view) return stale(res);
                return docError(res,503,e.what());
            }
            const auto payload = result.dump();
            if (db.pin() != view) return stale(res);
            res.set_content(payload,"application/json");
            return;
        }
        if (empty) {
            if (ask) result.update({{"answer", ""}, {"model", models.genModel},
                                    {"docCount", view->store.size()}, {"status", "insufficient_evidence"}});
            res.set_content(result.dump(), "application/json");
            return;
        }
        if (ask) {
            std::string prompt =
                "You are a helpful assistant. Answer the user's question directly. "
                "Use the provided context if it contains relevant information. "
                "If it doesn't, just use your own general knowledge. "
                "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
                "Just answer the question naturally.\n\n"
                "Context:\n" + ctx.str() +
                "Question: " + question + "\n\n"
                "Answer:";

            auto answer = models.generate(prompt);
            if (db.pin() != view) return stale(res);
            if (answer.empty())
                return docError(res, details ? 503 : 200, "Generation unavailable. Please retry in a moment.");
            result.update({{"answer", answer}, {"model", models.genModel}, {"docCount", view->store.size()}});
            if (enhanced) result["status"] = "ok";
        }
        res.set_content(result.dump(), "application/json");
    };
    svr.Post("/doc/search", scoped(retrieve));
    svr.Post("/doc/ask", scoped(retrieve));

    // GET /status
    svr.Get("/status", scoped([&](const httplib::Request&, httplib::Response& res,
            VectorDB& db, DocumentDB& docDB) {
        std::vector<std::string> missing;
        bool up = models.isAvailable(missing);
        auto docs = docDB.pin();
        std::ostringstream ss;
        ss << "{\"ollamaAvailable\":"  << (up ? "true" : "false")
           << (missing.empty() ? "" : ",\"missingModels\":"+Json(missing).dump())
           << R"(,"provider":)" << jS(hosted ? "SageMaker" : "Ollama")
           << ",\"embedModel\":"       << jS(models.embedModel)
           << ",\"genModel\":"         << jS(models.genModel)
           << ",\"docCount\":"         << docs->store.size()
           << ",\"docDims\":"          << docs->dims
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
        if (hosted) { res.set_content(R"({"service":"VectorDB"})", "application/json"); return; }
        std::ifstream f("frontend/index.html");
        if (!f.is_open()) { res.status = 404; return; }
        res.set_header("Cache-Control", "no-store");
        res.set_content(
            std::string(std::istreambuf_iterator<char>(f),
                        std::istreambuf_iterator<char>()),
            "text/html");
    });
}

#ifndef VECTORDB_NO_MAIN
int main() try {
    const int port = parseNumber<int>(portSetting,"PORT");
    if (port < 1 || port > 65535) throw std::invalid_argument("PORT must be between 1 and 65535");
    const auto key = env("INFERENCE_KEY");
    if (hosted && (key.size() < 32 || modelOrigin.rfind("https://",0) != 0 ||
                   appOrigin.rfind("https://",0) != 0)) {
        std::cerr << "Missing HTTPS deployment configuration" << std::endl;
        return 1;
    }
    std::cout << "VectorDB on port " << port << " using "
              << (hosted ? "SageMaker" : "local Ollama") << std::endl;

    demoConfig();
    Workspaces workspaces;
    ModelClient models(hosted ? modelOrigin : env("OLLAMA_URL","http://127.0.0.1:11434"), key);
    if (models.embeddingDimensions < 1) {
        std::cerr << "OLLAMA_EMBED_DIMS must be positive\n";
        return 1;
    }
    httplib::Server svr;
    configureServer(svr, workspaces, models, localPairScorer());
    return svr.listen(hosted ? "0.0.0.0" : "127.0.0.1", port) ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "Cannot start VectorDB: " << e.what() << '\n';
    return 1;
}
#endif
