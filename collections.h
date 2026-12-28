#pragma once

#include "vector_engine.h"
#include <map>
#include <set>

namespace collections {

struct Error : std::runtime_error {
    int status;
    std::string code, field;
    Error(int status, std::string code, std::string field, const std::string& message)
        : std::runtime_error(message), status(status), code(std::move(code)), field(std::move(field)) {}
};

[[noreturn]] inline void invalid(const std::string& field, const std::string& message) {
    throw Error(400, "invalid_input", field, message);
}

inline void validateMetric(const std::string& metric) {
    try { getDistFn(metric); }
    catch (const std::invalid_argument&) { invalid("metric", "Unsupported metric"); }
}

struct Version {
    std::string instanceId;
    std::uint64_t revision = 0;
};

struct Data : Version {
    int highestId = 0;
    std::uint64_t lastPosition = 0;
    std::map<int, Record> rows;
};
using Snapshot = std::shared_ptr<const Data>;

struct Mutation {
    Snapshot base;
    Snapshot next;
    std::vector<int> ids;
};

inline DistFn distanceFor(const std::string& metric) {
    return metric == "cosine" ? collectionCosine : getDistFn(metric);
}

struct BuildSpec {
    std::string type, metric;
    HnswSettings settings;
    int nlist = IVFFlat::defaultLists;
    bool matches(const BuildSpec& b) const {
        if (type == "ivfflat") return type == b.type && metric == b.metric &&
            settings.seed == b.settings.seed && nlist == b.nlist;
        return type == b.type && metric == b.metric && (type != "hnsw" ||
            (settings.M == b.settings.M && settings.efConstruction == b.settings.efConstruction &&
             settings.seed == b.settings.seed));
    }
};

struct Index {
    std::unique_ptr<KDTree> tree;
    std::unique_ptr<HNSW> graph;
    std::unique_ptr<IVFFlat> ivf;
    Index(const BuildSpec& spec, const Data& data, int dims) {
        std::vector<Record> rows;
        for (const auto& entry : data.rows) rows.push_back(entry.second);
        if (spec.type == "ivfflat") {
            ivf = std::make_unique<IVFFlat>(rows, spec.metric, spec.nlist, spec.settings.seed);
        } else if (spec.type == "kdtree") {
            tree = std::make_unique<KDTree>(dims);
            tree->buildBalanced(std::move(rows));
        } else {
            std::sort(rows.begin(), rows.end(), [](const Record& a, const Record& b) {
                return a->position < b->position;
            });
            graph = std::make_unique<HNSW>(distanceFor(spec.metric), spec.settings);
            for (const auto& row : rows) graph->insert(row);
            if (graph->size() != rows.size() || graph->getInfo(false).components > 1)
                throw std::logic_error("Disconnected or incomplete graph");
        }
    }
};

enum class State { Building, Ready, Stale, Failed };
struct Build {
    Version source;
    BuildSpec spec;
    std::string id;
    State state = State::Building;
    std::shared_ptr<const Index> index;
    long long buildUs = 0;
    std::string error;
    void invalidate() {
        state = State::Stale;
        index.reset();
    }
};
struct BuildTask {
    Snapshot snapshot;
    BuildSpec spec;
    size_t slot;
};

struct View {
    Snapshot data;
    std::vector<Build> builds;

    const Build& ready(const std::string& type, const std::string& metric,
                       const std::string& id) const {
        bool stale = false;
        for (auto it = builds.rbegin(); it != builds.rend(); ++it) {
            if (!id.empty() && it->id != id) continue;
            if (it->spec.type != type || it->spec.metric != metric) {
                if (!id.empty()) invalid("buildId", "Build does not match the requested algorithm and metric");
                continue;
            }
            if (it->state == State::Ready && it->source.instanceId == data->instanceId &&
                it->source.revision == data->revision && it->index) return *it;
            stale |= it->state == State::Stale;
        }
        throw Error(409, stale ? "stale_build" : "build_unavailable", "buildId",
                    stale ? "Index is stale. Rebuild it." : "Build a matching index first.");
    }
};

class Collection {
    mutable std::mutex mutex;
    Snapshot current;
    std::vector<Build> builds;

    void check(const Version& expected) const {
        if (expected.instanceId != current->instanceId || expected.revision != current->revision)
            throw Error(409, "version_conflict", expected.instanceId != current->instanceId ?
                        "instanceId" : "revision", "Collection changed. Refresh and retry.");
    }

public:
    const std::string id, name, source, metric;
    const int dimension;
    Collection(std::string id, std::string name, std::string source, std::string metric, int dimension)
        : id(id), name(name), source(source), metric(metric), dimension(dimension) {
        if (dimension <= 0) invalid("dimension", "Dimension must be positive");
        validateMetric(metric);
        auto empty = std::make_shared<Data>();
        empty->instanceId = VectorDB::newInstance();
        current = empty;
    }

    Snapshot snapshot(const Version* expected = nullptr) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (expected) check(*expected);
        return current;
    }

    void validate(const std::vector<float>& v, const std::string& distance) const {
        try { validateVector(v, dimension); }
        catch (const std::invalid_argument& e) { invalid("vector", e.what()); }
        if (distance == "cosine" && std::all_of(v.begin(), v.end(), [](float x){ return x == 0; }))
            invalid("vector", "Cosine requires a nonzero vector");
    }

    // Prepare outside the lock. Only changed records allocate new coordinate arrays.
    Mutation prepareInsert(const Version& expected, std::vector<VectorItem> batch) const {
        auto base = snapshot(&expected);
        if (batch.empty()) invalid("records", "Provide at least one record");
        auto next = std::make_shared<Data>(*base);
        std::set<int> reserved;
        for (const auto& row : batch) {
            validate(row.emb, metric);
            if (!row.id) continue;
            if (row.id <= base->highestId || !reserved.insert(row.id).second)
                invalid("id", "IDs must be unique and above the highest issued ID");
            next->highestId = std::max(next->highestId, row.id);
        }
        std::vector<int> ids;
        for (auto& row : batch) {
            if (!row.id) {
                if (next->highestId == std::numeric_limits<int>::max()) invalid("id", "No IDs available");
                row.id = ++next->highestId;
            }
            row.position = ++next->lastPosition;
            ids.push_back(row.id);
            next->rows.emplace(row.id, std::make_shared<const VectorItem>(std::move(row)));
        }
        ++next->revision;
        return {base, next, std::move(ids)};
    }

    Mutation prepareEdit(const Version& expected, int id, std::optional<VectorItem> replacement) const {
        auto base = snapshot(&expected);
        auto it = base->rows.find(id);
        if (it == base->rows.end()) throw Error(404, "not_found", "id", "Record not found");
        auto next = std::make_shared<Data>(*base);
        if (replacement) {
            if (replacement->id && replacement->id != id) invalid("id", "Record ID differs from path");
            validate(replacement->emb, metric);
            replacement->id = id;
            replacement->position = it->second->position;
            next->rows.at(id) = std::make_shared<const VectorItem>(std::move(*replacement));
        } else next->rows.erase(id);
        ++next->revision;
        return {base, next, {id}};
    }

    Snapshot publish(const Mutation& mutation) {
        std::lock_guard<std::mutex> lock(mutex);
        check(*mutation.base);
        current = mutation.next;
        for (auto& build : builds)
            if (build.state == State::Building || build.state == State::Ready) build.invalidate();
        return current;
    }

    View view(const Version* expected = nullptr) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (expected) check(*expected);
        return {current, builds};
    }

    BuildTask beginBuild(const Version& expected, const BuildSpec& spec) {
        if (spec.type != "kdtree" && spec.type != "hnsw" && spec.type != "ivfflat") invalid("type", "Unsupported index");
        validateMetric(spec.metric);
        try { spec.settings.validate(); }
        catch (const std::invalid_argument& e) { invalid("settings",e.what()); }
        auto data = snapshot(&expected);
        if (spec.type == "ivfflat") {
            if (!IVFFlat::supports(spec.metric)) invalid("metric","IVF-Flat does not support Manhattan");
            if (spec.nlist < 1 || size_t(spec.nlist) > data->rows.size())
                invalid("nlist","List count must be between 1 and the live vector count");
        }
        if (spec.metric == "cosine")
            for (const auto& entry : data->rows) validate(entry.second->emb, spec.metric);

        std::lock_guard<std::mutex> lock(mutex);
        check(expected);
        size_t slot = builds.size();
        builds.push_back({expected, spec, expected.instanceId + "-" + std::to_string(slot+1),
                          State::Building, {}, 0, {}});
        for (size_t i = 0; i < slot; ++i)
            if (builds[i].state == State::Building && builds[i].spec.matches(spec))
                builds[i].invalidate();
        return {data, spec, slot};
    }

    Build finishBuild(const BuildTask& task) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        std::shared_ptr<const Index> candidate;
        std::string failure;
        try { candidate = std::make_shared<const Index>(task.spec, *task.snapshot, dimension); }
        catch (const std::exception& error) { failure = error.what(); }
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();

        std::lock_guard<std::mutex> lock(mutex);
        auto& pending = builds.at(task.slot);
        if (pending.state != State::Building || task.snapshot != current) return pending;
        pending.buildUs = us;
        if (!candidate) {
            pending.state = State::Failed;
            pending.error = failure;
        } else {
            for (auto& old : builds)
                if (old.state == State::Ready && old.spec.matches(task.spec)) old.invalidate();
            pending.index = std::move(candidate);
            pending.state = State::Ready;
        }
        return pending;
    }
};

struct Method {
    std::string algorithm, buildId;
    int efSearch = VectorDB::defaultEfSearch;
    int nprobe = IVFFlat::defaultProbes;
};

struct Ranking {
    std::vector<Neighbor> hits;
    std::string buildId;
    int breadth = 0;
    long long us = 0;
    long long ns = 0;
    IVFFlat::Probe probes;
    std::shared_ptr<const Index> ivfBuild;
    long long buildUs = 0;
};

// One view pins records and ready index objects for the entire comparison.
class Read {
    View pinned;
    std::vector<float> query;
    DistFn distance;
    int excluded;
    std::optional<std::string> category;

    bool eligible(const VectorItem& row) const {
        return row.id != excluded && (!category || row.category == *category);
    }
public:
    const int k;
    const std::string metric;
    Read(const Collection& collection, const Version& expected, std::string metric, int k,
         std::vector<float> vector, int source = 0, int exclude = 0,
         std::optional<std::string> category = {})
        : pinned(collection.view(&expected)), query(std::move(vector)), distance(nullptr),
          excluded(exclude), category(std::move(category)), k(k), metric(metric) {
        validateMetric(metric);
        distance = distanceFor(metric);
        if (k < 1 || k > VectorDB::maxK) invalid("k","Expected k between 1 and " + std::to_string(VectorDB::maxK));
        const auto& rows = pinned.data->rows;
        if (source) {
            if (!query.empty()) invalid("sourceId","Choose one query source");
            if (!rows.count(source)) throw Error(404,"not_found","sourceId","Source ID not found");
            query = rows.at(source)->emb;
        }
        if (excluded && !rows.count(excluded))
            throw Error(404,"not_found","excludeId","Excluded ID not found");
        collection.validate(query, metric);
        if (metric == "cosine" && collection.metric != "cosine")
            for (const auto& entry : rows) collection.validate(entry.second->emb, metric);
    }

    const Data& data() const { return *pinned.data; }

    template<bool recordProbes = true>
    Ranking run(const Method& method, size_t* evaluations = nullptr) const {
        const auto& type = method.algorithm;
        if (type != "bruteforce" && type != "kdtree" && type != "hnsw" && type != "ivfflat")
            invalid("algorithm","Unsupported algorithm");
        if (method.efSearch < 1 || method.efSearch > HnswSettings::maxBreadth)
            invalid("efSearch","Invalid search breadth");
        if (type == "ivfflat" && !IVFFlat::supports(metric))
            invalid("metric","IVF-Flat does not support Manhattan");
        const Build* build = type == "bruteforce" ? nullptr :
            &pinned.ready(type, metric, method.buildId);
        if (type == "ivfflat" && (method.nprobe < 1 || method.nprobe > build->spec.nlist))
            invalid("nprobe","nprobe must be between 1 and nlist");
        Ranking result;
        if (type == "ivfflat") result.ivfBuild = build->index;
        if (build) {
            result.buildId = build->id;
            result.buildUs = build->buildUs;
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        if (!build) {
            TopK best(k);
            size_t scored = 0;
            for (const auto& [id,row] : data().rows) {
                if (!eligible(*row)) continue;
                best.offer({distance(query,row->emb),id});
                if (evaluations) ++scored;
            }
            if (evaluations) *evaluations = scored;
            result.hits = best.sorted();
        } else if (result.ivfBuild) {
            result.hits = result.ivfBuild->ivf->knn<recordProbes>(query,k,method.nprobe,result.probes,excluded,category);
            if (evaluations) *evaluations = result.probes.candidates + build->spec.nlist;
        } else if (type == "kdtree") {
            result.hits = build->index->tree->knn(query,k,distance,excluded,category,evaluations);
        } else {
            const int count = k + (excluded != 0);
            result.breadth = std::max(count,method.efSearch);
            std::optional<HnswTrace> trace;
            auto candidates = build->index->graph->knn(query,category ? result.breadth : count,
                result.breadth, evaluations ? &trace.emplace() : nullptr);
            if (evaluations) *evaluations = trace->distanceCount;
            for (const auto& hit : candidates) {
                if (eligible(*data().rows.at(hit.second))) result.hits.push_back(hit);
                if (int(result.hits.size()) == k) break;
            }
        }
        result.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        result.us = result.ns / 1000;
        return result;
    }
};

class Registry {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<Collection>> custom;
public:
    VectorDB demo;
    explicit Registry(int demoDimension) : demo(demoDimension) {}

    std::shared_ptr<Collection> create(const std::string& name, int dims,
                                       const std::string& source, const std::string& metric) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& entry : custom)
            if (entry.second->name == name) throw Error(409, "name_exists", "name", "Name already in use");
        auto id = std::to_string(custom.size() + 1);
        auto collection = std::make_shared<Collection>(id, name, source, metric, dims);
        custom.emplace(id, collection);
        return collection;
    }

    std::shared_ptr<Collection> get(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = custom.find(id);
        if (it == custom.end()) throw Error(404, "not_found", "collectionId", "Collection not found");
        return it->second;
    }

    std::vector<std::shared_ptr<Collection>> list() {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::shared_ptr<Collection>> result;
        for (const auto& entry : custom) result.push_back(entry.second);
        return result;
    }
};
} // namespace collections
