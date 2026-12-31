#pragma once

#include "ivfpq.h"

namespace collections {

class Mutation {
    friend class Collection;
    Version base;
    std::shared_ptr<Data> next;
    bool append;
    Mutation(const Version& from, std::shared_ptr<Data> data, std::vector<int> keys, bool insert)
        : base(from), next(std::move(data)), append(insert), ids(std::move(keys)) {}
public:
    std::vector<int> ids;
};

inline DistFn distanceFor(const std::string& metric) {
    return metric == "cosine" ? collectionCosine : getDistFn(metric);
}

inline bool isIndexType(const std::string& type) {
    return type=="kdtree" || type=="hnsw" || type=="ivfflat" || type=="ivfpq";
}

inline void validateAlgorithm(const std::string& type) {
    if (type!="bruteforce" && !isIndexType(type)) invalid("algorithm","Unsupported algorithm: "+type);
}

struct BuildSpec {
    std::string type, metric;
    HnswSettings settings;
    int nlist = IVFFlat::defaultLists;
    int groups = 0;
    bool compact = false;
    bool matches(const BuildSpec& b) const {
        if (type=="ivfpq") return type==b.type && metric==b.metric && nlist==b.nlist &&
            settings.seed==b.settings.seed && groups==b.groups && compact==b.compact;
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
    std::unique_ptr<pq::IVFPQ> compressed;
    std::unique_ptr<pq::Originals> disk;
    Index(const BuildSpec& spec,const Data& data,const pq::Partition& partition) {
        auto model=pq::Model::fit(partition,{size_t(spec.groups),spec.settings.seed});
        compressed=std::make_unique<pq::IVFPQ>(partition,std::move(model));
        if (spec.compact) disk=std::make_unique<pq::Originals>(data);
    }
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
            graph->insertAll(rows);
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

// A snapshot stores settings, not ephemeral build IDs. Keep the last matching
// recipe and rebuild shared IVF partitions before their dependent codebooks.
inline std::vector<BuildSpec> snapshotRecipes(const std::vector<Build>& builds, size_t limit) {
    std::vector<BuildSpec> recipes;
    for (const auto& b:builds) {
        if (b.state!=State::Ready && b.state!=State::Building) continue;
        auto same=[&](const auto& other){return other.matches(b.spec);};
        recipes.erase(std::remove_if(recipes.begin(),recipes.end(),same),recipes.end());
        recipes.push_back(b.spec);
        if (recipes.size()>limit) break;
    }
    std::stable_partition(recipes.begin(),recipes.end(),[](const auto& s){return s.type!="ivfpq";});
    return recipes;
}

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
    friend class Registry;
    mutable std::mutex mutex;
    std::shared_ptr<Data> current;
    std::vector<Build> builds;
    std::optional<std::uint64_t> savedRevision;
    std::optional<std::uint32_t> savedChecksum;
    std::vector<BuildSpec> savedRecipes;
    bool retired = false;

    void check(const Version& expected) const {
        if (retired || expected.instanceId != current->instanceId || expected.revision != current->revision)
            throw Error(409, "version_conflict", retired || expected.instanceId != current->instanceId ?
                        "instanceId" : "revision", "Collection changed. Refresh and retry.");
    }

    void invalidateBuilds() {
        for (auto& build : builds)
            if (build.state == State::Building || build.state == State::Ready) build.invalidate();
    }

    static std::shared_ptr<Data> nextRevision(const Snapshot& base) {
        if (base->revision >= Version::maxRevision)
            throw Error(409, "revision_limit", "revision", "Revision limit reached. Create a new collection.");
        auto next = std::make_shared<Data>(*base);
        ++next->revision;
        return next;
    }

public:
    const std::string id, name, source, metric;
    const int dimension;
    Collection(std::string id, std::string name, std::string source, std::string metric, int dimension,
               std::unique_ptr<Data> restored = {})
        : id(id), name(name), source(source), metric(metric), dimension(dimension) {
        if (dimension <= 0) invalid("dimension", "Dimension must be positive");
        validateMetric(metric);
        if (restored) savedRevision = restored->revision;
        else restored = std::make_unique<Data>();
        restored->instanceId = VectorDB::newInstance();
        current = std::move(restored);
    }

    std::optional<std::uint64_t> lastSaved() const {
        std::lock_guard<std::mutex> lock(mutex);
        return savedRevision;
    }

    std::pair<std::optional<std::uint64_t>,bool> saveStatus(const Data& data) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (savedRevision!=data.revision || &data!=current.get()) return {savedRevision,true};
        auto active=snapshotRecipes(builds,savedRecipes.size());
        bool same=std::equal(active.begin(),active.end(),savedRecipes.begin(),savedRecipes.end(),
                             [](const auto& a,const auto& b){return a.matches(b);});
        return {savedRevision,!same};
    }

    std::optional<std::uint32_t> lastChecksum() const {
        std::lock_guard<std::mutex> lock(mutex);
        return savedChecksum;
    }

    void markSaved(std::uint64_t revision, std::uint32_t checksum, std::vector<BuildSpec> recipes) {
        std::lock_guard<std::mutex> lock(mutex);
        savedRevision=revision;
        savedChecksum=checksum;
        savedRecipes=std::move(recipes);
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
        // Stage only the new records. Recopying the entire collection for
        // every small HTTP batch made sequential imports quadratic.
        if (base->revision >= Version::maxRevision)
            throw Error(409,"revision_limit","revision","Revision limit reached. Create a new collection.");
        auto next = std::make_shared<Data>();
        next->instanceId=base->instanceId;
        next->revision=base->revision+1;
        next->highestId=base->highestId;
        next->lastPosition=base->lastPosition;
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
            next->categories[row.category].insert(row.id);
            next->rows.emplace(row.id, std::make_shared<const VectorItem>(std::move(row)));
        }
        return {*base, next, std::move(ids), true};
    }

    Mutation prepareEdit(const Version& expected, int id, std::optional<VectorItem> replacement) const {
        auto base = snapshot(&expected);
        auto it = base->rows.find(id);
        if (it == base->rows.end()) throw Error(404, "not_found", "id", "Record not found");
        auto next = nextRevision(base);
        removeMembership(next->categories,*it->second);
        if (replacement) {
            if (replacement->id && replacement->id != id) invalid("id", "Record ID differs from path");
            validate(replacement->emb, metric);
            replacement->id = id;
            replacement->position = it->second->position;
            next->categories[replacement->category].insert(id);
            next->rows.at(id) = std::make_shared<const VectorItem>(std::move(*replacement));
        } else next->rows.erase(id);
        return {*base, next, {id}, false};
    }

    Snapshot publish(const Mutation& mutation) {
        std::unique_lock<std::mutex> lock(mutex);
        check(mutation.base);
        if (!mutation.append || current->rows.empty()) {
            current = mutation.next;
        } else {
            // A pinned reader or snapshot must keep its original version.
            // Copy outside the lock and recheck before publishing. Otherwise
            // transfer the preallocated map/set nodes with no coordinate copies.
            if (current.use_count() != 1) {
                Snapshot pinned=current;
                lock.unlock();
                auto copy=std::make_shared<Data>(*pinned);
                lock.lock();
                check(mutation.base);
                current=std::move(copy);
            }
            auto& delta=*mutation.next;
            current->rows.merge(delta.rows);
            current->categories.merge(delta.categories);
            for (auto& group : delta.categories)
                current->categories.at(group.first).merge(group.second);
            current->lastPosition=delta.lastPosition;
            current->highestId=delta.highestId;
            current->revision=delta.revision;
        }
        invalidateBuilds();
        return current;
    }

    View view(const Version* expected = nullptr) const {
        std::lock_guard<std::mutex> lock(mutex);
        if (expected) check(*expected);
        return {current, builds};
    }

    BuildTask beginBuild(const Version& expected, const BuildSpec& spec) {
        if (!isIndexType(spec.type)) invalid("type","Unsupported index: "+spec.type);
        validateMetric(spec.metric);
        try { spec.settings.validate(); }
        catch (const std::invalid_argument& e) { invalid("settings",e.what()); }
        auto data = snapshot(&expected);
        if (spec.type=="ivfpq") {
            if (spec.metric!="euclidean") invalid("metric","IVF-PQ requires Euclidean distance");
            if (spec.groups<1 || dimension%spec.groups) invalid("groups","Groups must divide the dimension");
        }
        if (spec.type == "ivfflat" || spec.type=="ivfpq") {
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
        // A snapshot restore can leave queued tasks for an instance that was
        // edited, superseded or replaced before the worker reached them.
        {
            std::lock_guard<std::mutex> lock(mutex);
            const auto& pending = builds.at(task.slot);
            if (pending.state != State::Building) return pending;
        }
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        std::shared_ptr<const Index> candidate;
        std::string failure;
        try {
            if (task.spec.type=="ivfpq") {
                BuildSpec coarse{"ivfflat",task.spec.metric,task.spec.settings,task.spec.nlist};
                Build base;
                for (const auto& b:view(task.snapshot.get()).builds)
                    if (b.state==State::Ready && coarse.matches(b.spec)) base=b;
                if (!base.index) base=finishBuild(beginBuild(*task.snapshot,coarse));
                if (!base.index) throw std::runtime_error("IVF-Flat partition unavailable. "+base.error);
                candidate=std::make_shared<const Index>(task.spec,*task.snapshot,pq::Partition::from(base));
            } else candidate = std::make_shared<const Index>(task.spec, *task.snapshot, dimension);
        }
        catch (const std::exception& error) { failure = error.what(); }
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();

        std::lock_guard<std::mutex> lock(mutex);
        auto& pending = builds.at(task.slot);
        if (retired || pending.state != State::Building || task.snapshot != current) return pending;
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
    int shortlist = 0;
};

struct Ranking {
    FilterBudget budget;
    std::vector<Neighbor> hits;
    std::string buildId;
    int breadth = 0;
    long long us = 0;
    long long ns = 0;
    IVFFlat::Probe probes;
    std::shared_ptr<const Index> ivfBuild;
    std::shared_ptr<const Index> pqBuild;
    int shortlist = 0;
    size_t rescored = 0;
    pq::Reads io;
    long long buildUs = 0;
};

// One view pins records and ready index objects for the entire comparison.
class Read {
    View pinned;
    std::vector<float> query;
    DistFn distance;
    int excluded;
    std::optional<std::string> category;
    Eligibility eligible;
public:
    const int k;
    const std::string metric;
    Read(const Collection& collection, const Version& expected, std::string metric, int k,
         std::vector<float> vector, int source = 0, int exclude = 0,
         std::optional<std::string> category = {})
        : pinned(collection.view(&expected)), query(std::move(vector)), distance(nullptr),
          excluded(exclude), category(std::move(category)),
          eligible(pinned.data->categories,pinned.data->rows.size(),this->category,exclude), k(k), metric(metric) {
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
        if (eligible.count && metric == "cosine" && collection.metric != "cosine")
            for (const auto& entry : rows) collection.validate(entry.second->emb, metric);
    }

    const Data& data() const { return *pinned.data; }
    size_t eligibleCount() const { return eligible.count; }
    const std::optional<std::string>& filter() const { return category; }
    int excludeId() const { return excluded; }
    const std::vector<float>& vector() const { return query; }

    // Resolve against this read's pinned builds. A newer unrelated IVF-Flat
    // configuration may have been built since the compressed index.
    std::string matchingFlat(const Method& compressed) const {
        for (auto it=pinned.builds.rbegin();it!=pinned.builds.rend();++it) {
            if (it->state!=State::Ready || it->spec.type!="ivfpq" || it->spec.metric!=metric ||
                (!compressed.buildId.empty() && compressed.buildId!=it->id)) continue;
            const BuildSpec coarse{"ivfflat",metric,it->spec.settings,it->spec.nlist};
            for (const auto& b:pinned.builds)
                if (b.state==State::Ready && coarse.matches(b.spec)) return b.id;
            break;
        }
        return {};
    }

    template<bool recordProbes = true>
    Ranking run(const Method& method, size_t* evaluations = nullptr, SearchTrace* log = nullptr) const {
        const auto& type = method.algorithm;
        validateAlgorithm(type);
        if (method.efSearch < 1 || method.efSearch > HnswSettings::maxBreadth)
            invalid("efSearch","Invalid search breadth");
        if (type == "ivfflat" && !IVFFlat::supports(metric))
            invalid("metric","IVF-Flat does not support Manhattan");
        if (type=="ivfpq" && metric!="euclidean") invalid("metric","IVF-PQ requires Euclidean distance");
        const bool skipBuild=type!="ivfpq" && category && !eligible.count && method.buildId.empty();
        const Build* build = type == "bruteforce" || skipBuild ? nullptr :
            &pinned.ready(type, metric, method.buildId);
        if ((type=="ivfflat" || type=="ivfpq") && (method.nprobe < 1 || (build && method.nprobe > build->spec.nlist)))
            invalid("nprobe","nprobe must be between 1 and nlist");
        Ranking result;
        if (type=="ivfpq") {
            result.pqBuild=build->index;
            result.shortlist=method.shortlist ? method.shortlist : k*pq::shortlistFactor;
            if (result.shortlist<k) invalid("shortlist","Shortlist must be at least k");
        }
        if (type == "ivfflat" && build) result.ivfBuild = build->index;
        if (build) {
            result.buildId = build->id;
            result.buildUs = build->buildUs;
        }
        if (!eligible.count) {
            if (evaluations) *evaluations=0;
            if (log) log->add("stop","No eligible vectors");
            return result;
        }
        using Clock = std::chrono::steady_clock;
        const auto start = log ? Clock::time_point{} : Clock::now();
        if (!build) {
            result.hits=BruteForce::scan(data().rows,eligible,query,k,distance,log);
            if (evaluations) *evaluations=eligible.count;
        } else if (result.pqBuild) {
            auto found=result.pqBuild->compressed->knn(data(),query,k,method.nprobe,result.shortlist,
                                                       excluded,category,result.pqBuild->disk.get(),log);
            if (log) log->add("stop","Shortlisted originals rescored");
            result.hits=std::move(found.hits);
            result.probes.scanned=std::move(found.candidates.lists);
            result.probes.candidates=found.candidates.scored;
            result.rescored=found.candidates.squaredScores.size();
            result.io=found.io;
            if (evaluations) *evaluations=build->spec.nlist+result.rescored;
        } else if (result.ivfBuild) {
            result.hits = result.ivfBuild->ivf->knn<recordProbes>(query,k,method.nprobe,result.probes,excluded,category,false,log);
            if (evaluations) *evaluations = result.probes.candidates + build->spec.nlist;
        } else if (type == "kdtree") {
            result.hits = build->index->tree->knn(query,k,distance,excluded,category,evaluations,log);
        } else {
            const int count = k + (!category && excluded != 0);
            result.breadth = std::max(count,method.efSearch);
            std::optional<HnswTrace> trace;
            auto candidates = build->index->graph->knn(query,count,result.breadth,
                evaluations ? &trace.emplace() : nullptr,log,category ? &eligible : nullptr,&result.budget);
            if (category) result.breadth=result.budget.effective;
            if (evaluations) *evaluations = trace->distanceCount;
            for (const auto& hit : candidates) {
                if (eligible.contains(hit.second)) result.hits.push_back(hit);
                if (int(result.hits.size()) == k) break;
            }
        }
        if (!log) result.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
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
        // Collection IDs also identify local snapshots across server restarts.
        auto id = VectorDB::newInstance();
        auto collection = std::make_shared<Collection>(id, name, source, metric, dims);
        custom.emplace(id, collection);
        return collection;
    }

    void install(const std::shared_ptr<Collection>& candidate, const std::optional<Version>& expected) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& [id, other] : custom)
            if (id != candidate->id && other->name == candidate->name)
                throw Error(409, "name_exists", "name", "Another collection has this name");
        auto it = custom.find(candidate->id);
        if (it == custom.end() && !expected) {
            custom.emplace(candidate->id, candidate);
            return;
        }
        if (it == custom.end() || !expected)
            throw Error(409, "open_conflict", "instanceId", "Refresh and confirm the current collection");
        auto old = it->second;
        std::lock_guard<std::mutex> guard(old->mutex);
        old->check(*expected);
        old->retired = true;
        old->invalidateBuilds();
        it->second = candidate;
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
