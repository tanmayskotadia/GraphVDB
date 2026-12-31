#pragma once

#include "collections.h"
#include "../third_party/httplib.h"
#include "snapshots.h"
#include "collection_json.h"
#include <charconv>

namespace collections {
inline std::vector<float> coordinates(const Json& j) {
    const auto& values = required(j, "vector");
    if (!values.is_array()) invalid("vector", "Expected a numeric array");
    std::vector<float> v;
    v.reserve(values.size());
    for (const auto& x : values) {
        if (!x.is_number() || std::abs(x.get<double>()) > std::numeric_limits<float>::max())
            invalid("vector", "Expected finite float32 coordinates");
        const float value = x.get<float>();
        if (value == 0 && x.get<double>() != 0)
            invalid("vector", "Coordinate is too small for a nonzero float32 value");
        v.push_back(value);
    }
    return v;
}

inline VectorItem record(const Json& j) {
    fields(j, {"id","vector","category","metadata"});
    return {j.contains("id") ? int(number(j,"id")) : 0,
            j.contains("metadata") ? text(j,"metadata",true) : "",
            j.contains("category") ? text(j,"category",true) : "", coordinates(j)};
}

inline Json describe(const Collection& collection, const Data& data) {
    const auto [saved,unsaved]=collection.saveStatus(data);
    return {{"collectionId",collection.id},{"name",collection.name},{"dimension",collection.dimension},
            {"savedRevision",saved ? Json(*saved) : Json(nullptr)},{"unsaved",unsaved},
            {"source",collection.source},{"metric",collection.metric},{"instanceId",data.instanceId},
            {"revision",data.revision},{"highestId",data.highestId},{"count",data.rows.size()},
            {"defaultGroups",pq::defaultGroups(collection.dimension)},
            {"snapshotTooLarge",!snapshots::fitsRecordMinimum(data.rows.size(),collection.dimension)},
            {"snapshotMaxBytes",snapshots::maxFile}};
}

inline Json describeRecord(const VectorItem& row) {
    return {{"id",row.id},{"vector",row.emb},{"metadata",row.metadata},
            {"category",row.category},{"position",row.position}};
}

inline Json ivfSummary(const IVFFlat& index) {
    const auto& info = index.summary();
    return {{"nlist",info.centers.size()}, {"centers",info.centers}, {"listSizes",info.listSizes},
            {"iterations",info.iterations}, {"stopReason",info.stopReason}, {"seed",info.seed},
            {"reseeds",info.reseeds}, {"trainingCount",info.trainingIds.size()}, {"indexBytes",index.indexBytes()}};
}

inline Json ivfDetails(const IVFFlat& index, const IVFFlat::Probe& probes, size_t eligible) {
    auto out = ivfSummary(index);
    out["nprobe"] = probes.scanned.size();
    out["listsScanned"] = probes.scanned;
    out["candidatesEvaluated"] = probes.candidates;
    out["allEligibleScored"] = probes.candidates==eligible;
    return out;
}

inline Json coverage(int k, size_t eligible, size_t hits, const FilterBudget& budget) {
    const auto target=std::min<size_t>(k,eligible);
    Json out={{"eligibleCount",eligible},{"effectiveK",hits},{"shortfall",k-hits},
              {"eligibilityShortfall",k-target},{"budgetShortfall",target-hits}};
    if (budget.limit) {
        out["effectiveEfSearch"]=budget.effective;
        out["efSearchLimit"]=budget.limit;
        out["expanded"]=budget.expanded;
    }
    if (!eligible) {
        out["distanceEvaluations"]=0;
        out["recall"]=nullptr;
        out["missingIds"]=Json::array();
    }
    return out;
}

inline Json emptyProbes() {
    return {{"nprobe",0},{"listsScanned",Json::array()},{"candidatesEvaluated",0},{"allEligibleScored",true}};
}

// The enclosing search response owns the query, instance, revision and final hits.
inline Json describeTrace(const SearchTrace& trace, const std::string& method,
                          const std::string& buildId, const IVFFlat* ivf,
                          const std::vector<int>& missing) {
    Json out = {{"limit",trace.limit},{"truncated",trace.truncated},{"events",Json::array()}};
    auto& events = out["events"];
    int scored = 0;
    for (const auto& e : trace.events) {
        Json item = {{"ordinal",events.size()+1},{"method",method},{"type",e.type},{"reason",e.reason},
                     {"buildId",buildId.empty() ? Json(nullptr) : Json(buildId)}};
        if (e.id) item["id"] = e.id;
        if (e.list >= 0) item["list"] = e.list;
        if (e.layer >= 0) item["layer"] = e.layer;
        if (e.axis >= 0) item["axis"] = e.axis;
        if (e.side) item["side"] = e.side;
        if (e.child) item["child"] = e.child;
        if (e.displaced) item["displaced"] = e.displaced;
        if (e.rank) item["rank"] = e.rank;
        if (e.eligible) item["eligible"] = *e.eligible;
        if (e.breadth) item["breadth"] = e.breadth;
        if (e.distance) item["distance"] = *e.distance;
        if (e.threshold) item["threshold"] = *e.threshold;
        if (e.bound) item["bound"] = *e.bound;
        if (e.rank || item["type"]=="reject") item["scored"] = ++scored;
        events.push_back(std::move(item));
    }
    if (ivf && !missing.empty()) {
        std::unordered_set<int> remaining(missing.begin(),missing.end());
        const auto& lists = ivf->buckets();
        for (size_t i=0; i<lists.size() && !remaining.empty(); ++i)
            for (const auto& row : lists[i])
                if (remaining.erase(row->id)) out["misses"].push_back({{"id",row->id},{"list",i}});
    }
    return out;
}

inline Json pqDetails(const Index& index) {
    const auto& codec=*index.compressed;
    const auto& model=codec.codebook();
    const size_t dims=model.centers.front().size(), count=codec.codeBytes()/model.settings.groups;
    return {{"experimental",true},{"exact",false},{"metric","euclidean"},
            {"modelId",model.id},{"partitionId",model.partitionId},{"modelVersion",pq::Model::format},
            {"seed",model.settings.seed},{"groups",model.settings.groups},{"groupWidth",model.width()},
            {"representatives",model.settings.representatives},{"trainingCount",model.trainingIds.size()},
            {"nlist",model.centers.size()},{"codeBytes",codec.codeBytes()},
            {"bytesPerCode",model.settings.groups},{"originalBytes",count*dims*sizeof(float)},
            {"codebookBytes",model.settings.representatives*dims*sizeof(double)},
            {"compact",bool(index.disk)},{"diskBytes",index.disk ? index.disk->diskBytes():0},
            {"readFailures",index.disk ? index.disk->failureCount():0}};
}

inline Json describeBuild(const Build& b) {
    const char* state = b.state == State::Ready ? "Ready" : b.state == State::Building ?
                        "Building" : b.state == State::Stale ? "Stale" : "Failed";
    Json out = {{"buildId",b.id},{"state",state},{"type",b.spec.type},{"metric",b.spec.metric},
                {"seed",b.spec.settings.seed},{"instanceId",b.source.instanceId},
                {"revision",b.source.revision},{"buildUs",b.buildUs}};
    if (b.spec.type == "hnsw") {
        out["M"] = b.spec.settings.M;
        out["efConstruction"] = b.spec.settings.efConstruction;
    }
    if (b.spec.type == "ivfflat") {
        out["nlist"] = b.spec.nlist;
        if (b.index) out.update(ivfSummary(*b.index->ivf));
    }
    if (b.spec.type=="ivfpq") {
        out["groups"]=b.spec.groups;
        out["nlist"]=b.spec.nlist;
        out["compact"]=b.spec.compact;
        if (b.index) out.update(pqDetails(*b.index));
    }
    if (!b.error.empty()) out["message"] = b.error;
    return out;
}

inline Method readMethod(const Json& j) {
    Method m;
    m.algorithm = text(j,"algorithm");
    if (j.contains("buildId")) {
        if (m.algorithm == "bruteforce") invalid("buildId","Brute Force requires no build");
        m.buildId = text(j,"buildId");
    }
    if (j.contains("efSearch")) {
        if (m.algorithm != "hnsw") invalid("efSearch","Only HNSW supports efSearch");
        m.efSearch = int(number(j,"efSearch",1,HnswSettings::maxBreadth));
    }
    if (j.contains("nprobe")) {
        if (m.algorithm!="ivfflat" && m.algorithm!="ivfpq") invalid("nprobe","Only IVF supports nprobe");
        m.nprobe = int(number(j,"nprobe"));
    }
    if (j.contains("shortlist")) {
        if (m.algorithm!="ivfpq") invalid("shortlist","Only IVF-PQ supports a shortlist");
        m.shortlist=int(number(j,"shortlist"));
    }
    return m;
}

inline void querySelection(Json& row, const Read& read) {
    if (read.filter()) row["filter"]={{"category",*read.filter()}};
    if (read.excludeId()) row["excludeId"]=read.excludeId();
}

inline Json ranked(const Read& read, const Method& method, const Ranking& result,
                   const Ranking* reference = nullptr, SearchTrace* trace = nullptr) {
    Json row = {{"algorithm",method.algorithm},{"metric",read.metric},{"k",read.k},
                {"instanceId",read.data().instanceId},{"revision",read.data().revision},
                {"status","ok"},{"latencyUs",result.us},{"exact",method.algorithm != "hnsw"},
                {"results",Json::array()}};
    querySelection(row,read);
    row["fullTraversal"] = method.algorithm == "kdtree" && KDTree::fullTraversal(distanceFor(read.metric));
    row.update(coverage(read.k,read.eligibleCount(),result.hits.size(),result.budget));
    if (!read.eligibleCount()) {
        row["exact"]=true;
        if (method.algorithm=="ivfflat") row.update(emptyProbes());
    }
    if (!result.buildId.empty()) row["buildId"] = result.buildId;
    if (result.ivfBuild) {
        const auto& index = *result.ivfBuild->ivf;
        row.update(ivfDetails(index,result.probes,read.eligibleCount()));
        row["buildUs"] = result.buildUs;
        row["exact"] = !read.eligibleCount() || result.probes.scanned.size() == index.summary().centers.size();
    }
    if (result.pqBuild) {
        row.update(pqDetails(*result.pqBuild));
        row["buildUs"]=result.buildUs;
        row["shortlist"]=result.shortlist;
        row["rescored"]=result.rescored;
        row["reads"]=result.io.rows;
        row["bytesRead"]=result.io.bytes;
        row["nprobe"]=result.probes.scanned.size();
        row["listsScanned"]=result.probes.scanned;
        row["candidatesEvaluated"]=result.probes.candidates;
        row["allEligibleScored"]=result.rescored==read.eligibleCount();
        row["distanceEvaluations"]=result.rescored+(result.probes.scanned.empty()?0:result.pqBuild->compressed->codebook().centers.size());
        if (trace) row["centers"]=result.pqBuild->compressed->codebook().centers;
    }
    if (result.breadth) {
        row["effectiveEfSearch"] = result.breadth;
        row["efSearch"] = method.efSearch;
    }
    std::set<int> found;
    for (auto [dist,id] : result.hits) {
        found.insert(id);
        const auto& item = *read.data().rows.at(id);
        row["results"].push_back({{"id",id},{"distance",dist},
                                  {"metadata",item.metadata},{"category",item.category}});
        if (trace) row["resultVectors"][std::to_string(id)]=item.emb;
    }
    if (reference) {
        auto& missing = row["missingIds"] = Json::array();
        for (auto hit : reference->hits)
            if (!found.count(hit.second)) missing.push_back(hit.second);
        row["recall"] = reference->hits.empty() ? Json(nullptr) :
            Json(1.0 - double(missing.size()) / reference->hits.size());
    }
    if (trace || (read.filter() && !result.pqBuild)) {
        size_t evaluations=0;
        auto diagnostic=read.run(method,&evaluations,trace);
        if (diagnostic.hits != result.hits)
            throw std::logic_error("Diagnostic search disagrees with timed results");
        if (result.pqBuild) row["replayBytesRead"]=diagnostic.io.bytes;
        row["distanceEvaluations"]=evaluations;
    }
    return row;
}

inline Json errorBody(const Error& e);

inline Json query(Collection& c, const Version& expected, const Json& j, bool compare) {
    if (compare) fields(j, {"instanceId","revision","metric","k","vector","sourceId","excludeId","filter","methods"});
    else {
        validateAlgorithm(text(j,"algorithm"));
        fields(j, {"instanceId","revision","metric","k","vector","sourceId","excludeId","filter",
                   "algorithm","buildId","efSearch","nprobe","shortlist","trace","traceLimit"});
    }
    if (j.contains("sourceId") == j.contains("vector")) invalid("vector","Choose one of vector or sourceId");
    std::optional<std::string> category;
    if (j.contains("filter")) {
        fields(j.at("filter"), {"category"});
        category = text(j.at("filter"),"category",true);
    }
    Read read(c, expected, j.contains("metric") ? text(j,"metric") : c.metric,
              int(number(j,"k",1,VectorDB::maxK)), j.contains("vector") ? coordinates(j) : std::vector<float>{},
              j.contains("sourceId") ? int(number(j,"sourceId")) : 0,
              j.contains("excludeId") ? int(number(j,"excludeId")) : 0, category);
    if (!compare) {
        auto m = readMethod(j);
        if (j.contains("trace") && !j.at("trace").is_boolean()) invalid("trace","Expected a boolean");
        bool record = j.value("trace",false);
        if (!record && j.contains("traceLimit")) invalid("traceLimit","Enable trace to set a limit");
        int limit = j.contains("traceLimit") ? int(number(j,"traceLimit",1,SearchTrace::maxEvents)) :
                    SearchTrace::maxEvents;
        auto result = read.run(m);
        std::optional<Ranking> reference;
        if (result.ivfBuild || result.pqBuild || (category && m.algorithm=="hnsw")) reference = read.run({"bruteforce",{}});
        std::optional<SearchTrace> trace;
        auto row = ranked(read,m,result,reference ? &*reference : category ? &result : nullptr,
                          record ? &trace.emplace(limit) : nullptr);
        if (record) {
            row["collectionId"] = c.id;
            row["vector"] = read.vector();
            row["trace"] = describeTrace(*trace,m.algorithm,result.buildId,
                result.ivfBuild ? result.ivfBuild->ivf.get() : nullptr,
                row.value("missingIds",std::vector<int>{}));
        }
        return row;
    }

    const auto& methods = required(j,"methods");
    if (!methods.is_array() || methods.empty()) invalid("methods","Choose methods to compare");
    std::vector<Method> requested;
    size_t flat=0, compressed=0, flatCount=0, pqCount=0;
    for (const auto& item:methods) {
        validateAlgorithm(text(item,"algorithm"));
        fields(item, {"algorithm","buildId","efSearch","nprobe","shortlist"});
        auto method=readMethod(item);
        if (method.algorithm=="ivfflat") { flat=requested.size(); ++flatCount; }
        if (method.algorithm=="ivfpq") { compressed=requested.size(); ++pqCount; }
        requested.push_back(std::move(method));
    }
    // Pair a single comparison by default. Preserve explicit settings and sweeps.
    if (flatCount==1 && pqCount==1) {
        auto& f=requested[flat];
        auto& p=requested[compressed];
        auto matched=read.matchingFlat(p);
        if (!matched.empty() && (f.buildId.empty() || f.buildId==matched)) {
            f.buildId=matched;
            if (!methods[flat].contains("nprobe")) f.nprobe=p.nprobe;
            if (!methods[compressed].contains("nprobe")) p.nprobe=f.nprobe;
        }
    }
    const Ranking reference = read.run({"bruteforce",{}});
    auto result = describe(c, read.data());
    querySelection(result,read);
    result["eligibleCount"]=read.eligibleCount();
    result["metric"] = read.metric;
    result["k"] = read.k;
    auto& rows = result["methods"] = Json::array();
    for (const auto& method : requested) {
        try {
            if (method.algorithm == "bruteforce") rows.push_back(ranked(read,method,reference,&reference));
            else rows.push_back(ranked(read,method,read.run(method),&reference));
        } catch (const Error& e) {
            // Settings can be valid JSON but incompatible with a particular
            // pinned build. Keep the successful rows in the same comparison.
            if (e.status!=409 && e.code!="compact_read" && e.field!="buildId" &&
                e.field!="nprobe" && e.field!="shortlist" && e.field!="metric") throw;
            auto row = errorBody(e);
            row["algorithm"] = method.algorithm;
            row["status"] = "error";
            if (!method.buildId.empty()) row["buildId"] = method.buildId;
            rows.push_back(std::move(row));
        }
    }
    return result;
}

inline Json capabilities() {
    const HnswSettings graph;
    return {{"maxTraceEvents",SearchTrace::maxEvents},{"metrics",{"cosine","euclidean","manhattan"}},
            {"algorithms",{"bruteforce","kdtree","hnsw","ivfflat"}},
            {"bruteforce",{{"label","Brute Force"}}},{"kdtree",{{"label","KD-Tree"}}},
            {"hnsw",{{"label","HNSW"}}},
            {"hnswDefaults",{{"M",graph.M},{"efConstruction",graph.efConstruction},
                {"efSearch",VectorDB::defaultEfSearch},{"minM",HnswSettings::minM},
                {"maxM",HnswSettings::maxM},{"maxBreadth",HnswSettings::maxBreadth},
                {"autoBuildLimit",VectorDB::demoLimit}}},
            {"ivfflat",{{"label","IVF-Flat"},{"metrics",{"euclidean","cosine"}},
                        {"nlist",IVFFlat::defaultLists},{"nprobe",IVFFlat::defaultProbes},
                        {"unsupported","IVF-Flat supports Euclidean and cosine distances only."}}},
            {"indexTypes",{"kdtree","hnsw","ivfflat"}},
            {"defaultK",VectorDB::defaultK},{"maxK",VectorDB::maxK},
            {"defaultSeed",HnswSettings{}.seed},{"maxSeed",UINT32_MAX}};
}

inline Json dispatch(Registry& registry, snapshots::Store& store, const httplib::Request& req) {
    const bool read = req.method == "GET";
    const Json j = read ? Json::object() : parse(req.body);
    if (req.path=="/snapshots") {
        Json entries=Json::array();
        for (const auto& item:store.list())
            entries.push_back({{"handle",item.handle},{"name",item.name},
                               {"revision",item.revision},{"checksum",item.crc}});
        return entries;
    }
    if (req.path=="/snapshots/open" || (req.matches.size()>2 && req.matches[2]=="save")) {
        if (req.get_header_value("Content-Type").find("application/json")!=0)
            invalid("body","Snapshots require JSON");
        if (req.path=="/snapshots/open") {
            fields(j,{"handle","checksum","confirm","instanceId","revision"});
            if (required(j,"confirm")!=true) invalid("confirm","Confirm before opening a snapshot");
            std::optional<Version> expected;
            if (j.contains("instanceId") || j.contains("revision")) expected=expectedVersion(j);
            auto opened=store.open(registry,text(j,"handle"),number(j,"checksum",0,UINT32_MAX),expected);
            auto result=describe(*opened.collection,*opened.collection->snapshot());
            if (!opened.skippedIndexes.empty()) result["skippedIndexes"]=opened.skippedIndexes;
            return result;
        }
        fields(j,{"instanceId","revision"});
        auto saved=store.save(registry,req.matches[1].str(),expectedVersion(j));
        return describe(*saved,*saved->snapshot());
    }
    if (req.path == "/collections") {
        if (read) {
            Json list = Json::array();
            for (auto c : registry.list()) list.push_back(describe(*c, *c->snapshot()));
            auto result = capabilities();
            result["algorithms"].push_back("ivfpq");
            result["indexTypes"].push_back("ivfpq");
            result["ivfpq"]={{"label","IVF-PQ"},{"metrics",{"euclidean"}},{"experimental",true},
                {"shortlistFactor",pq::shortlistFactor},{"representatives",pq::Settings{1,0}.representatives},
                {"unsupported","IVF-PQ requires Euclidean distance."}};
            result["collections"] = std::move(list);
            result["defaultSource"] = "numeric";
            result["defaultAlgorithm"] = "bruteforce";
            return result;
        }
        fields(j, {"name","dimension","source","metric"});
        auto c = registry.create(text(j,"name"), int(number(j,"dimension")),
                                 text(j,"source"), text(j,"metric"));
        return describe(*c, *c->snapshot());
    }

    auto c = registry.get(req.matches[1].str());
    const auto action = req.matches[2].str();
    if (read && action == "vectors") {
        auto view = c->snapshot();
        auto result = describe(*c, *view);
        auto& rows = result["records"] = Json::array();
        // Keep unpaged exports compatible. The UI seeks by ID so a late page
        // never scans the whole collection or serializes every coordinate.
        if (!req.has_param("startId")) {
            for (const auto& entry : view->rows) rows.push_back(describeRecord(*entry.second));
            return result;
        }
        const auto raw=req.get_param_value("startId");
        int start=0;
        const auto end=raw.data()+raw.size();
        const auto parsed=std::from_chars(raw.data(),end,start);
        if (req.get_param_value_count("startId")!=1 || parsed.ec!=std::errc{} || parsed.ptr!=end || start<=0)
            invalid("startId","Expected one positive record ID");
        constexpr size_t maxRowsPerPage=500, coordinatesPerPage=65536;
        const size_t limit=std::clamp<size_t>(coordinatesPerPage/c->dimension,1,maxRowsPerPage);
        auto first=view->rows.lower_bound(start);
        if (first==view->rows.end() && !view->rows.empty())
            for (size_t i=0;i<limit && first!=view->rows.begin();++i) --first;
        auto previous=first;
        for (size_t i=0;i<limit && previous!=view->rows.begin();++i) --previous;
        auto it=first;
        for (;it!=view->rows.end() && rows.size()<limit;++it) rows.push_back(describeRecord(*it->second));
        if (previous!=first) result["previousId"]=previous->first;
        if (it!=view->rows.end()) result["nextId"]=it->first;
        auto& categories=result["categories"]=Json::array();
        for (const auto& group:view->categories) {
            if (categories.size()==maxRowsPerPage) {
                result["moreCategories"]=true;
                break;
            }
            categories.push_back(group.first);
        }
        return result;
    }
    if (read && action == "indexes") {
        auto view = c->view();
        auto result = describe(*c, *view.data);
        auto& list = result["indexes"] = Json::array();
        for (const auto& b : view.builds) list.push_back(describeBuild(b));
        return result;
    }
    auto expected = expectedVersion(j);
    if (action == "indexes") {
        auto type=text(j,"type");
        if (!isIndexType(type)) invalid("type","Unsupported index: "+type);
        fields(j, {"instanceId","revision","metric","type","seed","M","efConstruction","nlist","groups","compact"});
        BuildSpec spec{type, text(j,"metric"), {}};
        if (j.contains("seed")) spec.settings.seed = std::uint32_t(number(j,"seed",0,UINT32_MAX));
        if (spec.type=="ivfflat" || spec.type=="ivfpq") spec.nlist=int(number(j,"nlist"));
        else if (j.contains("nlist")) invalid("nlist","Only IVF supports nlist");
        if (spec.type=="ivfpq") {
            spec.groups=j.contains("groups") ? int(number(j,"groups")) : pq::defaultGroups(c->dimension);
            if (j.contains("compact") && !j.at("compact").is_boolean()) invalid("compact","Expected a boolean");
            spec.compact=j.value("compact",false);
        } else if (j.contains("groups") || j.contains("compact")) invalid("type","PQ settings require IVF-PQ");
        if (spec.type != "hnsw" && (j.contains("M") || j.contains("efConstruction")))
            invalid("type","Graph settings require HNSW");
        if (j.contains("M")) spec.settings.M = int(number(j,"M",HnswSettings::minM,HnswSettings::maxM));
        if (j.contains("efConstruction"))
            spec.settings.efConstruction = int(number(j,"efConstruction",spec.settings.M,HnswSettings::maxBreadth));
        auto task = c->beginBuild(expected,spec);
        return describeBuild(c->finishBuild(task));
    }
    if (action == "search" || action == "compare")
        return query(*c,expected,j,action == "compare");

    if (req.method == "POST" && action == "vectors") {
        fields(j, {"instanceId","revision","records"});
        const auto& records = required(j, "records");
        if (!records.is_array()) invalid("records", "Expected an array of records");
        std::vector<VectorItem> rows;
        for (const auto& item : records) rows.push_back(record(item));
        auto write = c->prepareInsert(expected, std::move(rows));
        auto result = describe(*c, *c->publish(write));
        result["ids"] = write.ids;
        return result;
    }
    if (action == "vectors" && (req.method == "PUT" || req.method == "DELETE")) {
        const auto key = req.matches[3].str();
        int id = 0;
        auto end = key.data() + key.size();
        auto parsed = std::from_chars(key.data(), end, id);
        if (parsed.ec != std::errc{} || parsed.ptr != end || id <= 0) invalid("id", "Invalid record ID");
        std::optional<VectorItem> replacement;
        if (req.method == "PUT") {
            fields(j, {"instanceId","revision","record"});
            const auto& row = required(j, "record");
            required(row, "category");
            required(row, "metadata");
            replacement = record(row);
        } else fields(j, {"instanceId","revision"});
        auto write = c->prepareEdit(expected, id, std::move(replacement));
        auto view = c->publish(write);
        auto result = describe(*c, *view);
        result["id"] = id;
        if (req.method == "PUT") result["record"] = describeRecord(*view->rows.at(id));
        return result;
    }
    throw Error(404, "not_found", "path", "Operation not found");
}

inline Json errorBody(const Error& e) {
    return {{"error",e.what()},{"code",e.code},{"field",e.field},{"message",e.what()}};
}

inline void handle(Registry& registry, snapshots::Store& store, const httplib::Request& req, httplib::Response& res) {
    try {
        res.set_content(dispatch(registry, store, req).dump(), "application/json");
    } catch (const std::filesystem::filesystem_error&) {
        res.status=500;
        res.set_content(errorBody(Error(500,"snapshot_io","snapshot","Cannot access the local snapshot directory")).dump(),"application/json");
    } catch (const Error& e) {
        res.status = e.status;
        res.set_content(errorBody(e).dump(), "application/json");
    }
}
} // namespace collections
