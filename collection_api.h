#pragma once

#include "collections.h"
#include "httplib.h"
#include "json.hpp"
#include <charconv>

namespace collections {
using Json = nlohmann::json;

inline Json parse(const std::string& body) {
    // Reject duplicate object members, even when a key uses a Unicode escape.
    std::vector<std::set<std::string>> keys;
    auto check = [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 32) invalid("body", "JSON nesting too deep");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            invalid("body", "Duplicate JSON field");
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    if (body.find('\0') != std::string::npos) invalid("body", "Unexpected null byte");
    try { return Json::parse(body, check); }
    catch (const Json::exception&) { invalid("body", "Malformed JSON or number outside range"); }
}

inline void fields(const Json& j, std::initializer_list<std::string> allowed) {
    if (!j.is_object()) invalid("body", "Expected a JSON object");
    for (auto it = j.begin(); it != j.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            invalid(it.key(), "Unknown field");
}

inline const Json& required(const Json& j, const char* key) {
    if (!j.contains(key)) invalid(key, std::string("Missing ") + key);
    return j.at(key);
}

inline std::string text(const Json& j, const char* key, bool allowEmpty = false) {
    const auto& value = required(j, key);
    if (!value.is_string()) invalid(key, "Expected text");
    auto s = value.get<std::string>();
    if (!allowEmpty && s.find_first_not_of(" \t\r\n") == std::string::npos)
        invalid(key, "Expected nonempty text");
    return s;
}

inline std::uint64_t number(const Json& j, const char* key, std::uint64_t low = 1,
                            std::uint64_t high = std::numeric_limits<int>::max()) {
    const auto& n = required(j, key);
    if (!n.is_number_unsigned() || n.get<std::uint64_t>() < low || n.get<std::uint64_t>() > high)
        invalid(key, std::string("Invalid integer for ") + key);
    return n.get<std::uint64_t>();
}

inline Version expectedVersion(const Json& j) {
    return {text(j, "instanceId"), number(j, "revision", 0, std::numeric_limits<std::uint64_t>::max())};
}

inline std::vector<float> coordinates(const Json& j) {
    const auto& values = required(j, "vector");
    if (!values.is_array()) invalid("vector", "Expected a numeric array");
    std::vector<float> v;
    v.reserve(values.size());
    for (const auto& x : values) {
        if (!x.is_number() || std::abs(x.get<double>()) > std::numeric_limits<float>::max())
            invalid("vector", "Expected finite float32 coordinates");
        v.push_back(x.get<float>());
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
    return {{"collectionId",collection.id},{"name",collection.name},{"dimension",collection.dimension},
            {"source",collection.source},{"metric",collection.metric},{"instanceId",data.instanceId},
            {"revision",data.revision},{"highestId",data.highestId},{"count",data.rows.size()}};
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

inline Json ivfDetails(const IVFFlat& index, const IVFFlat::Probe& probes) {
    auto out = ivfSummary(index);
    out["nprobe"] = probes.scanned.size();
    out["listsScanned"] = probes.scanned;
    out["candidatesEvaluated"] = probes.candidates;
    return out;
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
        if (m.algorithm != "ivfflat") invalid("nprobe","Only IVF-Flat supports nprobe");
        m.nprobe = int(number(j,"nprobe"));
    }
    return m;
}

inline Json ranked(const Read& read, const Method& method, const Ranking& result,
                   const Ranking* reference = nullptr) {
    Json row = {{"algorithm",method.algorithm},{"metric",read.metric},{"k",read.k},
                {"instanceId",read.data().instanceId},{"revision",read.data().revision},
                {"status","ok"},{"latencyUs",result.us},{"exact",method.algorithm != "hnsw"},
                {"effectiveK",result.hits.size()},{"shortfall",read.k-result.hits.size()},
                {"results",Json::array()}};
    if (!result.buildId.empty()) row["buildId"] = result.buildId;
    if (result.ivfBuild) {
        const auto& index = *result.ivfBuild->ivf;
        row.update(ivfDetails(index,result.probes));
        row["buildUs"] = result.buildUs;
        row["exact"] = result.probes.scanned.size() == index.summary().centers.size();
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
    }
    if (reference) {
        auto& missing = row["missingIds"] = Json::array();
        for (auto hit : reference->hits)
            if (!found.count(hit.second)) missing.push_back(hit.second);
        row["recall"] = reference->hits.empty() ? Json(nullptr) :
            Json(1.0 - double(missing.size()) / reference->hits.size());
    }
    return row;
}

inline Json errorBody(const Error& e);

inline Json query(Collection& c, const Version& expected, const Json& j, bool compare) {
    if (compare) fields(j, {"instanceId","revision","metric","k","vector","sourceId","excludeId","filter","methods"});
    else fields(j, {"instanceId","revision","metric","k","vector","sourceId","excludeId","filter",
                    "algorithm","buildId","efSearch","nprobe"});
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
        auto result = read.run(m);
        if (m.algorithm == "ivfflat") {
            const auto reference = read.run({"bruteforce",{}});
            return ranked(read,m,result,&reference);
        }
        return ranked(read,m,result);
    }

    const auto& methods = required(j,"methods");
    if (!methods.is_array() || methods.empty()) invalid("methods","Choose methods to compare");
    const Ranking reference = read.run({"bruteforce",{}});
    auto result = describe(c, read.data());
    result["metric"] = read.metric;
    result["k"] = read.k;
    auto& rows = result["methods"] = Json::array();
    for (const auto& item : methods) {
        fields(item, {"algorithm","buildId","efSearch","nprobe"});
        auto method = readMethod(item);
        try {
            if (method.algorithm == "bruteforce") rows.push_back(ranked(read,method,reference,&reference));
            else rows.push_back(ranked(read,method,read.run(method),&reference));
        } catch (const Error& e) {
            if (e.status != 409 && !(method.algorithm == "ivfflat" && e.field == "metric")) throw;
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
    return {{"metrics",{"cosine","euclidean","manhattan"}},
            {"algorithms",{"bruteforce","kdtree","hnsw","ivfflat"}},
            {"ivfflat",{{"label","IVF-Flat"},{"metrics",{"euclidean","cosine"}},
                        {"nlist",IVFFlat::defaultLists},{"nprobe",IVFFlat::defaultProbes},
                        {"unsupported","IVF-Flat supports Euclidean and cosine distances only."}}},
            {"indexTypes",{"kdtree","hnsw","ivfflat"}},
            {"defaultK",VectorDB::defaultK},{"maxK",VectorDB::maxK},
            {"defaultSeed",HnswSettings{}.seed},{"maxSeed",UINT32_MAX}};
}

inline Json dispatch(Registry& registry, const httplib::Request& req) {
    const bool read = req.method == "GET";
    const Json j = read ? Json::object() : parse(req.body);
    if (req.path == "/collections") {
        if (read) {
            Json list = Json::array();
            for (auto c : registry.list()) list.push_back(describe(*c, *c->snapshot()));
            auto result = capabilities();
            result["collections"] = std::move(list);
            result["defaultSource"] = "numeric";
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
        for (const auto& entry : view->rows) rows.push_back(describeRecord(*entry.second));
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
        fields(j, {"instanceId","revision","metric","type","seed","M","efConstruction","nlist"});
        BuildSpec spec{text(j,"type"), text(j,"metric"), {}};
        if (j.contains("seed")) spec.settings.seed = std::uint32_t(number(j,"seed",0,UINT32_MAX));
        if (spec.type == "ivfflat") spec.nlist = int(number(j,"nlist"));
        else if (j.contains("nlist")) invalid("nlist","Only IVF-Flat supports nlist");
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

inline void handle(Registry& registry, const httplib::Request& req, httplib::Response& res) {
    try {
        res.set_content(dispatch(registry, req).dump(), "application/json");
    } catch (const Error& e) {
        res.status = e.status;
        res.set_content(errorBody(e).dump(), "application/json");
    }
}
} // namespace collections
