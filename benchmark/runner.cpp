// Local, single-threaded worker. Run via run.py in a disposable directory.
#include "../backend/collections.h"
#include "points.h"
#include "memory.h"
#include <tuple>

void writeTruth(size_t id, const std::vector<oracle::Expected>& best, const std::vector<int>& ks) {
    for (int k : ks) {
        Json row = {{"queryId",id}, {"k",k}, {"ids",Json::array()}, {"distances",Json::array()}};
        for (const auto& hit : best) {
            row["ids"].push_back(hit.id);
            row["distances"].push_back(double(hit.distance));
            if (int(row["ids"].size()) == k) break;
        }
        std::cout << row.dump() << '\n';
    }
}

// Scale fixtures use all rows. Keep only one block plus k candidates per query.
void blockedTruth(const Json& data, const std::vector<int>& ks, const std::string& metric) {
    const int dims=data.at("dimension"), count=data.at("count"), block=data.at("blockRows");
    if (block<=0 || count<=0 || !data.at("filters").empty() || !data.at("excludeId").is_null())
        throw std::runtime_error("Expected unfiltered scale input and positive block size");
    auto queries=load("queries.f32",data.at("protocol").at("measured"),dims,metric);
    std::vector<std::vector<oracle::Expected>> best(queries.size());
    const size_t k=*std::max_element(ks.begin(),ks.end());
    const auto less=[](const auto& a,const auto& b) {
        return a.distance==b.distance ? a.id<b.id : a.distance<b.distance;
    };
    std::ifstream input("train.f32",std::ios::binary);
    std::vector<Point> rows(std::min(block,count),Point(dims));
    for (int start=0;start<count;start+=block) {
        const int n=std::min(block,count-start);
        for (int i=0;i<n;++i) {
            if (!input.read(reinterpret_cast<char*>(rows[i].data()),dims*sizeof(float)))
                throw std::runtime_error("Truncated training block");
            validateVector(rows[i],dims);
        }
        for (size_t q=0;q<queries.size();++q) {
            std::vector<oracle::Expected> local;
            local.reserve(n);
            for (int i=0;i<n;++i)
                local.push_back({start+i+1,oracle::score(queries[q],rows[i],metric,false)});
            const auto last=local.begin()+std::min(k,local.size());
            std::partial_sort(local.begin(),last,local.end(),less);
            auto& hits=best[q];
            const auto previous=hits.size();
            hits.insert(hits.end(),local.begin(),last);
            std::inplace_merge(hits.begin(),hits.begin()+previous,hits.end(),less);
            if (hits.size()>k) hits.resize(k);
        }
    }
    if (input.peek()!=EOF) throw std::runtime_error("Trailing training bytes");
    for (size_t q=0;q<queries.size();++q) writeTruth(q+1,best[q],ks);
}

using namespace collections;
using Clock = std::chrono::steady_clock;

long long microsSince(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

// Exercise the actual shared starter store (scan, incremental tree, lazy graph).
void demo() {
    const auto items = Json::parse(std::ifstream("demo.json")).at("items");
    const int dims = items.at(0).at("embedding").size();
    VectorDB db(dims);
    auto before = memoryUsage();
    auto start = Clock::now();
    for (const auto& item : items)
        db.insert(item.at("metadata"), item.at("category"), item.at("embedding"), cosine);
    auto importUs = microsSince(start);
    VectorDB::Query request;
    request.sourceId = 1;
    auto result = db.execute(request, true);
    const auto& graph = result.methods.at(2).graph.value();
    const auto& ivf = result.methods.back().ivf;
    Json report = {{"count",db.size()}, {"dimension",dims}, {"metric",graph.metric},
                   {"before",before}, {"combined",memoryUsage()}, {"importUs",importUs},
                   {"buildId",graph.buildId}, {"revision",graph.revision}, {"graphBuildUs",graph.buildUs}};
    if (ivf) report["ivfflat"] = {{"buildId",ivf->id},{"buildUs",ivf->buildUs},{"indexBytes",ivf->index.indexBytes()}};
    else report["ivfError"] = result.methods.back().error;
    std::cout << report.dump() << '\n';
}

std::string label(const Method& m) {
    return m.algorithm == "ivfflat" ? "ivfflat@" + std::to_string(m.nprobe) : m.algorithm;
}

void measure(const Collection* db, const Data& version, const Json& protocol,
             const std::vector<Point>& warm, const std::vector<Point>& queries,
             const std::vector<int>& ks, std::vector<Method> methods, const Selection& selection,
             int round, const Index* compact) {
    auto search=[&](int k, const Point& point, const Method& method, size_t* count=nullptr) {
        if (!compact) {
            Read read(*db,version,db->metric,k,point,0,selection.excluded,selection.category);
            return count ? read.run(method,count) : read.run<false>(method);
        }
        Ranking r;
        r.buildId=method.buildId;
        r.shortlist=k*pq::shortlistFactor;
        const auto start=Clock::now();
        auto result=compact->compressed->knn(version,point,k,method.nprobe,r.shortlist,
                                             selection.excluded,selection.category,compact->disk.get());
        r.hits=std::move(result.hits);
        r.ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        r.rescored=result.candidates.squaredScores.size();
        r.io=result.io;
        r.probes.scanned=std::move(result.candidates.lists);
        r.probes.candidates=result.candidates.scored;
        if (count) *count=compact->compressed->codebook().centers.size()+r.rescored;
        return r;
    };
    const auto eligible=Eligibility(version.categories,version.rows.size(),selection.category,selection.excluded).count;
    struct Sample {
        int k, run;
        std::string method;
        size_t query;
        Ranking result;
    };
    std::vector<Sample> samples;
    Json schedule = Json::array();
    // Only the engine's steady clock interval goes into samples.
    const auto initialOrder = methods;
    const int lastRun=round ? round : protocol.at("repeats").get<int>();
    for (int k : ks) {
        methods = initialOrder;
        for (int run = round ? round : 1; run <= lastRun; ++run) {
            for (const auto& method : methods) {
                size_t warmed = 0;
                for (const auto& point : warm) {
                    search(k,point,method);
                    ++warmed;
                }
                const size_t first = samples.size();
                for (size_t i = 0; i < queries.size(); ++i) {
                    samples.push_back({k, run, label(method), i, search(k,queries[i],method)});
                }
                schedule.push_back({{"run",run}, {"k",k}, {"method",label(method)},
                                    {"warmups",warmed}, {"measured",samples.size()-first}});
            }
            std::rotate(methods.begin(), methods.begin()+1, methods.end());
        }
    }
    std::cout << schedule.dump() << '\n';
    // One diagnostic pass per distinct query/configuration, outside all timings.
    using Key = std::tuple<int, std::string, size_t>;
    std::map<Key, std::pair<Ranking, size_t>> diagnostics;
    for (const auto& method : methods) {
        for (int k : ks) {
            for (size_t i = 0; i < queries.size(); ++i) {
                size_t count = 0;
                auto observed = search(k,queries[i],method,&count);
                diagnostics.emplace(Key{k,label(method),i}, std::make_pair(std::move(observed),count));
            }
        }
    }
    for (const auto& sample : samples) {
        const auto& r = sample.result;
        const auto& [observed, count] = diagnostics.at({sample.k,sample.method,sample.query});
        if (observed.hits != r.hits || observed.buildId != r.buildId)
            throw std::logic_error("Diagnostic pass changed results");
        Json row = {{"method",sample.method}, {"k",sample.k}, {"run",sample.run},
                    {"eligibleCount",eligible},
                    {"queryId",sample.query+1}, {"latencyUs",double(r.ns)/1000},
                    {"buildId", r.buildId.empty() ? Json(nullptr) : Json(r.buildId)},
                    {"distanceEvaluations",count}, {"ids",Json::array()}, {"distances",Json::array()}};
        if (r.ivfBuild) {
            row["nlist"] = r.ivfBuild->ivf->summary().centers.size();
            row["nprobe"] = observed.probes.scanned.size();
            row["listsScanned"] = observed.probes.scanned;
            row["candidatesEvaluated"] = observed.probes.candidates;
            row["allEligibleScored"] = observed.probes.candidates==eligible;
            row["exact"] = !eligible || row["nlist"] == row["nprobe"];
        }
        if (r.breadth) row["efSearch"] = r.breadth;
        if (compact) {
            row["nprobe"]=observed.probes.scanned.size();
            row["listsScanned"]=observed.probes.scanned;
            row["candidatesEvaluated"]=observed.probes.candidates;
            row["shortlist"]=r.shortlist;
            row["rescored"]=r.rescored;
            row["bytesRead"]=r.io.bytes;
            row["reads"]=r.io.rows;
        }
        if (r.budget.limit) {
            row["efSearchLimit"]=r.budget.limit;
            row["expanded"]=r.budget.expanded;
        }
        for (const auto& [distance,id] : r.hits) {
            row["ids"].push_back(id);
            row["distances"].push_back(double(distance));
        }
        std::cout << row.dump() << '\n';
    }
}

void benchmark(const std::string& mode, std::vector<Point> train, const Json& data, int round) {
    const Selection selection(data);
    const Json settings = Json::parse(std::ifstream("settings.json"));
    const auto& protocol = data.at("protocol");
    const int dims = data.at("dimension");
    const std::string metric = data.at("metric");
    const size_t count = train.size();
    auto db=std::make_unique<Collection>("1","benchmark","synthetic",metric,dims);
    std::shared_ptr<const Index> compact;
    Json profile = {{"mode",mode}, {"beforeImport",memoryUsage()}, {"metric",metric},
                    {"vectorBytes",count*dims*sizeof(float)}, {"idBytes",count*sizeof(int)},
                    {"recordOverheadBytes",count*(sizeof(VectorItem)-sizeof(int)+sizeof(decltype(Data::rows)::value_type))},
                    {"diskIndexBytes",0}};
    auto start = Clock::now();
    std::vector<VectorItem> rows;
    rows.reserve(count);
    for (auto& point : train)
        rows.push_back({int(rows.size()+1), "", selection.categories.at(rows.size()), std::move(point)});
    train.clear();
    train.shrink_to_fit();
    auto snapshot = db->publish(db->prepareInsert(*db->snapshot(), std::move(rows)));
    profile["importUs"] = microsSince(start);
    profile["instanceId"] = snapshot->instanceId;
    profile["revision"] = snapshot->revision;
    profile["afterImport"] = memoryUsage();

    HnswSettings config;
    config.seed = settings.at("graphSeed");
    if (round) {
        config.M=settings.at("M");
        config.efConstruction=settings.at("efConstruction");
    }
    const int breadth = settings.at("efSearch").is_null() ? VectorDB::defaultEfSearch :
                        settings.at("efSearch").get<int>();
    std::vector<Method> methods;
    const IVFFlat::Info* trainingReport = nullptr;
    for (std::string name : {"bruteforce","kdtree","hnsw","ivfflat","ivfpq"}) {
        if (name=="ivfpq" && (!round || mode!=name)) continue;
        if (name == "ivfflat" && !IVFFlat::supports(metric)) continue;
        if (mode != "combined" && mode != name) continue;
        Method method{name,{},breadth};
        Json info = {{"buildId",nullptr}, {"buildUs",nullptr}, {"indexBytes",0}};
        if (name != "bruteforce") {
            BuildSpec spec{name,metric,config,settings.at("nlist")};
            if (name=="ivfpq") {
                spec.groups=pq::defaultGroups(dims);
                spec.compact=true;
            }
            auto build = db->finishBuild(db->beginBuild(*snapshot,spec));
            if (build.state != State::Ready)
                throw std::runtime_error(name + " build " + build.id + " failed: " + build.error);
            method.buildId = build.id;
            info["buildId"] = build.id;
            info["buildUs"] = build.buildUs;
            if (build.index->compressed) {
                compact=build.index;
                const auto& book=compact->compressed->codebook();
                info["groups"]=spec.groups;
                info["representatives"]=book.settings.representatives;
                info["nlist"]=spec.nlist;
                info["seed"]=config.seed;
                info["codeBytes"]=compact->compressed->codeBytes();
                info["indexBytes"]=compact->compressed->codeBytes()+count*sizeof(int)+
                    (spec.nlist+book.settings.representatives)*dims*sizeof(double)+book.trainingIds.size()*sizeof(int);
                info["codebookVersion"]=pq::Model::format;
                profile["diskIndexBytes"]=compact->disk->diskBytes();
                // Release the training collection, coarse index and resident vectors.
                auto thin=std::make_shared<Data>();
                thin->instanceId=snapshot->instanceId;
                thin->revision=snapshot->revision;
                thin->categories=snapshot->categories;
                for (const auto& entry:snapshot->rows) thin->rows.emplace(entry.first,nullptr);
                snapshot=thin;
                db.reset();
                method.nprobe=settings.at("probes").at(0);
            } else if (build.index->tree) {
                info["indexBytes"] = sizeof(Index) + sizeof(KDTree) + count*sizeof(KDNode);
                info["fullTraversal"] = KDTree::fullTraversal(distanceFor(metric));
            } else if (build.index->ivf) {
                const auto& index = *build.index->ivf;
                const auto& training = index.summary();
                info["indexBytes"] = sizeof(Index) + index.indexBytes();
                info["nlist"] = training.centers.size();
                info["seed"] = training.seed;
                trainingReport = &training;
                info["iterations"] = training.iterations;
                info["stopReason"] = training.stopReason;
                info["reseeds"] = training.reseeds;
            } else {
                info["indexBytes"] = sizeof(Index) + build.index->graph->indexBytes();
                info["M"] = config.M;
                info["efConstruction"] = config.efConstruction;
                info["seed"] = config.seed;
                info["efSearch"] = breadth;
            }
        }
        profile["methods"][name] = info;
        if (name == "ivfflat") {
            for (int probes : settings.at("probes")) {
                method.nprobe = probes;
                methods.push_back(method);
            }
        } else methods.push_back(method);
    }
    if (methods.empty()) throw std::runtime_error("Unknown profile mode");
    profile["afterBuild"] = memoryUsage();
    if (compact) profile["methods"]["ivfpq"]["trainingIds"]=compact->compressed->codebook().trainingIds;
    // The collection owns this build for the whole run. Keep potentially large
    // JSON copies of its training data out of the build memory measurement.
    if (trainingReport) {
        auto& report = profile["methods"]["ivfflat"];
        if (!round) report["centers"] = trainingReport->centers;
        report["trainingIds"] = trainingReport->trainingIds;
        report["listSizes"] = trainingReport->listSizes;
    }
    std::cout << profile.dump() << std::endl;
    if (mode == "combined" || round) {
        auto queries = load("queries.f32", protocol.at("measured"), dims, metric);
        auto warm = load("warmup.f32", protocol.at("warmups"), dims, metric);
        measure(db.get(), *snapshot, protocol, warm, queries, protocol.at("ks"), methods,selection,round,compact.get());
    }
}

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3) throw std::runtime_error("Use run.py or scale.py");
    if (const char* bytes=std::getenv("VECTORDB_BENCH_LIMIT")) limitMemory(std::stoull(bytes));
    const auto start=Clock::now();
    const double cpu=cpuSeconds();
    const std::string mode = argv[1];
    if (mode == "demo") { demo(); return 0; }
    const auto data = Json::parse(std::ifstream("workload.json"));
    const auto& protocol = data.at("protocol");
    const int dims = data.at("dimension");
    const std::string metric = data.at("metric");
    collections::validateMetric(metric);
    const auto ks = protocol.at("ks").get<std::vector<int>>();
    if (mode=="blocked") { blockedTruth(data,ks,metric); return 0; }
    auto train = load("train.f32", data.at("count"), dims, metric);
    if (mode == "truth") {
        const auto queries=load("queries.f32",protocol.at("measured"),dims,metric);
        const Selection selection(data);
        for (size_t i=0;i<queries.size();++i)
            writeTruth(i+1,oracle::reference(train,queries[i],metric,*std::max_element(ks.begin(),ks.end()),
                       selection.excluded,0,false,selection.categories,selection.category),ks);
        return 0;
    }
    benchmark(mode, std::move(train), data,argc==3 ? std::stoi(argv[2]) : 0);
    if (argc==3) {
        const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        const double used=cpuSeconds()-cpu;
        std::cout << Json{{"afterQueries",memoryUsage()},{"wallSeconds",seconds},
                          {"cpuSeconds",used},{"cpuPercent",100*used/seconds}}.dump() << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << "Benchmark failed: " << e.what() << '\n';
    return 1;
}
