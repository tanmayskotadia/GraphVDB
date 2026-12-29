// One process per method, using the same collection and worker paths as Search.
#include "../adapters/worker.h"
#include "points.h"
#include "memory.h"

using namespace collections;

int main() try {
    const Json data=Json::parse(std::ifstream("workload.json")), config=Json::parse(std::cin);
    const int n=data.at("count"), d=data.at("dimension"), k=config.at("k"), lists=config.at("nlist");
    const std::string metric=data.at("metric"), type=config.at("method");
    const auto& schedule=data.at("protocol");
    Collection db("trial","trial","numeric",metric,d);
    auto train=load("train.f32",n,d,metric);
    std::vector<VectorItem> rows;
    for (int i=0;i<n;++i) rows.push_back({i+1,"","",std::move(train[i])});
    auto snapshot=db.publish(db.prepareInsert(*db.snapshot(),std::move(rows)));
    Method method{type,{}};
    HnswSettings settings;
    settings.seed=data.at("seed");
    const bool worker=type=="ivfrabitq", scan=type=="bruteforce";
    workers::LocalEngine engine(type,config.value("port",""),"60000","worker");
    Json report={{"method",type},{"revision",snapshot->revision},{"originalBytes",size_t(n)*d*4},
                 {"diskBytes",0},{"buildUs",0}};
    if (worker) {
        Json request={{"type",type},{"metric",metric},{"nlist",config.at("nlist")},{"seed",settings.seed}};
        auto build=engine.index(db,*snapshot,request);
        method.buildId=build.at("buildId");
        report["buildMemory"]=memoryUsage();
        Json operation={{"type",type},{"op","close"},{"buildId",method.buildId}};
        engine.index(db,*snapshot,operation);
        operation["op"]="open";
        auto opened=engine.index(db,*snapshot,operation);
        report.update(opened);
        report["diskBytes"]=opened.at("indexBytes");
        report["trainingCount"]=n;
    } else if (!scan) {
        auto build=db.finishBuild(db.beginBuild(*snapshot,{type,metric,settings,lists,pq::defaultGroups(d)}));
        if (!build.index) throw std::runtime_error(build.error);
        method.buildId=build.id;
        report["buildUs"]=build.buildUs;
        report["buildMemory"]=memoryUsage();
        auto view=db.view();
        auto& flat=*view.ready("ivfflat",metric,"").index->ivf;
        report["trainingCount"]=flat.summary().trainingIds.size();
        report["trainingIds"]=flat.summary().trainingIds;
        report["flatBytes"]=flat.indexBytes();
        if (build.index->compressed) report["codeBytes"]=build.index->compressed->codeBytes();
        std::vector<int> partition(n,-1);
        for (int group=0;group<lists;++group)
            for (const auto& row:flat.buckets()[group]) partition.at(row->id-1)=group;
        report["partition"]=partition;
    }
    report["buildId"]=method.buildId;
    report["servingMemory"]=memoryUsage();
    auto queries=load("queries.f32",schedule.at("measured"),d,metric);
    auto warm=load("warmup.f32",schedule.at("warmups"),d,metric);
    std::vector<Ranking> reference;
    if (worker) for (const auto& q:queries)
        reference.push_back(Read(db,*snapshot,metric,k,q).run({"bruteforce",{}}));
    auto probes=config.at("probes").get<std::vector<int>>();
    auto budgets=config.at("candidates").get<std::vector<int>>();
    if (scan) probes={0};
    if (scan || type=="ivfflat") budgets={0};
    for (int p:probes) for (int budget:budgets) {
        method.nprobe=p;
        method.shortlist=budget;
        auto run=[&](const Point& q,int id,int repeat) {
            Read read(db,*snapshot,metric,k,q);
            Ranking rank;
            Json sample;
            if (worker) {
                auto answer=engine.search(db,read,method,budget,id<0 ? read.run({"bruteforce",{}}) : reference.at(id));
                rank=std::move(answer.ranking);
                for (auto key:{"backendUs","roundTripUs","rawIds","rawScores","candidateRecall","rescored"})
                    sample[key]=answer.details.at(key);
            } else {
                rank=read.run<false>(method);
                sample["rescored"]=rank.rescored;
            }
            if (id<0) return;
            sample.update({{"queryId",id},{"repeat",repeat},{"nprobe",p},{"budget",budget},
                           {"hits",rank.hits},{"latencyUs",rank.us}});
            report["samples"].push_back(std::move(sample));
        };
        for (const auto& q:warm) run(q,-1,0);
        for (int repeat=0;repeat<schedule.at("repeats").get<int>();++repeat)
            for (size_t i=0;i<queries.size();++i) run(queries[i],int(i),repeat);
    }
    std::cout<<report.dump()<<'\n';
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
