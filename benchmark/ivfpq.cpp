// A standalone CPU experiment. Run via ivfpq.py on an existing benchmark workload.
#include "../backend/collections.h"
#include "points.h"
#include "memory.h"

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}

int main() try {
    const auto data=Json::parse(std::ifstream("workload.json"));
    const auto config=Json::parse(std::cin);
    const auto& protocol=data.at("protocol");
    const int dims=data.at("dimension"), count=data.at("count"), k=config.at("k");
    const int budget=config.at("shortlist"), nlist=config.at("nlist");
    const auto probes=config.at("probes").get<std::vector<int>>();
    const std::string metric=data.at("metric");
    Selection selection(data);
    const bool compact=config.value("compact",false);
    std::unique_ptr<pq::Originals> disk;
    collections::Snapshot snapshot;
    std::shared_ptr<const collections::Index> resident;
    Json report;
    auto started=Clock::now();
    auto prepare=[&] {
        collections::Collection db("experiment","IVF-PQ","numeric",metric,dims);
        std::vector<VectorItem> rows;
        auto train=load("train.f32",count,dims,metric);
        for (int i=0;i<count;++i) rows.push_back({i+1,"",selection.categories.at(i),std::move(train[i])});
        snapshot=db.publish(db.prepareInsert(*db.snapshot(),std::move(rows)));
        HnswSettings settings;
        settings.seed=config.at("partitionSeed");
        auto build=db.finishBuild(db.beginBuild(*snapshot,{"ivfflat",metric,settings,nlist}));
        auto partition=pq::Partition::from(build);
        report["memoryWithFlat"]=memoryUsage();
        auto start=Clock::now();
        auto model=pq::Model::fit(partition,{config.at("groups"),config.at("seed")});
        report["fitUs"]=elapsed(start);
        start=Clock::now();
        pq::IVFPQ index(partition,std::move(model));
        report["encodeUs"]=elapsed(start);
        report["flatBuildUs"]=build.buildUs;
        if (compact) {
            disk=std::make_unique<pq::Originals>(*snapshot);
            // Keep only identity and eligibility metadata for the isolated serving pass.
            auto thin=std::make_shared<collections::Data>();
            thin->instanceId=snapshot->instanceId;
            thin->revision=snapshot->revision;
            thin->categories=snapshot->categories;
            for (const auto& [id,row]:snapshot->rows)
                thin->rows.emplace(id,std::make_shared<const VectorItem>(
                    VectorItem{id,row->metadata,row->category,{},row->position}));
            snapshot=thin;
        } else resident=build.index;
        return index;
    };
    auto index=prepare();
    report["buildAndImportUs"]=elapsed(started);
    report["servingMemory"]=memoryUsage();
    report["diskBytes"]=disk ? disk->diskBytes() : 0;
    report["compact"]=compact;
    report["codeBytes"]=index.codeBytes();
    report["originalBytes"]=size_t(count)*dims*sizeof(float);
    report["samples"]=Json::array();
    if (!compact) report["memoryWithBoth"]=report["servingMemory"];
    std::ofstream saved(config.at("modelPath").get<std::string>());
    saved<<index.codebook().save().dump();
    saved.close();
    if (!saved) throw std::runtime_error("Cannot save trained model");

    auto queries=load("queries.f32",protocol.at("measured"),dims,metric);
    auto warm=load("warmup.f32",protocol.at("warmups"),dims,metric);
    for (int nprobe:probes) {
        auto run=[&](const Point& q,int queryId,int method,int repeat) {
            if (compact && method==0) return;
            IVFFlat::Probe work;
            std::vector<Neighbor> hits;
            pq::Result result;
            const int limit=method==1 ? budget : count;
            auto begin=Clock::now();
            if (method==0) {
                // Match the collection reader's empty-set shortcut before routing either method.
                Eligibility eligible(snapshot->categories,count,selection.category,selection.excluded);
                if (eligible.count) hits=resident->ivf->knn(q,k,nprobe,work,selection.excluded,selection.category);
            } else {
                result=index.knn(*snapshot,q,k,nprobe,limit,selection.excluded,selection.category,disk.get());
                hits=std::move(result.hits);
            }
            const double us=elapsed(begin);
            if (!queryId) return;
            Json sample={{"method",method==0?"ivfflat":method==1?"ivfpq":"ivfpq-all-candidates"},
                         {"queryId",queryId},{"repeat",repeat},{"nprobe",nprobe},{"us",us},
                         {"exact",method==0 && nprobe==nlist},{"hits",hits},
                         {"lists",method==0?work.scanned:result.candidates.lists},
                         {"scored",method==0?work.candidates:result.candidates.scored},
                         {"reads",result.io.rows},{"bytesRead",result.io.bytes},
                         {"rescored",result.candidates.squaredScores.size()}};
            report["samples"].push_back(std::move(sample));
        };
        for (const auto& q:warm) for (int m=0;m<3;++m) run(q,0,m,0);
        for (int repeat=0;repeat<protocol.at("repeats").get<int>();++repeat)
            for (size_t i=0;i<queries.size();++i)
                for (int m=0;m<3;++m) run(queries[i],int(i)+1,(m+repeat)%3,repeat);
    }
    report["afterQueries"]=memoryUsage();
    report["readFailures"]=disk ? disk->failureCount() : 0;
    std::cout<<report.dump()<<'\n';
} catch (const std::exception& e) {
    std::cerr<<"IVF-PQ experiment failed: "<<e.what()<<'\n';
    return 1;
}
