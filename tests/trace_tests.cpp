#include "../backend/collections.h"
#include <cassert>

// T1 compares native scores before serialization, including a capped recording.
int main() {
    VectorDB db(2);
    for (int i=1; i<=32; ++i) db.insert("","",{float(i),float(i%5)},cosine);
    VectorDB::Query q;
    q.sourceId=3;
    q.excludeId=3;
    q.k=3;
    q.efSearch=5;
    for (auto metric : {"euclidean","manhattan","cosine"}) {
        q.metric=metric;
        for (auto method : {"bruteforce","kdtree","hnsw","ivfflat"}) {
            q.algo=method;
            if (q.algo=="ivfflat" && !IVFFlat::supports(metric)) continue;
            q.traceLimit=0;
            auto plain=db.execute(q,false).methods.front();
            assert(!plain.replay);
            for (int cap : {1,SearchTrace::maxEvents}) {
                q.traceLimit=cap;
                auto recorded=db.execute(q,false).methods.front();
                assert(recorded.replay && recorded.replay->truncated==(cap==1));
                assert(cap==1 ? recorded.replay->events.size()==1 : recorded.replay->events.size()>1);
                assert(plain.hits.size()==recorded.hits.size());
                for (size_t i=0; i<plain.hits.size(); ++i) {
                    assert(plain.hits[i].id==recorded.hits[i].id);
                    assert(plain.hits[i].dist==recorded.hits[i].dist);
                }
            }
            for (const auto& result : db.execute(q,true).methods) assert(!result.replay);
        }
    }
    std::cout << "PASS T1 native rankings, distances, caps and unrecorded comparisons\n";

    KDTree tree(2);
    tree.insert(VectorItem{1,"","",{1,10}});
    tree.insert(VectorItem{2,"","",{1,0}});
    tree.insert(VectorItem{3,"","",{-1,0}});
    for (auto dist : {euclidean,manhattan,cosine}) {
        SearchTrace log(32);
        auto hits=tree.knn({0,0},1,dist,0,{},nullptr,&log);
        bool visited=false;
        for (const auto& e : log.events) {
            if (e.child!=2) continue;
            assert(std::string(e.type)=="visit" && e.axis==0 && std::string(e.side)=="right");
            if (dist==cosine) assert(!e.bound);
            else assert(e.bound==1 && e.threshold==1 && hits.front().second==2);
            visited=true;
        }
        assert(visited);
    }
    SearchTrace pruned(32);
    tree.knn({-1,0},1,euclidean,0,{},nullptr,&pruned);
    assert(std::any_of(pruned.events.begin(),pruned.events.end(),[](auto& e) {
        return std::string(e.type)=="prune" && e.child==2 && e.bound==2 && e.threshold==0;
    }));
    std::cout << "PASS KD equality, cosine traversal and strict pruning\n";

    std::vector<Record> rows;
    for (float x : {-4.f,4.f,5.5f,14.5f})
        rows.push_back(std::make_shared<VectorItem>(VectorItem{int(rows.size()+1),"","",{x}}));
    IVFFlat index(rows,{{0},{10}});
    for (int probes : {1,2}) {
        SearchTrace log(32);
        IVFFlat::Probe work;
        auto hits=index.knn({4.9f},1,probes,work,0,{},false,&log);
        assert(hits[0].second==probes+1 && std::abs(hits[0].first-(probes==1 ? .9 : .6))<1e-6);
        assert(log.events[0].list==0 && log.events[1].list==1);
        assert(std::string(log.events[1].type)==(probes==1 ? "skip" : "select"));
        bool recovered=false;
        for (const auto& e : log.events)
            if (e.list==1 && e.id==3 && e.displaced==2 && e.rank==1) recovered=true;
        assert(recovered==(probes==2));
    }
    std::cout << "PASS I1 trace: second probe replaces 4 with 5.5\n";
}
