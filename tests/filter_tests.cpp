#include "../backend/collections.h"
#include <cassert>
using namespace collections;

void exact() {
    Collection c("1","F1","fixture","euclidean",1);
    auto d=c.publish(c.prepareInsert(*c.snapshot(),{{1,"","sport",{1}},{2,"","food",{2}},
        {3,"","math",{3}},{4,"","cs",{4}},{5,"","cs",{5}},{6,"","cs",{6}}}));
    auto check=[&](std::vector<Neighbor> expected) {
        std::map<std::string,std::set<int>> membership;
        for (auto& [id,row]:d->rows) membership[row->category].insert(id);
        assert(membership==d->categories);
        auto tree=c.finishBuild(c.beginBuild(*d,{"kdtree","euclidean",{}}));
        assert(tree.state==State::Ready);
        Read read(c,*d,"euclidean",3,{0},0,4,"cs");
        assert(read.eligibleCount()==expected.size());
        for (auto name:{"bruteforce","kdtree"}) {
            size_t count=777;
            auto result=read.run({name,{}},&count);
            assert(result.hits==expected && count==expected.size());
            auto none=Read(c,*d,"euclidean",3,{0},0,4,"CS").run({name,{}},&count);
            assert(none.hits.empty() && !count);
        }
    };
    check({{5,5},{6,6}});
    Read pinned(c,*d,"euclidean",3,{0},0,4,"cs");
    auto losing=c.prepareEdit(*d,2,VectorItem{2,"","other",{2}});
    d=c.publish(c.prepareEdit(*d,2,VectorItem{2,"","cs",{2}}));
    try { c.publish(losing); assert(false); } catch (const Error& e) { assert(e.status==409); }
    check({{2,2},{5,5},{6,6}});
    d=c.publish(c.prepareEdit(*d,5,{}));
    check({{2,2},{6,6}});
    assert(pinned.run({"kdtree",{}}).hits==std::vector<Neighbor>({{5,5},{6,6}}));
    assert(!d->categories.count("food"));
    std::cout<<"PASS F1 membership, pinned read, write conflict, split traversal and empty set\n";
}

void approximate() {
    Collection c("1","bridge","fixture","euclidean",1);
    std::vector<VectorItem> rows;
    for (int i=1;i<=96;++i)
        rows.push_back({i,"",i>90?"rare":"common",{float(i)}});
    auto d=c.publish(c.prepareInsert(*c.snapshot(),rows));
    BuildSpec spec{"hnsw","euclidean",{}};
    spec.settings.M=2;
    auto graph=c.finishBuild(c.beginBuild(*d,spec));
    assert(graph.state==State::Ready);
    auto lists=c.finishBuild(c.beginBuild(*d,{"ivfflat","euclidean",{},4}));
    assert(lists.state==State::Ready);
    Read read(c,*d,"euclidean",3,{1},0,91,"rare");
    auto scan=read.run({"bruteforce",{}});
    assert(read.eligibleCount()==5 && scan.hits[0].second==92);
    SearchTrace log(1024);
    auto small=read.run({"hnsw",graph.id,1},nullptr,&log);
    assert(small.hits.empty() && small.budget.effective==12 && small.budget.expanded==12);
    assert(std::count_if(log.events.begin(),log.events.end(),[](auto& e){return std::string(e.type)=="widen";})==2);
    SearchTrace bridge(1024);
    auto large=read.run({"hnsw",graph.id,96},nullptr,&bridge);
    assert(large.hits==scan.hits);
    assert(std::any_of(bridge.events.begin(),bridge.events.end(),[](auto& e){
        return std::string(e.type)=="expand" && e.eligible==false;
    }));
    auto one=read.run({"ivfflat",lists.id,50,1});
    assert(one.hits.empty() && !one.probes.candidates && one.probes.scanned.size()==1);
    auto all=read.run({"ivfflat",lists.id,50,4});
    assert(all.hits==scan.hits && all.probes.candidates==5 && all.probes.scanned.size()==4);
    for (auto method:std::vector<Method>{{"hnsw",graph.id},{"ivfflat",lists.id},{"bruteforce",{}}}) {
        size_t evaluations=42;
        auto empty=Read(c,*d,"euclidean",3,{1},0,0,"unknown").run(method,&evaluations);
        assert(!evaluations && empty.hits.empty() && empty.probes.scanned.empty());
        SearchTrace cap(1);
        auto recorded=read.run(method,nullptr,&cap);
        assert(cap.truncated && recorded.hits==read.run<false>(method).hits);
    }
    std::cout<<"PASS filtered graph bridge, widening, budget stop, IVF eligible coverage and T1\n";
}

int main() {
    exact();
    approximate();
    VectorDB demo(1);
    demo.insert("","other",{0},euclidean);
    demo.insert("","match",{3},euclidean);
    demo.insert("","match",{2},euclidean);
    VectorDB::Query q;
    q.metric="euclidean";
    q.category="match";
    q.vector={0};
    q.excludeId=3;
    for (auto method:{"bruteforce","kdtree"}) {
        q.algo=method;
        auto r=demo.execute(q,false).methods.front();
        assert(r.eligibleCount==1 && r.hits.size()==1 && r.hits[0].id==2);
    }
    demo.remove(2);
    for (const auto& r:demo.execute(q,true).methods)
        assert(!r.eligibleCount && !r.distanceEvaluations && !r.recall && r.hits.empty());
    std::cout<<"PASS demo exact selection, deletion, exclusion and empty Compare\n";
}
