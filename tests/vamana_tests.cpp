#include "../collections.h"
#include "../benchmark/reference.h"

using namespace collections;
using oracle::Point;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Data fixture(const std::vector<std::pair<int,float>>& points) {
    Data data;
    for (auto [id,x]:points)
        data.rows.emplace(id,std::make_shared<VectorItem>(VectorItem{id,"","",{x}}));
    return data;
}

void pruning() {
    Data data=fixture({{100,0},{42,1},{7,10},{9,-1},{13,2}});
    auto prune=[&](std::vector<int> old,std::vector<int> added,int r,double alpha) {
        return Vamana::prune(data,100,old,added,r,alpha);
    };
    check(prune({7},{100,42,42,7},2,1)==std::vector<int>{42},"V1 alpha one");
    check(prune({42},{7,100,42},2,1.2)==std::vector<int>({42,7}),"V1 alpha 1.2");
    check(prune({13},{42},2,2)==std::vector<int>{42},"inclusive pruning at equality");
    check(prune({42},{9},1,1)==std::vector<int>{9},"degree one tie");
    check(prune({9,42},{42,9},2,1)==std::vector<int>({9,42}),"tie order");
    check(prune({},{},2,1).empty() && prune({100},{100},2,1).empty(),"empty or self");
    check(prune({7},{},1,1)==std::vector<int>{7},"existing links");
    std::cout<<"PASS V1 0 -> 1,10: alpha 1 keeps ID 42, alpha 1.2 keeps 42,7. Equality, ties and degree one\n";
}

void chain() {
    auto data=fixture({{42,0},{7,10},{101,8},{9,6},{5,1}});
    Vamana::Links links{{42,{7}},{7,{42,101}},{101,{7,9}},{9,{101,5}},{5,{9}}};
    TopK best(1);
    auto small=Vamana::explore(data,links,42,{1},1,&best);
    check(small.visited==std::vector<int>{42} && small.scored==2 && best.sorted()[0].second==42,"narrow stop");
    TopK full(1);
    SearchTrace log(100);
    auto wide=Vamana::explore(data,links,42,{1},5,&full,nullptr,&log);
    check(wide.visited==std::vector<int>({42,7,101,9,5}) && wide.edges==8 && wide.scored==5,"chain order");
    check(full.sorted()==std::vector<Neighbor>{{0,5}},"chain end");
    std::vector<int> expansions;
    for (const auto& event:log.events) if (std::string(event.type)=="expand") expansions.push_back(event.id);
    check(expansions==wide.visited,"actual trace");
    std::cout<<"PASS chain breadth 1 [42], breadth 5 [42,7,101,9,5], 8 directed edges, no repeated expansion\n";
}

void boundaries() {
    auto empty=fixture({});
    Vamana zero(empty,{},17);
    check(!zero.entryId() && !zero.degree() && zero.edges().empty(),"empty graph");
    auto singleton=fixture({{44,3}});
    Vamana one(singleton,{},17);
    check(one.entryId()==44 && !one.degree() && one.edges().at(44).empty(),"singleton");
    auto tied=fixture({{55,1},{2,-1}});
    Vamana pair(tied,{},17);
    check(pair.entryId()==2 && pair.degree()==1 && pair.constructionList()==2,"entry tie and cap");
    Collection db("line","line","numeric","euclidean",1);
    auto base=db.publish(db.prepareInsert(*db.snapshot(),{{42,"","",{0}},{7,"","",{1}},{91,"","",{2}}}));
    BuildSpec spec{"vamana","euclidean",{}};
    auto good=db.finishBuild(db.beginBuild(*base,spec));
    check(good.state==State::Ready && good.index->vamana->entryId()==7,"centroid entry");
    spec.vamana.degree=1;
    auto failed=db.finishBuild(db.beginBuild(*base,spec));
    check(failed.state==State::Failed && !failed.index && failed.error.find("seed 42")!=std::string::npos &&
          failed.error.find("unreachable IDs 91")!=std::string::npos,"unreachable graph published");
    check(db.view().ready("vamana","euclidean","").id==good.id,"failed replacement");
    auto task=db.beginBuild(*base,good.spec);
    db.publish(db.prepareEdit(*base,7,{}));
    check(db.finishBuild(task).state==State::Stale,"late publication");
    std::cout<<"PASS empty, singleton, stable entry, preserved ready build, late publication and "<<failed.error<<"\n";
}

void clustered(int n,int dims,int count) {
    std::mt19937 rng(1805);
    auto point=[&](int cluster) {
        Point row(dims);
        for (float& value:row) value=std::uniform_real_distribution<float>(-1,1)(rng);
        row[cluster]+=3;
        return row;
    };
    std::vector<Point> points;
    std::vector<VectorItem> batch;
    for (int i=0;i<n;++i) {
        points.push_back(point(i%4));
        batch.push_back({i+1,"","",points.back()});
    }
    Collection db("clusters","clusters","numeric","euclidean",dims);
    auto data=db.publish(db.prepareInsert(*db.snapshot(),std::move(batch)));
    BuildSpec spec{"vamana","euclidean",{}};
    spec.settings.seed=1805;
    auto built=db.finishBuild(db.beginBuild(*data,spec));
    if (!built.index) throw std::runtime_error(built.error);
    const auto& graph=*built.index->vamana;
    Vamana repeat(*data,spec.vamana,spec.settings.seed);
    check(graph.entryId()==repeat.entryId() && graph.edges()==repeat.edges(),"seed replay");
    check(graph.passes().size()==2 && graph.passes()[0].alpha==1 && graph.passes()[1].alpha==1.2,"pass schedule");
    std::cout<<"Seed 1805 "<<n<<"x"<<dims<<" entry "<<graph.entryId()<<" buildUs "<<built.buildUs<<'\n';
    for (const auto& pass:graph.passes()) {
        check(pass.reached==size_t(n) && pass.maxDegree<=32,"pass integrity");
        std::cout<<"alpha "<<pass.alpha<<" reached "<<pass.reached<<" edges "<<pass.edges
                 <<" maximum degree "<<pass.maxDegree<<" reverse prunes "<<pass.reversePrunes<<'\n';
    }
    for (const auto& [id,out]:graph.edges()) {
        std::set<int> ids{id};
        for (auto target:out) check(data->rows.count(target) && ids.insert(target).second,"invalid edge");
    }
    std::vector<Point> queries;
    for (int i=0;i<count;++i) queries.push_back(point(i%4));
    for (int width:{10,64,n}) {
        if (width>VamanaSettings::maxList) continue;
        size_t overlap=0, visits=0;
        for (const auto& q:queries) {
            auto expected=oracle::reference(points,q,"euclidean",10,0,0);
            Read read(db,*data,"euclidean",10,q);
            Method method{"vamana",built.id};
            method.searchList=width;
            auto run=read.run(method);
            const auto& visited=run.walk.visited;
            check(run.buildId==built.id && run.hits.size()==10 && std::is_sorted(run.hits.begin(),run.hits.end()),"ranking");
            check(std::set<int>(visited.begin(),visited.end()).size()==visited.size(),"double expansion");
            visits+=visited.size();
            for (auto [distance,id]:run.hits) {
                check(std::abs(oracle::score(q,points.at(id-1),"euclidean",false)-distance)<1e-5,"score");
                for (auto hit:expected) if (hit.id==id) ++overlap;
            }
            if (width==n) {
                check(visited.size()==size_t(n),"unreachable vertex");
                for (size_t i=0;i<expected.size();++i)
                    check(run.hits[i].second==expected[i].id,"full graph mismatch");
            }
        }
        std::cout<<"PASS L="<<width<<" mean expansions "<<double(visits)/count
                 <<" recall@10 "<<overlap<<"/"<<count*10<<'\n';
    }
}

int main(int argc,char**) {
    pruning();
    chain();
    boundaries();
    clustered(512,16,100);
    clustered(128,768,10);
    if (argc>1) clustered(10000,16,100);
}
