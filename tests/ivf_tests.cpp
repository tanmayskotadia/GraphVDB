#include "../backend/collections.h"
#include "../benchmark/reference.h"

using namespace collections;
using oracle::Point;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void rejects(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("IVF accepted invalid input");
}

std::vector<Record> records(const std::vector<Point>& points) {
    std::vector<Record> rows;
    for (const auto& p : points)
        rows.push_back(std::make_shared<VectorItem>(VectorItem{int(rows.size()+1),"","",p}));
    return rows;
}

void training() {
    auto rows = records({{0,0},{0,0},{1,1},{2,2},{8,9},{11,12},{9,10}});
    IVFFlat a(rows,"euclidean",2,17);
    std::reverse(rows.begin(),rows.end());
    IVFFlat b(rows,"euclidean",2,17);
    const auto& info = a.summary();
    check(info.centers == b.summary().centers && info.trainingIds == b.summary().trainingIds &&
          info.listSizes == b.summary().listSizes && info.iterations <= 50 &&
          info.stopReason == "stable assignments", "seed replay");
    std::set<int> ids;
    for (size_t i=0; i<a.buckets().size(); ++i) {
        for (const auto& r : a.buckets()[i]) {
            check(ids.insert(r->id).second,"duplicate ID");
            auto distance = [&](const auto& c) { return std::hypot(c[0]-r->emb[0], c[1]-r->emb[1]); };
            check(distance(info.centers[i]) <= distance(info.centers[1-i]), "wrong final assignment");
        }
    }
    check(ids.size() == rows.size() && info.trainingIds.size() == rows.size()-1, "coverage");
    rejects([&]{ IVFFlat x(rows,"euclidean",7,0); });
    rejects([&]{ IVFFlat x(rows,"euclidean",0,0); });
    rejects([&]{ IVFFlat x({},"euclidean",1,0); });
    rejects([&]{ IVFFlat x(rows,"cosine",2,0); });
    rejects([&]{ IVFFlat x(rows,"manhattan",1,0); });
    rejects([&]{ IVFFlat x(records({{1,2},{3,6}}),"cosine",2,0); });
    rejects([&]{ IVFFlat x({rows[0],rows[0]},"euclidean",1,0); });
    auto original = records({{10,17},{18,1},{17,6},{0,11},{3,2},{4,14},{4,10},{16,2},{8,8},
                             {3,1},{3,5},{14,3},{12,17},{10,5},{13,2},{11,4},{18,17},{19,2}});
    IVFFlat oldCase(original,"euclidean",5,681);
    check(oldCase.summary().centers == IVFFlat(original,"euclidean",5,681).summary().centers,"original replay");
    // K-Means++ avoids the previous empty list, so also exercise a narrower distribution.
    auto recovery=records({{85,0},{79,0},{42,1},{1,1},{0,0},{82,1},{9,1},{64,1},{5,0},{96,0},
        {36,1},{2,1},{40,0},{9,0},{56,0},{7,0},{94,0},{98,1},{77,0},{31,0},{77,1},{88,1},
        {30,0},{92,0},{54,1},{99,0},{51,1},{98,0},{68,0},{28,0},{7,1},{61,0}});
    for (unsigned seed=76786; seed<86786; ++seed) {
        IVFFlat x(recovery,"euclidean",6,seed);
        if (!x.summary().reseeds) continue;
        check(x.summary().centers == IVFFlat(recovery,"euclidean",6,seed).summary().centers,
              "empty cluster recovery changed");
        std::cout << "PASS deterministic empty cluster recovery seed " << seed << '\n';
        return;
    }
    throw std::runtime_error("empty cluster path not exercised");
}

void publication() {
    Collection c("1","test","numeric","euclidean",1);
    auto d = c.publish(c.prepareInsert(*c.snapshot(),{{1,"","",{1}},{2,"","",{1}},{3,"","",{3}}}));
    BuildSpec spec{"ivfflat","euclidean",{},2};
    auto good=c.finishBuild(c.beginBuild(*d,spec));
    check(good.state==State::Ready,"missing ready build");
    auto bad=spec;
    bad.nlist=3;
    check(c.finishBuild(c.beginBuild(*d,bad)).state==State::Failed,"duplicate centers allowed");
    auto older=c.beginBuild(*d,spec);
    check(c.view().ready("ivfflat","euclidean",good.id).id==good.id,"previous build lost");
    auto newer=c.beginBuild(*d,spec);
    check(c.finishBuild(older).state==State::Stale,"superseded build published");
    c.publish(c.prepareEdit(*d,3,{}));
    check(c.finishBuild(newer).state==State::Stale,"deleted ID published");
    std::cout << "PASS unique coverage, assignment, reproducibility, failed and late builds\n";
}

void probeFixture() {
    auto rows=records({{-4},{4},{5.5f},{14.5f}});
    IVFFlat index(rows,{{0},{10}});
    IVFFlat::Probe work;
    auto one=index.knn({4.9f},1,1,work);
    check(one.front().second==2 && std::abs(one.front().first-.9L)<1e-5 &&
          work.scanned==std::vector<int>{0} && work.candidates==2,"I1 one probe");
    auto both=index.knn({4.9f},1,2,work);
    check(both.front().second==3 && std::abs(both.front().first-.6L)<1e-5 &&
          work.scanned==std::vector<int>({0,1}) && work.candidates==4,"I1 full");
    check(index.knn({5},1,1,work)==std::vector<Neighbor>{{1,2}}, "center ID tie");
    rows.erase(rows.begin()+2);
    IVFFlat deleted(rows,{{0},{10}});
    check(deleted.knn({4.9f},1,2,work)==one,"deleted result");
    rejects([&]{index.knn({1},1,0,work);});
    rejects([&]{index.knn({1},1,3,work);});
    rejects([&]{index.knn({1,2},1,1,work);});
    const double extreme=std::numeric_limits<double>::max();
    rejects([&]{ IVFFlat bad(rows,{{extreme}}); });
    rejects([&]{ IVFFlat::probeOrder({0},{{extreme}},1); });
    IVFFlat angular(records({{1,0},{0,1}}),"cosine",2,5);
    rejects([&]{angular.knn({0,0},1,1,work);});
    std::cout << "PASS I1 4.9 -> 4 at " << one.front().first << ", 5.5 at " << both.front().first
              << ", then 4 after deletion. Invalid probes rejected\n";
}

void exact() {
    std::mt19937 rng(606);
    int checks=0;
    for (std::string metric : {"euclidean","cosine"}) {
        for (int dims : {2,16,768}) {
            auto point=[&] {
                Point p(dims);
                for (float& x:p) x = (int(rng()%41)-20)/7.f;
                if (!p.front()) p.front()=1;
                return p;
            };
            std::vector<Point> data;
            for (int i=0;i<38;++i) data.push_back(point());
            data.back()=data[0];
            auto rows=records(data);
            IVFFlat index(rows,metric,5,17);
            IVFFlat::Probe work;
            for (int i=0;i<16;++i) {
                auto q=i?point():data[0];
                for (int k : {1,5,38,50}) for (int excluded : {0,1}) {
                    auto hits=index.knn(q,k,5,work,excluded);
                    auto truth=oracle::reference(data,q,metric,k,excluded,0,false);
                    check(hits.size()==truth.size() && work.candidates==data.size()-(excluded!=0),"size");
                    for (size_t j=0;j<hits.size();++j) {
                        if (hits[j].second==truth[j].id && std::abs(hits[j].first-truth[j].distance)<1e-5) continue;
                        std::cerr.precision(22);
                        std::cerr << "seed 606 " << metric << " dims " << dims << " query " << i
                                  << " excluded " << excluded << " k " << k << " rank " << j+1
                                  << " expected " << truth[j].id << "/" << truth[j].distance
                                  << " got " << hits[j].second << "/" << hits[j].first << '\n';
                        for (const auto& r:rows) {
                            std::cerr << r->id;
                            for (auto x:r->emb) std::cerr << ' ' << x;
                            std::cerr << '\n';
                        }
                        for (auto x:q) std::cerr << x << ' ';
                        throw std::runtime_error("exhaustive rank or original distance");
                    }
                    ++checks;
                }
            }
        }
    }
    std::cout << "PASS " << checks << " seed 606 independent L2 and cosine checks in 2D, 16D and 768D\n";
}

void mutations() {
    for (std::string m : {"cosine","euclidean"}) {
        Collection c("1","changes","numeric",m,2);
        auto d=c.publish(c.prepareInsert(*c.snapshot(),{{1,"","a",{1,2}},{2,"","b",{3,1}}}));
        for (int step=0;step<4;++step) {
            if (step==1) d=c.publish(c.prepareInsert(*d,{{3,"","a",{7,8}}}));
            if (step==2) d=c.publish(c.prepareEdit(*d,1,VectorItem{1,"","b",{9,2}}));
            if (step==3) d=c.publish(c.prepareEdit(*d,2,{}));
            auto pending=c.beginBuild(*d,{"ivfflat",m,{},2});
            Read read(c,*d,m,10,{2,1});
            check(read.run({"bruteforce",{}}).hits.size()==d->rows.size(),"scan during build");
            try { read.run({"ivfflat",{}}); check(false,"stale build reused"); }
            catch (const Error& e) { check(e.status==409,"wrong pending status"); }
            const auto build=c.finishBuild(pending);
            for (auto filter : {std::optional<std::string>{},std::optional<std::string>{"a"}}) {
                Read fresh(c,*d,m,10,{2,1},0,1,filter);
                auto scan=fresh.run({"bruteforce",{}});
                auto all=fresh.run({"ivfflat",build.id,50,2});
                auto timed=fresh.run<false>({"ivfflat",build.id,50,2});
                check(timed.hits==all.hits && timed.probes.scanned.empty() &&
                      timed.probes.candidates==0,"timed pass should omit IVF diagnostics");
                check(scan.hits==all.hits && all.probes.candidates==scan.hits.size(),"update mismatch");
            }
        }
    }
    std::cout << "PASS pending builds, insertion, replacement, deletion, filters and exclusion\n";
}

int main() {
    training();
    publication();
    probeFixture();
    exact();
    mutations();
}
