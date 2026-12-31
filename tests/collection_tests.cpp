#include "../backend/collections.h"
#include <future>

using namespace collections;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class Action>
void fails(int status, Action action) {
    try { action(); }
    catch (const Error& err) {
        require(err.status == status && !err.field.empty(), "wrong error");
        return;
    }
    throw std::runtime_error("missing error");
}

void ownership() {
    Registry registry(16);
    auto a = registry.create("a",2,"numeric","euclidean");
    auto b = registry.create("b",768,"numeric","cosine");
    auto before = b->snapshot();
    fails(400,[&]{ b->prepareInsert(*before,{{0,"","",std::vector<float>(16,1)}}); });
    require(b->snapshot() == before, "wrong dimension advanced state");
    auto x = a->publish(a->prepareInsert(*a->snapshot(),{{1,"one","a",{1,0}}}));
    auto y = b->publish(b->prepareInsert(*before,{{1,"other","b",std::vector<float>(768,1)}}));
    require(x->rows.at(1)->metadata=="one" && y->rows.at(1)->metadata=="other" &&
            x->instanceId!=y->instanceId && registry.demo.size()==0, "workspace isolation");
    std::cout << "PASS distinct collections, same ID, 16D rejected for 768D\n";
}

void writers() {
    Collection c("1","example","test","euclidean",2);
    auto first=c.publish(c.prepareInsert(*c.snapshot(),{{1,"a","",{1,0}},{2,"b","",{3,0}}}));
    std::promise<void> prepared, resume;
    auto barrier=resume.get_future();
    auto other=std::async(std::launch::async,[&] {
        auto deletion=c.prepareEdit(*first,2,std::nullopt);
        prepared.set_value();
        barrier.wait();
        fails(409,[&]{c.publish(deletion);});
    });
    auto edit=c.prepareEdit(*first,1,VectorItem{1,"new","",{4,0}});
    prepared.get_future().wait();
    auto second=c.publish(edit);
    resume.set_value();
    other.get();
    require(c.snapshot()==second && second->revision==2 && second->rows.count(2) &&
        first->rows.at(1)->emb[0]==1 && second->rows.at(1)->position==1, "writer conflict");
    auto third=c.publish(c.prepareEdit(*second,2,std::nullopt));
    fails(400,[&]{c.prepareInsert(*third,{{2,"","",{1,0}}});});
    auto last=c.publish(c.prepareInsert(*third,{{0,"","",{1,0}}}));
    require(last->highestId==3 && !last->rows.count(2),"deleted ID reused");
    std::cout<<"PASS W2 paused writer rejected, retry succeeded with fresh revision, high water 3\n";
}

void views() {
    Collection c("1","example","test","euclidean",2);
    const BuildSpec tree{"kdtree","euclidean",{}};
    auto v1=c.publish(c.prepareInsert(*c.snapshot(),{{1,"","",{1,0}},{2,"","",{3,0}}}));
    auto ready=c.finishBuild(c.beginBuild(*v1,tree));
    auto paused=c.beginBuild(*v1,tree);
    require(c.view().builds.back().state==State::Building,"build hidden");
    Read compare(c,*v1,"euclidean",2,{0,0});
    auto scan=compare.run({"bruteforce",{}});
    auto deletion=std::async(std::launch::async,[&]{
        return c.publish(c.prepareEdit(*v1,1,std::nullopt));
    });
    auto v2=deletion.get(); // barrier between the two methods and before publication
    auto oldTree=compare.run({"kdtree",ready.id});
    require(scan.hits==oldTree.hits && scan.hits.size()==2 && scan.hits[0].second==1,"comparison mixed views");
    require(c.finishBuild(paused).state==State::Stale,"old revision published");
    Read after(c,*v2,"euclidean",2,{0,0});
    fails(409,[&]{after.run({"kdtree",ready.id});});
    auto older=c.beginBuild(*v2,tree);
    auto winner=std::async(std::launch::async,[&]{return c.finishBuild(c.beginBuild(*v2,tree));}).get();
    require(c.finishBuild(older).state==State::Stale,"late build replaced winner");
    auto result=Read(c,*v2,"euclidean",2,{0,0}).run({"kdtree",{}});
    require(result.buildId==winner.id && result.hits.size()==1 && result.hits[0].second==2,"stale hit");
    Collection recreated("1","example","test","euclidean",2);
    auto reset=recreated.publish(recreated.prepareInsert(*recreated.snapshot(),{{1,"","",{9,0}}}));
    require(reset->revision==v1->revision && reset->instanceId!=v1->instanceId,"instance reused");
    fails(409,[&]{Read stale(recreated,*v1,"euclidean",2,{0,0});});
    std::cout<<"PASS W3 build barriers and W4 pinned views, reset and stale handles\n";
}

void agreement() {
    std::mt19937 rng(409);
    Collection c("1","random","test","euclidean",16);
    std::vector<VectorItem> batch;
    for (int i=0; i<128; ++i) {
        std::vector<float> vec(16);
        for (auto& x:vec) x = float(int(rng()%7)-3);
        batch.push_back({0,"",i%2?"odd":"even",vec});
    }
    auto data=c.publish(c.prepareInsert(*c.snapshot(),batch));
    for (auto metric:{"cosine","euclidean","manhattan"}) {
        auto build=c.finishBuild(c.beginBuild(*data,{"kdtree",metric,{}}));
        for (int id=1; id<=128; ++id) {
            Read q(c,*data,metric,10,{},id,id,id%3?std::optional<std::string>("odd"):std::nullopt);
            require(q.run({"bruteforce",{}}).hits==q.run({"kdtree",build.id}).hits,"KD mismatch");
        }
    }
    std::cout<<"PASS 384 balanced tree comparisons with exclusions and filters, seed 409\n";
}

void appendBatches() {
    Collection c("1","batches","test","euclidean",2);
    Version v=*c.snapshot();
    for (int batch=0; batch<100; ++batch) {
        auto write=c.prepareInsert(v,{{0,"","a",{1,2}},{0,"","b",{3,4}}});
        require(write.ids==std::vector<int>{2*batch+1,2*batch+2},"auto IDs");
        v=*c.publish(write);
        fails(409,[&]{ c.publish(write); });
    }
    auto pinned=c.snapshot();
    auto more=c.prepareInsert(v,{{0,"","a",{5,6}},{0,"","c",{7,8}}});
    auto newer=c.publish(more);
    require(pinned->rows.size()==200 && pinned->categories.at("a").size()==100 &&
            pinned->categories.count("c")==0 && pinned->revision==100,"pinned view changed");
    require(newer->categories.at("a").size()==101 && newer->categories.at("c").count(202) &&
            newer->rows.at(202)->position==202 && newer->revision==101,"merged batch");
    std::cout<<"PASS sequential batches, pinned versions and category membership\n";
}

int main() {
    appendBatches();
    ownership();
    writers();
    views();
    agreement();
}
