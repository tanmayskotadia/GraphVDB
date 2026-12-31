#include "../backend/snapshots.h"
#include <cassert>

using namespace collections;
using namespace collections::snapshots;

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("Expected snapshot failure");
}

int main(int argc,char** argv) {
    assert(fitsRecordMinimum(1000000,16));
    assert(fitsRecordMinimum(10000,768));
    assert(!fitsRecordMinimum(100000,768));
    assert(!fitsRecordMinimum(maxRows+1,1));
    assert(argc==2);
    fs::path folder=fs::path(argv[1])/VectorDB::newInstance();
    Store store(folder);
    Registry registry(16);
    auto c=registry.create("precision",1,"custom numeric","euclidean");
    auto d=c->publish(c->prepareInsert(*c->snapshot(),{
        {1,"one","x",{1.00004f}}, {2,"two","y",{1.00001f}}, {3,"gone","z",{3}}}));
    d=c->publish(c->prepareEdit(*d,3,{}));
    assert(!c->lastSaved() && store.list().empty() && !fs::exists(folder));
    store.save(registry,c->id,*d);
    auto path=folder/(c->id+".gvdb");
    auto good=readFile(path);
    auto prepared=decode(good,c->id);
    auto copy=prepared.collection->snapshot();
    assert(copy->highestId==3 && copy->lastPosition==3 && copy->revision==2);
    assert(copy->instanceId!=d->instanceId && copy->categories==d->categories);
    for (const auto& [id,row]:copy->rows)
        assert(row->emb==d->rows.at(id)->emb && row->position==d->rows.at(id)->position);
    auto first=Read(*prepared.collection,*copy,"euclidean",2,{1}).run({"bruteforce",{}});
    assert(first.hits.size()==2 && first.hits[0].second==2 && first.hits[1].second==1);
    auto next=c->publish(c->prepareInsert(*d,{{0,"next","x",{9}}}));
    assert(next->highestId==4 && c->lastSaved()==2);
    reject([&]{store.save(registry,c->id,*next,[](const fs::path&,const fs::path&){
        ioCheck(false,"Simulated interrupted replacement");
    });});
    assert(readFile(path)==good && c->lastSaved()==2 && c->snapshot()==next);
    for (auto& file:fs::directory_iterator(folder)) assert(file.path()==path);
    std::cout<<"PASS S1 float32 round trip, positions, high-water ID, interrupted replacement\n";
    store.save(registry,c->id,*next);
    assert(readFile(path)!=good && c->lastSaved()==3);
    std::cout<<"PASS atomic overwrite of prior snapshot\n";
    assert(!c->saveStatus(*next).second);
    store.save(registry,c->id,*next,[&](const auto& temp,const auto& dest){
        assert(c->finishBuild(c->beginBuild(*next,{"kdtree","euclidean",{}})).state==State::Ready);
        replaceFile(temp,dest);
    });
    assert(c->saveStatus(*next).second && decode(readFile(path),c->id).tasks.empty());
    store.save(registry,c->id,*next);
    assert(!c->saveStatus(*next).second && decode(readFile(path),c->id).tasks.size()==1);
    assert(c->finishBuild(c->beginBuild(*next,{"kdtree","euclidean",{}})).state==State::Ready);
    assert(!c->saveStatus(*next).second);
    std::cout<<"PASS concurrent index creation stays unsaved and identical rebuild stays saved\n";
    for (auto method:{"kdtree","hnsw","ivfflat"})
        assert(c->finishBuild(c->beginBuild(*next,{method,"euclidean",{},2})).state==State::Ready);
    std::promise<void> frozen,release;
    auto saving=std::async(std::launch::async,[&]{
        store.save(registry,c->id,*next,[&](const auto& temp,const auto& dest){
            frozen.set_value();
            release.get_future().wait();
            replaceFile(temp,dest);
        });
    });
    frozen.get_future().wait();
    auto newer=c->publish(c->prepareEdit(*next,1,{}));
    release.set_value();
    saving.get();
    assert(c->lastSaved()==3 && newer->revision==4);
    auto bytes=readFile(path);
    auto pending=decode(bytes,c->id);
    auto active=pending.collection;
    auto saved=active->snapshot();
    assert(!active->saveStatus(*saved).second);
    assert(saved->revision==3 && saved->rows.size()==3 && pending.tasks.size()==3);
    reject([&]{registry.install(active,*next);});
    assert(registry.get(c->id)==c);
    auto late=c->prepareEdit(*newer,2,{});
    auto queued=c->beginBuild(*newer,{"kdtree","euclidean",{}});
    registry.install(active,*newer);
    reject([&]{c->publish(late);});
    assert(c->finishBuild(queued).state==State::Stale);
    reject([&]{active->snapshot(next.get());});
    assert(registry.get(c->id)==active);
    Read during(*active,*saved,"euclidean",2,{1});
    for (const auto& b:active->view().builds) assert(b.state==State::Building);
    assert(during.run({"bruteforce",{}}).hits==first.hits);
    reject([&]{during.run({"kdtree",{}});});
    for (const auto& task:pending.tasks) assert(active->finishBuild(task).state==State::Ready);
    assert(!active->saveStatus(*saved).second);
    Read after(*active,*saved,"euclidean",2,{1});
    for (auto method:{"kdtree","hnsw","ivfflat"})
        assert(after.run({method,{},50,2}).hits==first.hits);
    auto broken=bytes;
    broken.pop_back();
    reject([&]{decode(broken,c->id);});
    broken=bytes;
    broken.back()^=1;
    reject([&]{decode(broken,c->id);});
    assert(active->snapshot()==saved && readFile(path)==bytes);
    std::cout<<"PASS concurrent edit while saving, fresh instance, stale writes, scan during rebuild and recall\n";
}
