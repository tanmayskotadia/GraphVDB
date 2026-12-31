#include "../backend/collections.h"
#include "../benchmark/reference.h"

using namespace collections;
using oracle::Point;

void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("IVF-PQ accepted invalid input");
}

struct Fixture {
    Collection db;
    Snapshot data;
    std::vector<Record> rows;
    Fixture(std::vector<Point> points,const std::vector<std::string>& labels={})
        : db("test","test","numeric","euclidean",int(points.at(0).size())) {
        std::vector<VectorItem> batch;
        for (size_t i=0;i<points.size();++i)
            batch.push_back({int(i+1),"",labels.empty()?"":labels.at(i),points[i]});
        data=db.publish(db.prepareInsert(*db.snapshot(),std::move(batch)));
        for (const auto& entry:data->rows) rows.push_back(entry.second);
    }
};

void training() {
    Fixture f({{0,0},{0,1},{1,0},{1,1},{10,10},{10,11},{11,10},{11,11}});
    auto build=f.db.finishBuild(f.db.beginBuild(*f.data,{"ivfflat","euclidean",{},2}));
    auto p=pq::Partition::from(build);
    pq::Settings s{2,19,2};
    auto m=pq::Model::fit(p,s);
    auto repeated=pq::Model::fit(p,s);
    check(m.books==repeated.books && m.trainingIds==p.flat.summary().trainingIds,"seed or training IDs");
    for (auto book:m.books) {
        std::sort(book.begin(),book.end());
        check(book==pq::Center({-.5,.5}),"expected shared residuals, not original coordinates");
    }
    auto restored=pq::Model::load(pq::Json::parse(m.save().dump()),p,m.id);
    check(restored.save()==m.save(),"model persistence");
    reject([&]{pq::Model::fit(p,{3,19,2});});
    reject([&]{pq::Model::fit(p,{0,19,2});});
    reject([&]{pq::Model::fit(p,{2,19});});
    reject([&]{pq::Model::fit(p,{2,19,257});});
    IVFFlat cosineIndex({f.rows[1],f.rows[2]},"cosine",1,42);
    reject([&]{pq::Model::fit({cosineIndex,*f.data,"cos"},{2,19,2});});
    auto tampered=m.save();
    tampered["centers"][0][0]=777;
    reject([&]{pq::Model::load(tampered,p,m.id);});
    tampered=m.save();
    tampered["trainingIds"][0]=999;
    reject([&]{pq::Model::load(tampered,p,m.id);});
    tampered=m.save();
    tampered["books"][0][0]=std::numeric_limits<double>::max();
    reject([&]{pq::Model::load(tampered,p,m.id);});
    auto wrongSample=m;
    std::swap(wrongSample.trainingIds[0],wrongSample.trainingIds[1]);
    reject([&]{wrongSample.validate(p);});
    reject([&]{pq::IVFPQ invalid(p,wrongSample);});
    IVFFlat fixed(f.rows,{{10,20}});
    pq::Model known{"known","fixed",*f.data,s,{},fixed.summary().centers,{{-1,4},{-3,2}}};
    known.validate({fixed,*f.data,"fixed"});
    check(known.decode(0,{1,0})==pq::Center({14,17}),"manual decode");
    reject([&]{known.decode(0,{2,0});});
    f.db.publish(f.db.prepareEdit(*f.data,1,{}));
    build={};
    check(pq::Model::fit(p,s).books==m.books,"retired partition was not pinned");
    std::cout<<"PASS 10a repeatable training, versions, invalid inputs, decode [1,0] -> [14,17]\n";
}

void scoring() {
    Fixture f({{10},{100}},{"first","second"});
    IVFFlat flat(f.rows,{{0},{100}});
    pq::Partition p{flat,*f.data,"coarse"};
    pq::Model model{"two",p.id,p.source,{1,42,2},{},flat.summary().centers,{{0,10}}};
    pq::IVFPQ index(p,model);
    check(index.codes(0)==std::vector<std::uint8_t>{1} &&
          index.codes(1)==std::vector<std::uint8_t>{0} && index.codeBytes()==2,"one byte per group");
    auto both=index.shortlist(*f.data,{99},2,2);
    check(both.squaredScores==std::vector<Neighbor>{{1,2},{7921,1}} &&
          both.lists==std::vector<int>{1,0},"P2 per-center tables");
    auto limited=index.shortlist(*f.data,{99},1,2);
    check(limited.scored==1 && limited.squaredScores.front().second==2,"one list");
    for (auto r:{index.shortlist(*f.data,{99},2,1,2),index.shortlist(*f.data,{99},2,1,0,"first")})
        check(r.squaredScores==std::vector<Neighbor>{{7921,1}} && r.scored==1,"filter before top k");
    auto empty=index.shortlist(*f.data,{99},2,1,1,"first");
    check(!empty.scored && !empty.eligible && empty.lists.empty(),"empty filter did work");
    reject([&]{index.shortlist(*f.data,{0},3,2);});
    reject([&]{index.shortlist(*f.data,{0},0,2);});
    reject([&]{index.shortlist(*f.data,{0},1,0);});
    reject([&]{index.shortlist(*f.data,{0,1},1,2);});
    reject([&]{index.shortlist(*f.data,{NAN},1,2);});
    reject([&]{index.shortlist(*f.data,{0},1,2,17);});
    reject([&]{pq::Model::load(model.save(),p,"other model");});
    auto stale=model.save();
    stale["format"]=2;
    reject([&]{pq::Model::load(stale,p,model.id);});
    auto changed=p;
    changed.id="new build";
    reject([&]{pq::Model::load(model.save(),changed,model.id);});
    reject([&]{pq::IVFPQ mixed(changed,model);});
    auto newer=f.db.publish(f.db.prepareEdit(*f.data,2,VectorItem{2,"","first",{100}}));
    reject([&]{index.shortlist(*newer,{99},2,1);});
    check(index.shortlist(*f.data,{99},2,1).squaredScores.front().second==2,"pinned view lost");
    // The closer center is visited first, but the second list has the better code.
    Fixture other(std::vector<Point>{{0},{51}});
    IVFFlat coarse(other.rows,{{0},{100}});
    pq::Partition second{coarse,*other.data,"other"};
    pq::IVFPQ merged(second,{"merge",second.id,second.source,{1,42,2},{},coarse.summary().centers,{{0,-49}}});
    auto winner=merged.shortlist(*other.data,{49},2,1);
    check(winner.lists==std::vector<int>{0,1} && winner.squaredScores==std::vector<Neighbor>{{4,2}},
          "later list did not displace first candidate");
    std::cout<<"PASS 10b P2 scores ID 1 = 7921, ID 2 = 1, filters, probes and stale models\n";
}

void rescoring() {
    Fixture f({{14,14},{10.1f,10.1f}});
    IVFFlat flat(f.rows,{{10,10}});
    pq::Partition p{flat,*f.data,"fixed"};
    pq::IVFPQ index(p,{"P1",p.id,p.source,{2,42,2},{},flat.summary().centers,{{0,10},{0,10}}});
    check(index.codes(0)==std::vector<std::uint8_t>({0,0,0,0}),"P1 codes");
    auto one=index.knn(*f.data,{10,10},1,1,1);
    auto both=index.knn(*f.data,{10,10},1,1,2);
    pq::Originals disk(*f.data);
    auto diskOne=index.knn(*f.data,{10,10},1,1,1,0,{},&disk);
    auto diskBoth=index.knn(*f.data,{10,10},1,1,2,0,{},&disk);
    check(diskOne.hits==one.hits && diskBoth.hits==both.hits &&
          diskOne.io.rows==1 && diskBoth.io.rows==2 && !disk.failureCount(),"P1 compact rescoring");
    check(!one.exact && one.hits.size()==1 && one.hits[0].second==1,"P1 shortlist tie");
    check(!both.exact && both.hits[0].second==2 && std::abs(both.hits[0].first-.141421L)<.000002L,
          "P1 full Euclidean distance");
    reject([&]{index.knn(*f.data,{10,10},2,1,1);});
    reject([&]{index.knn(*f.data,{10,10},0,1,1);});
    std::cout<<"PASS 10c P1 one candidate ID 1, two candidates ID 2 at "<<both.hits[0].first<<"\n";

    int checks=0;
    std::mt19937 rng(1003);
    for (int dims:{2,16,64}) {
        std::vector<Point> rows(80,Point(dims));
        std::vector<std::string> labels;
        for (auto& point:rows) {
            for (auto& x:point) x=float(int(rng()%201)-100)/11;
            labels.push_back(labels.size()%4 ? "a":"b");
        }
        rows[1]=rows[0]; // Equal exact distances use the stable ID.
        Fixture data(rows,labels);
        auto build=data.db.finishBuild(data.db.beginBuild(*data.data,{"ivfflat","euclidean",{},4}));
        auto part=pq::Partition::from(build);
        pq::IVFPQ trained(part,pq::Model::fit(part,{size_t(dims/2),13,8}));
        pq::Originals originals(*data.data);
        for (int i=0;i<12;++i) {
            auto query=rows[0];
            if (i) for (auto& x:query) x=float(int(rng()%37)-18)/3;
            for (auto category:std::vector<std::optional<std::string>>{{},"a","b","unknown"})
            for (int excluded:{0,1,4}) for (int k:{1,10,90}) {
                auto actual=trained.knn(*data.data,query,k,4,90,excluded,category);
                auto compact=trained.knn(*data.data,query,k,4,90,excluded,category,&originals);
                check(compact.hits==actual.hits && compact.io.rows==actual.candidates.eligible,
                      "disk-backed exhaustive rank and eligible reads");
                auto expected=oracle::reference(rows,query,"euclidean",k,excluded,0,false,labels,category);
                check(actual.hits.size()==expected.size(),"exhaustive size");
                check(actual.candidates.scored==actual.candidates.eligible,"filtered coverage");
                for (size_t j=0;j<expected.size();++j)
                    check(actual.hits[j]==Neighbor{expected[j].distance,expected[j].id},"exhaustive rank");
                ++checks;
            }
        }
    }
    std::cout<<"PASS "<<checks<<" exhaustive rank and distance comparisons per mode, resident and disk, seed 1003\n";
}

void byteBoundary() {
    std::vector<Point> points;
    for (int i=0;i<256;++i) points.emplace_back(768,float(i));
    Fixture f(points);
    auto build=f.db.finishBuild(f.db.beginBuild(*f.data,{"ivfflat","euclidean",{},1}));
    auto p=pq::Partition::from(build);
    auto trained=pq::Model::fit(p,{96,42});
    auto saved=pq::Json::parse(trained.save().dump());
    pq::IVFPQ index(p,pq::Model::load(saved,p,trained.id));
    check(index.codeBytes()==points.size()*96,"incorrect 768D code size");
    const auto& codes=index.codes(0);
    std::vector<std::set<int>> used(96);
    for (size_t i=0;i<points.size();++i) {
        auto start=codes.begin()+i*96;
        std::vector<std::uint8_t> row(start,start+96);
        for (size_t g=0;g<row.size();++g) used[g].insert(row[g]);
        const auto& original=p.flat.buckets()[0][i]->emb;
        check(index.codebook().decode(0,row)==pq::Center(original.begin(),original.end()),"768D decode");
    }
    for (const auto& group:used) check(group.size()==256,"byte range incomplete");
    std::cout<<"PASS 768D persisted model, every code 0 through 255 in all 96 groups, 96 bytes per row\n";
}

int main() {
    training();
    scoring();
    rescoring();
    byteBoundary();
}
