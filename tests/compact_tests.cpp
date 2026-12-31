#include "../backend/collections.h"
#include <cassert>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace pq {
struct CompactFixture {
    static void truncate(Originals& file) {
        assert(file.seek(0));
#ifdef _WIN32
        assert(_chsize_s(_fileno(file.file.get()),file.diskBytes()-1)==0);
#else
        assert(ftruncate(fileno(file.file.get()),file.diskBytes()-1)==0);
#endif
    }
    static void corrupt(Originals& file,int id) {
        assert(file.seek(file.offsets.at(id)));
        int wrong=id+1;
        assert(std::fwrite(&wrong,4,1,file.file.get())==1);
        assert(std::fflush(file.file.get())==0);
    }
};
}

int main() {
    collections::Collection c("c","test","numeric","euclidean",1);
    auto d=c.publish(c.prepareInsert(*c.snapshot(),{{90,"","x",{9}},{4,"","x",{1.00001f}},{7,"","y",{1.00004f}}}));
    pq::Originals file(*d);
    pq::Reads io;
    auto hits=file.rescore(*d,{1},{{0,7},{1,4}},2,io);
    assert(hits.size()==2 && hits[0].second==4 && hits[1].second==7);
    assert(io.rows==2 && io.bytes==file.diskBytes()-12);
    std::cout<<"PASS stable IDs and full precision, "<<io.rows<<" reads, "<<io.bytes<<" bytes\n";
    auto reject=[&](const collections::Version& v,int id) {
        auto n=file.failureCount();
        try {file.rescore(v,{1},{{0,4},{1,id}},2,io); assert(false);}
        catch (const collections::Error& e) {assert(e.code=="compact_read" && file.failureCount()==n+1);}
    };
    reject({d->instanceId,d->revision+1},4);
    reject({"other",d->revision},4);
    reject(*d,8);
    pq::CompactFixture::corrupt(file,7);
    reject(*d,7);
    pq::CompactFixture::truncate(file);
    reject(*d,4); // The requested row is intact, but the file is incomplete.
    reject(*d,90);
    assert(io.rows==0 && io.bytes==0 && file.failureCount()==6);
    assert(collections::Read(c,*d,"euclidean",2,{1}).run({"bruteforce",{}}).hits==hits);
    std::cout<<"PASS wrong instance/revision, missing ID, corruption, truncation and scan fallback\n";
}
