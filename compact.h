#pragma once

#include "collection_data.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#else
#include <unistd.h>
#endif
#include <sys/stat.h>

namespace pq {
struct Reads {
    size_t rows=0, bytes=0;
};

// A process-local scratch file, never a durable snapshot. The OS drops it at close.
// Header and records are native-endian. A stable ID is independent of file order.
class Originals {
    friend struct CompactFixture;
    using File=std::unique_ptr<std::FILE,decltype(&std::fclose)>;
    static File create() {
#ifdef _WIN32
        auto path=std::filesystem::temp_directory_path()/("graphvdb-"+VectorDB::newInstance()+".tmp");
        int fd=-1;
        if (_wsopen_s(&fd,path.c_str(),_O_BINARY|_O_CREAT|_O_EXCL|_O_RDWR|_O_TEMPORARY|_O_NOINHERIT,
                      _SH_DENYRW,_S_IREAD|_S_IWRITE)!=0)
            throw std::runtime_error("Could not create compact originals");
        auto file=_fdopen(fd,"w+b");
        if (!file) _close(fd);
#else
        auto file=std::tmpfile();
#endif
        if (!file) throw std::runtime_error("Cannot open compact originals");
        return File(file,std::fclose);
    }
    File file=create();
    mutable std::mutex mutex;
    mutable std::atomic<size_t> failures{0};
    collections::Version source;
    size_t dims, stride;
    std::string header;
    std::map<int,std::uint64_t> offsets;

    static std::uint32_t checksum(int id,const std::vector<float>& vector) {
        std::uint32_t hash=2166136261u ^ std::uint32_t(id);
        for (const float& x:vector) {
            std::uint32_t bits;
            std::memcpy(&bits,&x,4);
            hash=(hash^bits)*16777619u;
        }
        return hash;
    }
    bool seek(std::uint64_t offset) const {
#ifdef _WIN32
        return _fseeki64(file.get(),offset,SEEK_SET)==0;
#else
        return ::fseeko(file.get(),offset,SEEK_SET)==0;
#endif
    }
    bool complete() const {
#ifdef _WIN32
        auto length=_filelengthi64(_fileno(file.get()));
#else
        struct stat info{};
        if (::fstat(fileno(file.get()),&info)!=0) return false;
        auto length=info.st_size;
#endif
        return length>=0 && std::uint64_t(length)==diskBytes();
    }
    [[noreturn]] void fail(const char* reason) const {
        ++failures;
        throw collections::Error(503,"compact_read","buildId",reason);
    }

public:
    explicit Originals(const collections::Data& data):source(data),
        dims(data.rows.empty()?0:data.rows.begin()->second->emb.size()),stride(8+4*dims) {
        static_assert(sizeof(float)==4 && sizeof(int)==4);
        if (!dims) throw std::invalid_argument("No original vectors");
        header="GVOR1 "+source.instanceId+" "+std::to_string(source.revision)+" "+
               std::to_string(dims)+" "+std::to_string(data.rows.size())+"\n";
        auto write=[&](const void* ptr,size_t n){
            if (std::fwrite(ptr,1,n,file.get())!=n) throw std::runtime_error("Compact write failed");
        };
        write(header.data(),header.size());
        for (const auto& [id,row]:data.rows) {
            if (id!=row->id || row->emb.size()!=dims) throw std::invalid_argument("Invalid original record");
            offsets.emplace(id,header.size()+offsets.size()*stride);
            const auto check=checksum(id,row->emb);
            write(&id,4);
            write(row->emb.data(),4*dims);
            write(&check,4);
        }
        if (std::fflush(file.get())!=0) throw std::runtime_error("Could not finish compact file");
    }
    size_t diskBytes() const { return header.size()+stride*offsets.size(); }
    size_t failureCount() const { return failures.load(); }

    std::vector<Neighbor> rescore(const collections::Version& expected,const std::vector<float>& query,
                                  const std::vector<Neighbor>& candidates,int k,Reads& io,SearchTrace* log=nullptr) const {
        io={};
        if (source.instanceId!=expected.instanceId || source.revision!=expected.revision)
            fail("Original vectors belong to another revision");
        validateVector(query,dims);
        if (candidates.empty()) return {};
        std::lock_guard<std::mutex> lock(mutex);
        // A short tail invalidates the file even if only early IDs were shortlisted.
        if (!complete()) fail("Compact originals have an unexpected file length");
        auto read=[&](void* ptr,size_t n){
            auto got=std::fread(ptr,1,n,file.get());
            io.bytes+=got;
            if (got!=n) fail("Truncated compact original");
        };
        std::string actual(header.size(),'\0');
        if (!seek(0)) fail("Cannot seek to original header");
        read(actual.data(),actual.size());
        if (actual!=header) fail("Compact header mismatch");
        TopK best(std::min(k,int(candidates.size())));
        std::vector<float> original(dims);
        for (auto [score,id]:candidates) {
            auto it=offsets.find(id);
            if (it==offsets.end() || !seek(it->second)) fail("Missing original ID");
            int key;
            std::uint32_t check;
            read(&key,4);
            read(original.data(),4*dims);
            read(&check,4);
            if (key!=id || check!=checksum(id,original)) fail("Corrupt compact original");
            ++io.rows;
            best.offer({euclidean(query,original),id},log);
        }
        return best.sorted();
    }
};
} // namespace pq
