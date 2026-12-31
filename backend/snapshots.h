#pragma once

#include "collections.h"
#include "../third_party/json.hpp"
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <regex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace collections::snapshots {
namespace fs = std::filesystem;
using Bytes = std::vector<unsigned char>;
constexpr size_t prefix = 16, maxFile = 256u << 20, maxText = 1u << 20;
constexpr size_t maxRows = 1000000, maxDimensions = 65536, maxRecipes = 64;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

inline void require(bool valid, const char* message) {
    if (!valid) throw Error(422,"invalid_snapshot","snapshot",message);
}
inline void ioCheck(bool ok, const char* message) {
    if (!ok) throw Error(500,"snapshot_io","snapshot",message);
}
inline bool validHandle(const std::string& id) {
    static const std::regex format("[0-9]{1,10}(-[0-9]{1,10}){3}");
    return id.size() <= 43 && std::regex_match(id,format);
}

// CRC-32/ISO-HDLC over the payload. All integers and IEEE float bits are little-endian.
inline std::uint32_t checksum(const Bytes& bytes) {
    static const auto table=[]{
        std::array<std::uint32_t,256> t{};
        for (unsigned i=0;i<t.size();++i) {
            auto v=i;
            for (int n=0;n<8;++n) v=(v>>1)^((v&1)?0xedb88320u:0);
            t[i]=v;
        }
        return t;
    }();
    std::uint32_t crc=UINT32_MAX;
    for (size_t i=prefix;i<bytes.size();++i) crc=(crc>>8)^table[(crc^bytes[i])&255];
    return ~crc;
}

struct Writer {
    Bytes bytes{'G','V','D','B',1,0,0,0,0,0,0,0,0,0,0,0};
    void put(size_t offset, std::uint32_t x) {
        for (int i=0;i<4;++i) bytes[offset+i]=static_cast<unsigned char>(x>>(i*8));
    }
    void u32(std::uint32_t x) {
        require(bytes.size()<=maxFile-4,"Snapshot exceeds the file limit");
        auto offset=bytes.size();
        bytes.resize(offset+4);
        put(offset,x);
    }
    void u64(std::uint64_t x) { u32(std::uint32_t(x)); u32(x>>32); }
    void text(const std::string& s) {
        require(s.size()<=maxText && bytes.size()+s.size()+4<=maxFile,"Snapshot text exceeds the limit");
        u32(s.size());
        bytes.insert(bytes.end(),s.begin(),s.end());
    }
};

struct Reader {
    const Bytes& bytes;
    size_t pos=0;
    size_t remaining() const { return bytes.size()-pos; }
    std::uint32_t u32() {
        require(remaining()>=4,"Truncated snapshot");
        std::uint32_t x=0;
        for (int i=0;i<4;++i) x |= std::uint32_t(bytes[pos++])<<(i*8);
        return x;
    }
    std::uint64_t u64() { auto low=u32(); return low | (std::uint64_t(u32())<<32); }
    std::string text() {
        auto n=u32();
        require(n<=maxText && n<=remaining(),"Invalid snapshot text length");
        std::string value(bytes.begin()+pos,bytes.begin()+pos+n);
        pos+=n;
        try { if (n) (void)nlohmann::json(value).dump(); }
        catch (const nlohmann::json::exception&) { require(false,"Invalid UTF-8 in snapshot"); }
        return value;
    }
    std::uint32_t header(size_t length) {
        require(length>=prefix && length<=maxFile && u32()==0x42445647,"Invalid snapshot header");
        require(u32()==1,"Unsupported snapshot version");
        require(u32()==length-prefix,"Invalid snapshot payload length");
        return u32();
    }
};

// Each record stores an ID, position, two string lengths and float32 values.
// Check the lower bound before allocating a large temporary byte buffer.
inline bool fitsRecordMinimum(size_t count, size_t dimension) {
    constexpr size_t fixed = 4 + 8 + 4 + 4;
    return dimension<=maxDimensions && count<=maxRows &&
           count<=(maxFile-prefix)/(fixed+sizeof(float)*dimension);
}

inline Bytes encode(const Collection& c, const View& view, const std::vector<BuildSpec>& recipes) {
    const auto& d=*view.data;
    require(validHandle(c.id),"Invalid collection handle");
    require(size_t(c.dimension)<=maxDimensions && d.rows.size()<=maxRows,"Snapshot dimensions or count exceed limits");
    require(fitsRecordMinimum(d.rows.size(),c.dimension),"Snapshot records exceed the file limit");
    Writer w;
    w.u64(d.revision);
    w.text(c.id); w.text(c.name); w.text(c.source); w.text(c.metric);
    w.u32(c.dimension); w.u32(d.highestId); w.u64(d.lastPosition); w.u32(d.rows.size());
    for (const auto& [id,row]:d.rows) {
        w.u32(id); w.u64(row->position);
        w.text(row->metadata); w.text(row->category);
        for (float value:row->emb) {
            std::uint32_t bits;
            std::memcpy(&bits,&value,4);
            w.u32(bits);
        }
    }
    require(recipes.size()<=maxRecipes,"Too many index recipes");
    w.u32(recipes.size());
    for (const auto& spec:recipes) {
        require(isIndexType(spec.type),"Cannot save unsupported index");
        w.text(spec.type); w.text(spec.metric);
        w.u32(spec.settings.M); w.u32(spec.settings.efConstruction); w.u32(spec.settings.seed);
        w.u32(spec.nlist);
        w.u32(IVFFlat::sampleLimit); w.u32(IVFFlat::maxIterations);
        if (spec.type=="ivfpq") {
            w.u32(pq::Model::format); w.u32(spec.groups); w.u32(spec.compact);
        }
    }
    w.put(8,w.bytes.size()-prefix);
    w.put(12,checksum(w.bytes));
    return std::move(w.bytes);
}

struct Prepared {
    std::shared_ptr<Collection> collection;
    std::vector<BuildTask> tasks;
    std::vector<std::string> skippedIndexes{};
};

inline Prepared decode(const Bytes& bytes, const std::string& handle) try {
    Reader r{bytes};
    const auto crc=r.header(bytes.size());
    require(crc==checksum(bytes),"Snapshot checksum mismatch");
    auto data=std::make_unique<Data>();
    data->revision=r.u64();
    auto id=r.text(), name=r.text(), source=r.text(), metric=r.text();
    require(validHandle(id) && id==handle,"Snapshot collection ID mismatch");
    require(name.find_first_not_of(" \t\r\n")!=std::string::npos &&
            source.find_first_not_of(" \t\r\n")!=std::string::npos,"Missing collection name or source");
    validateMetric(metric);
    const auto dims=r.u32(), highest=r.u32();
    data->lastPosition=r.u64();
    auto count=r.u32();
    require(dims && dims<=maxDimensions,"Invalid snapshot dimensions");
    require(highest<=INT32_MAX && data->lastPosition<=highest && count<=data->lastPosition &&
            (highest==0)==(data->lastPosition==0),"Invalid snapshot high-water mark");
    // Every deleted position needs a separate mutation after at least one insert.
    require(data->revision<=Version::maxRevision &&
            (highest ? data->revision>data->lastPosition-count : data->revision==0),
            "Invalid snapshot revision");
    require(count<=maxRows && count<=r.remaining()/(20+4*dims),"Invalid snapshot record count");
    data->highestId=int(highest);
    std::set<std::uint64_t> positions;
    for (unsigned i=0;i<count;++i) {
        auto key=r.u32();
        auto position=r.u64();
        require(key && key<=highest && !data->rows.count(int(key)),"Duplicate or invalid record ID");
        require(position && position<=data->lastPosition && positions.insert(position).second,
                "Duplicate or invalid insertion position");
        VectorItem row{int(key),r.text(),r.text(),{},position};
        require(dims<=r.remaining()/4,"Truncated snapshot coordinates");
        row.emb.resize(dims);
        for (float& value:row.emb) {
            auto bits=r.u32();
            std::memcpy(&value,&bits,4);
            require(std::isfinite(value),"Nonfinite snapshot coordinate");
        }
        require(metric!="cosine" || std::any_of(row.emb.begin(),row.emb.end(),[](float x){return x!=0;}),
                "Zero vector in cosine snapshot");
        data->categories[row.category].insert(row.id);
        data->rows.emplace(int(key),std::make_shared<const VectorItem>(std::move(row)));
    }
    require(!count || count!=data->lastPosition || data->rows.count(data->highestId),
            "Missing highest issued ID without a deletion");
    Prepared out{std::make_shared<Collection>(id,name,source,metric,int(dims),std::move(data)),{}};
    auto recipes=r.u32();
    require(recipes<=maxRecipes && recipes<=r.remaining()/32,"Invalid snapshot recipe count");
    auto revision=out.collection->snapshot();
    for (unsigned i=0;i<recipes;++i) {
        BuildSpec spec{r.text(),r.text(),{}};
        spec.settings.M=int(r.u32());
        spec.settings.efConstruction=int(r.u32());
        spec.settings.seed=r.u32();
        spec.nlist=int(r.u32());
        require(spec.nlist>0 && r.u32()==IVFFlat::sampleLimit && r.u32()==IVFFlat::maxIterations,
                "Unsupported snapshot training settings");
        // v1 has no recipe length. Only this retired layout has a known extension.
        if (spec.type=="vamana") {
            const auto degree=r.u32(), list=r.u32();
            const auto bits=r.u64();
            double alpha;
            static_assert(sizeof(alpha)==sizeof(bits) && std::numeric_limits<double>::is_iec559);
            std::memcpy(&alpha,&bits,sizeof(alpha));
            require(spec.metric=="euclidean" && degree>=1 && degree<=128 && list>=1 && list<=4096 &&
                    std::isfinite(alpha) && alpha>=1,"Invalid legacy graph settings");
            out.skippedIndexes.push_back(spec.type);
            continue;
        }
        require(isIndexType(spec.type),"Unknown index recipe length. Export records with a compatible build.");
        if (spec.type=="ivfpq") {
            require(r.u32()==pq::Model::format,"Unsupported codebook format");
            spec.groups=int(r.u32());
            auto compact=r.u32();
            require(compact<=1,"Invalid compact flag");
            spec.compact=compact!=0;
        }
        for (const auto& task:out.tasks) require(!task.spec.matches(spec),"Duplicate index recipe");
        out.tasks.push_back(out.collection->beginBuild(*revision,spec));
    }
    require(!r.remaining(),"Unexpected trailing snapshot data");
    out.collection->markSaved(revision->revision,crc,snapshotRecipes(out.collection->view().builds,maxRecipes));
    return out;
} catch (const Error& error) {
    // Metric and recipe validation are shared with the live API. Here their
    // inputs came from the snapshot, not from the caller's open request.
    if (error.status!=400) throw;
    throw Error(422,"invalid_snapshot","snapshot","Invalid saved "+error.field+". "+error.what());
}

inline Bytes readFile(const fs::path& path, bool summary=false) {
    require(fs::is_regular_file(fs::symlink_status(path)),"Snapshot is missing or is not a regular file");
    auto length=fs::file_size(path);
    require(length>=prefix && length<=maxFile,"Invalid snapshot file size");
    // The picker needs only the prefix, revision, collection ID and name.
    size_t n=summary ? std::min<size_t>(length,prefix+8+4+43+4+maxText) : length;
    std::ifstream file(path,std::ios::binary);
    Bytes bytes(prefix);
    ioCheck(bool(file.read(reinterpret_cast<char*>(bytes.data()),prefix)),"Could not read the snapshot");
    Reader{bytes}.header(length);
    bytes.resize(n);
    ioCheck(bool(file.read(reinterpret_cast<char*>(bytes.data()+prefix),n-prefix)),"Could not read the snapshot");
    return bytes;
}

inline void writeFile(const fs::path& path, const Bytes& bytes) {
#ifdef _WIN32
    HANDLE file=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    ioCheck(file!=INVALID_HANDLE_VALUE,"Could not create the temporary snapshot");
    DWORD written=0;
    bool done=WriteFile(file,bytes.data(),DWORD(bytes.size()),&written,nullptr) &&
              written==bytes.size() && FlushFileBuffers(file);
    bool closed=CloseHandle(file);
#else
    int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
    ioCheck(fd>=0,"Could not create the temporary snapshot");
    bool done=::write(fd,bytes.data(),bytes.size())==ssize_t(bytes.size()) && ::fsync(fd)==0;
    bool closed=::close(fd)==0;
#endif
    if (!done || !closed) {
        std::error_code ignored;
        fs::remove(path,ignored);
        ioCheck(false,"Could not finish writing the snapshot");
    }
}

inline void replaceFile(const fs::path& temp, const fs::path& dest) {
#ifdef _WIN32
    bool ok=MoveFileExW(temp.c_str(),dest.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH);
#else
    bool ok=::rename(temp.c_str(),dest.c_str())==0;
#endif
    ioCheck(ok,"Snapshot replacement failed. The previous file was kept.");
}

struct Summary {
    std::string handle, name;
    std::uint64_t revision;
    std::uint32_t crc;
};

// The in-process Store mutex cannot serialize two local servers sharing a
// directory. Hold this lock only for the on-disk identity check and rename.
class SaveLock {
#ifdef _WIN32
    HANDLE handle;
#else
    int fd;
#endif
public:
    explicit SaveLock(const fs::path& destination) {
#ifdef _WIN32
        auto path=destination;
        path+=".lock";
        handle=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,
                           FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
        ioCheck(handle!=INVALID_HANDLE_VALUE,"Could not lock the snapshot for saving. Retry the save.");
#else
        fd=::open(destination.parent_path().c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
        ioCheck(fd>=0,"Could not open the snapshot directory for saving");
        if (::flock(fd,LOCK_EX)!=0) {
            ::close(fd);
            ioCheck(false,"Could not lock the snapshot directory for saving");
        }
#endif
    }
    SaveLock(const SaveLock&)=delete;
    SaveLock& operator=(const SaveLock&)=delete;
    ~SaveLock() {
#ifdef _WIN32
        CloseHandle(handle);
#else
        ::close(fd);
#endif
    }
};

inline void checkDestination(const fs::path& dest, std::optional<std::uint32_t> expected) {
    // A missing destination allows a first save or recovery after the owner
    // moved a damaged file aside. Never replace an unrecognized existing file.
    if (!fs::exists(fs::symlink_status(dest))) return;
    if (expected) {
        const auto previous=readFile(dest);
        if (Reader{previous,12}.u32()==*expected && checksum(previous)==*expected) return;
    }
    throw Error(409,"snapshot_changed","handle",
                "Another process changed the saved file. Keep a backup before saving again.");
}

class Store {
    const fs::path folder;
    std::mutex mutex;
    std::future<void> rebuilding;

    fs::path destination(const std::string& handle) const {
        if (!validHandle(handle)) invalid("handle","Expected a server-issued snapshot handle");
        return folder/(handle+".gvdb");
    }

public:
    explicit Store(fs::path folder):folder(std::move(folder)) {}

    std::vector<Summary> list() const {
        std::vector<Summary> result;
        if (!fs::exists(folder)) return result;
        for (const auto& file:fs::directory_iterator(folder)) {
            if (file.path().extension()!=".gvdb" || !fs::is_regular_file(file.symlink_status())) continue;
            auto id=file.path().stem().u8string();
            if (!validHandle(id)) continue;
            try {
                auto bytes=readFile(file.path(),true);
                Reader r{bytes,12};
                auto crc=r.u32();
                auto revision=r.u64();
                require(r.text()==id,"Mismatched handle");
                result.push_back({id,r.text(),revision,crc});
            } catch (const Error&) {
                // Keep damaged files discoverable so Open reports the validation failure.
                result.push_back({id,"",0,0});
            }
        }
        return result;
    }

    std::shared_ptr<Collection> save(Registry& registry, const std::string& id, const Version& expected,
            const std::function<void(const fs::path&,const fs::path&)>& replace=replaceFile) {
        std::lock_guard<std::mutex> lock(mutex);
        auto c=registry.get(id);
        auto dest=destination(id);
        auto temp=folder/(id+"."+VectorDB::newInstance()+".tmp");
        auto view=c->view(&expected);
        auto recipes=snapshotRecipes(view.builds,maxRecipes);
        auto bytes=encode(*c,view,recipes);
        fs::create_directories(folder);
        writeFile(temp,bytes);
        try {
            {
                auto verified=readFile(temp);
                require(bytes==verified,"Snapshot verification failed");
                decode(verified,id);
            }
            SaveLock guard(dest);
            checkDestination(dest,c->lastChecksum());
            replace(temp,dest);
        } catch (...) {
            std::error_code ignored;
            fs::remove(temp,ignored);
            throw;
        }
        c->markSaved(view.data->revision,Reader{bytes,12}.u32(),std::move(recipes));
        return c;
    }

    struct Opened {
        std::shared_ptr<Collection> collection;
        std::vector<std::string> skippedIndexes;
    };

    Opened open(Registry& registry,const std::string& handle,
                std::uint32_t crc,const std::optional<Version>& expected) {
        std::lock_guard<std::mutex> lock(mutex);
        auto bytes=readFile(destination(handle));
        auto pending=decode(bytes,handle);
        if (Reader{bytes,12}.u32()!=crc)
            throw Error(409,"snapshot_changed","handle","Snapshot changed. Refresh and confirm again.");
        if (rebuilding.valid()) rebuilding.get();
        auto c=pending.collection;
        registry.install(c,expected);
        if (!pending.tasks.empty()) {
            auto rebuild=[c,tasks=std::move(pending.tasks)]{
                for (const auto& task:tasks) c->finishBuild(task);
            };
            try { rebuilding=std::async(std::launch::async,rebuild); }
            catch (const std::system_error&) { rebuild(); }
        }
        return {c,std::move(pending.skippedIndexes)};
    }
};
} // namespace collections::snapshots
