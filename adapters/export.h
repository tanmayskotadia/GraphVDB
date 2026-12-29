#pragma once

#include "../collection_json.h"
#include "../snapshots.h"

namespace collections::workers {
namespace fs = std::filesystem;

inline void require(bool ok, const char* message = "Invalid worker response") {
    if (!ok) throw Error(503,"worker_error","worker",message);
}

// Keep the host's expected manifest and mapping independent of worker-owned memory.
struct Artifact {
    Json manifest;
    Json artifact;
    std::vector<int> ids;
    long long buildUs = 0, reloadUs = -1;
    std::string id() const { return manifest.at("buildId"); }
    bool matches(const Data& data) const {
        return manifest.at("instanceId")==data.instanceId && manifest.at("revision")==data.revision;
    }
    size_t bytes() const {
        return ids.size()*4*(1+manifest.at("dimension").get<size_t>()) + manifest.dump().size()
            + (artifact.is_null() ? 0 : artifact.at("serializedBytes").get<size_t>());
    }

    void validate(const fs::path& dir) const {
        require(fs::is_directory(fs::symlink_status(dir)),"Invalid worker directory");
        const auto expected = manifest.dump();
        auto file = [&](const char* name, size_t bytes) {
            auto path=dir/name;
            require(fs::is_regular_file(fs::symlink_status(path)) && fs::file_size(path)==bytes,
                    "Invalid worker file or byte count");
            return std::ifstream(path,std::ios::binary);
        };
        auto meta=file("manifest.json",expected.size());
        std::string actual(expected.size(),'\0');
        require(manifest.at("v")==1 && meta.read(actual.data(),actual.size()) && actual==expected,
                "Worker manifest mismatch");
        const auto count=ids.size(), size=count*manifest.at("dimension").get<size_t>()*4;
        auto table=file("ids.bin",count*4);
        auto vectors=file("vectors.bin",size);
        std::array<unsigned char,16384> block;
        std::uint32_t crc=UINT32_MAX;
        std::unordered_set<int> seen;
        for (int id:ids) {
            require(bool(table.read(reinterpret_cast<char*>(block.data()),4)),"Invalid ID table");
            std::uint32_t value=0;
            for (int i=0;i<4;i++) value|=std::uint32_t(block[i])<<(8*i);
            require(id>0 && seen.insert(id).second && value==std::uint32_t(id),"Duplicate or mismatched ID");
            crc=snapshots::updateCrc(crc,block.data(),4);
        }
        require(~crc==manifest.at("idsCrc32"),"Worker ID checksum mismatch");
        crc=UINT32_MAX;
        for (size_t pos=0;pos<size;pos+=block.size()) {
            const size_t n=std::min(block.size(),size-pos);
            require(bool(vectors.read(reinterpret_cast<char*>(block.data()),n)),"Truncated vector file");
            crc=snapshots::updateCrc(crc,block.data(),n);
        }
        require(~crc==manifest.at("vectorsCrc32"),"Worker data checksum mismatch");
    }
};

struct Stream {
    std::ofstream out;
    std::uint32_t crc=UINT32_MAX;
    explicit Stream(const fs::path& path):out(path,std::ios::binary) {
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    void write(std::uint32_t bits) {
        unsigned char bytes[4];
        for (int i=0;i<4;i++) bytes[i]=static_cast<unsigned char>(bits>>(8*i));
        crc=snapshots::updateCrc(crc,bytes,4);
        out.write(reinterpret_cast<char*>(bytes),4);
    }
};

// Each build gets a fresh directory. Only a validated handle can publish it.
inline void exportRows(Artifact& build, const fs::path& dir, const Data& data) {
    std::vector<const VectorItem*> ordered;
    for (const auto& [id,item]:data.rows) ordered.push_back(item.get());
    std::sort(ordered.begin(),ordered.end(),[](auto a,auto b){ return a->position<b->position; });
    Stream ids(dir/"ids.bin"), vectors(dir/"vectors.bin");
    for (const auto* item:ordered) {
        ids.write(item->id);
        build.ids.push_back(item->id);
        for (float value:item->emb) {
            std::uint32_t bits;
            std::memcpy(&bits,&value,sizeof(bits));
            vectors.write(bits);
        }
    }
    ids.out.close();
    vectors.out.close();
    build.manifest["idsCrc32"]=~ids.crc;
    build.manifest["vectorsCrc32"]=~vectors.crc;
    std::ofstream meta(dir/"manifest.json",std::ios::binary);
    meta<<build.manifest.dump();
    meta.close();
    require(bool(meta),"Cannot save worker manifest");
}
} // namespace collections::workers
