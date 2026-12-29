#pragma once

#include "../httplib.h"
#include "export.h"
#include <charconv>

namespace collections::workers {
using Clock = std::chrono::steady_clock;
inline long long elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
}

inline int positive(const std::string& value,int maximum) {
    int n=0;
    auto end=value.data()+value.size();
    auto result=std::from_chars(value.data(),end,n);
    return result.ec==std::errc{} && result.ptr==end && n>0 && n<=maximum ? n : 0;
}

struct Answer {
    Ranking ranking;
    Json details;
};

// One process, one active handle, no waiting searches. Status and cancellation
// can still inspect the in-flight build without blocking a collection writer.
class LocalEngine {
    const int port, timeout;
    const fs::path root;
    // lane serializes worker I/O. Busy status readers only hold state, so
    // every change to saved or active also takes state.
    std::mutex lane, state;
    std::map<std::string,std::shared_ptr<Artifact>> saved;
    std::string process, active, lastError;
    Json caps=Json::object(), pending, lastStatus;
    bool online=false, cancelled=false;
    std::shared_ptr<httplib::Client> building;

    std::unique_lock<std::mutex> acquire() {
        std::unique_lock<std::mutex> guard(lane,std::try_to_lock);
        if (!guard) throw Error(503,"worker_busy","worker","Worker busy. Retry shortly.");
        return guard;
    }

    // Normalize transport, parsing and file failures. Never forward untrusted
    // response bodies or paths. A failed call cannot erase the last export.
    enum class Failure { Disconnect, KeepHandle };
    template<class Fn>
    auto checked(Fn fn, Failure failure=Failure::Disconnect) {
        try { return fn(); }
        catch (const Error& e) {
            lastError=e.code=="worker_error" ? e.what() : "Invalid worker response";
        }
        catch (const fs::filesystem_error&) { lastError="Worker storage unavailable"; }
        catch (const std::ios_base::failure&) { lastError="Worker file I/O failed"; }
        catch (const std::exception&) { lastError="Invalid worker response"; }
        if (failure==Failure::Disconnect) {
            std::lock_guard<std::mutex> lock(state);
            active.clear();
            online=false;
        }
        throw Error(503,"worker_error","worker",lastError);
    }

    Json exchange(const std::string& op, Json request=Json::object()) {
        require(port && timeout,"Worker unavailable. Check local port and timeout.");
        const bool probe=op=="capabilities" || op=="status";
        const int ms=probe ? std::min(timeout,500) : std::min(timeout,caps.at("limits").at("runtimeMs").get<int>());
        auto budget=std::chrono::milliseconds(ms);
        auto client=std::make_shared<httplib::Client>("127.0.0.1",port);
        client->set_connection_timeout(budget);
        client->set_read_timeout(budget);
        client->set_write_timeout(budget);
        client->set_max_timeout(budget);
        client->set_payload_max_length(256*1024);
        auto id=VectorDB::newInstance();
        request.update({{"v",1},{"op",op},{"engine",name},{"requestId",id}});
        if (!probe) request["process"]=process;
        if (op=="build") {
            std::lock_guard<std::mutex> lock(state);
            require(!cancelled,"Build cancelled");
            building=client;
        }
        auto start=Clock::now();
        auto response=client->Post("/engine",httplib::Headers{{"Expect",""}},request.dump(),"application/json");
        require(Clock::now()-start<budget && response.error()!=httplib::Error::Timeout,"Worker timed out");
        require(response && response->status==200,"Worker unavailable or request rejected");
        auto reply=parse(response->body);
        require(number(reply,"v")==1 && reply.at("op")==op && reply.at("engine")==name &&
                reply.at("requestId")==id && reply.at("status")=="ok","Mismatched worker reply");
        if (!probe)
            require(reply.at("process")==process && reply.at("manifest").dump()==request.at("manifest").dump(),
                    "Worker process or index identity changed");
        return reply;
    }

    void refresh() {
        checked([&] {
            auto reply=exchange(process.empty()?"capabilities":"status");
            auto next=reply.at("capabilities");
            for (auto key:{"label","version","architecture","features","runtime"})
                require(text(next,key).size()<=128);
            // The first protocol supports unfiltered L2 candidate sets only.
            require(next.at("exact").is_boolean() && next.at("device")=="cpu" && next.at("filters")==false &&
                    next.at("scoreKind")=="squared_l2" && next.at("metrics")==Json::array({"euclidean"}) &&
                    next.at("settings").is_object() && next.at("settings").dump().size()<=1024,
                    "Unsupported worker capabilities");
            auto& limits=next.at("limits");
            number(limits,"maxDimension",1,4096);
            number(limits,"maxRows",1,1000000);
            number(limits,"maxCandidates",1,4096);
            number(limits,"runtimeMs",1,60000);
            number(limits,"threads",1,1);
            number(limits,"memoryBytes");
            number(limits,"scratchBytes");
            if (name=="ivfrabitq") {
                require(next.at("exact")==false && next.at("settings").at("implementation")=="IndexIVFRaBitQ" &&
                        next.at("settings").at("rotation")=="RandomRotationMatrix" &&
                        number(next.at("settings"),"bits")==1, "Incompatible Faiss worker");
                number(limits,"maxLists");
                number(limits,"maxSeed");
            }
            number(next,"freeBytes",0,UINT64_MAX);
            auto token=text(reply,"process");
            auto handle=text(reply,"active",true);
            if (token!=process || handle!=active || (!caps.empty() &&
                (next.at("version")!=caps.at("version") || next.at("runtime")!=caps.at("runtime") ||
                 next.at("exact")!=caps.at("exact") || next.at("settings")!=caps.at("settings")))) {
                std::lock_guard<std::mutex> lock(state);
                if (!active.empty()) lastError="Worker handle changed. Reopen a compatible index.";
                active.clear();
            }
            process=token;
            caps=std::move(next);
            online=true;
            return true;
        });
    }

    std::shared_ptr<Artifact> find(const Collection& c,const Data& data,const std::string& id,
                                   bool closing=false) {
        auto it=saved.find(c.id);
        if (it==saved.end() || it->second->id()!=id ||
            (!it->second->matches(data) && !(closing && id==active &&
              it->second->manifest.at("instanceId")==data.instanceId)))
            throw Error(409,"stale_build","buildId","Unknown or stale worker build. Build a new index.");
        return it->second;
    }

    static void storage(Json& row, const Artifact& a) {
        row["indexBytes"]=a.bytes();
        if (a.artifact.is_null()) return;
        row["artifact"]=a.artifact;
        row["nlist"]=a.manifest.at("nlist");
        row["originalBytes"]=a.ids.size()*4*a.manifest.at("dimension").get<size_t>();
        if (a.reloadUs>=0) row["reloadUs"]=a.reloadUs;
    }

    Json describe(const Artifact& a,const Data& data) const {
        Json row=a.manifest;
        row["type"]=name;
        row["state"]=!a.matches(data)?"Stale":active==a.id()?"Ready":"Closed";
        row["loaded"]=active==a.id() && a.manifest.at("instanceId")==data.instanceId;
        row["buildUs"]=a.buildUs;
        storage(row,a);
        return row;
    }

    size_t checkSize(size_t count, size_t dimension) const {
        const auto& limits=caps.at("limits");
        if (!count || count>number(limits,"maxRows") || dimension>number(limits,"maxDimension"))
            invalid("dimension","Worker requires a nonempty collection within its row and dimension limits");
        const auto bytes=4*count*(dimension+1)+16384;
        if (bytes>number(limits,"scratchBytes") || bytes>number(limits,"memoryBytes"))
            invalid("dimension","Export exceeds the worker budget");
        return bytes;
    }

    Json build(Collection& c,const Data& data,const Json& j) {
        fields(j,{"type","op","instanceId","revision","metric","seed","nlist"});
        if (name!="ivfrabitq" && j.contains("nlist")) invalid("nlist","Only IVF supports nlist");
        auto metric=text(j,"metric");
        auto seed=j.contains("seed") ? number(j,"seed",0,UINT32_MAX) : HnswSettings{}.seed;
        if (metric!="euclidean") invalid("metric","Worker requires Euclidean distance");
        refresh();
        const auto count=data.rows.size();
        const auto bytes=checkSize(count,c.dimension);
        auto start=Clock::now();
        auto a=std::make_shared<Artifact>();
        auto id=VectorDB::newInstance();
        a->manifest={{"v",1},{"collectionId",c.id},{"instanceId",data.instanceId},{"revision",data.revision},
                     {"buildId",id},{"indexType",name},{"metric",metric},{"dimension",c.dimension},
                     {"count",count},{"layout","float32-le"},{"idMapping","uint32-le"},
                     {"normalization","none-v1"},{"seed",seed},{"settings",caps.at("settings")},
                     {"version",caps.at("version")},{"runtime",caps.at("runtime")}};
        if (name=="ivfrabitq") {
            const auto& limits=caps.at("limits");
            if (seed>number(limits,"maxSeed")) invalid("seed","Seed exceeds worker limit");
            a->manifest["nlist"]=number(j,"nlist",1,std::min<uint64_t>(count,number(limits,"maxLists")));
        }
        auto dir=root/id;
        {
            std::lock_guard<std::mutex> lock(state);
            pending=a->manifest;
            cancelled=false;
        }
        bool created=false;
        try {
            checked([&] {
                fs::create_directories(root);
                require(fs::space(root).available>=bytes && number(caps,"freeBytes",0,UINT64_MAX)>=bytes,
                        "Insufficient worker disk space");
                created=fs::create_directory(dir);
                require(created,"Worker build directory already exists");
                exportRows(*a,dir,data);
                a->validate(dir);
                return true;
            },Failure::KeepHandle);
            c.snapshot(&data);
            checked([&] {
                auto reply=exchange("build",{{"manifest",a->manifest}});
                if (name=="ivfrabitq") {
                    const auto& info=reply.at("artifact");
                    fields(info,{"digest","rotationHash","partitionHash","serializedBytes","signBytes",
                                 "auxiliaryBytes","idBytes","queryBits"});
                    for (auto key:{"digest","rotationHash","partitionHash"})
                        require(std::regex_match(text(info,key),std::regex("[0-9a-f]{64}")));
                    auto file=dir/"index.faiss";
                    const auto size=number(info,"serializedBytes",1,number(caps.at("limits"),"scratchBytes"));
                    require(fs::is_regular_file(fs::symlink_status(file)) && fs::file_size(file)==size &&
                            number(info,"signBytes")==count*((c.dimension+7)/8) &&
                            number(info,"idBytes")==count*sizeof(int64_t) &&
                            number(info,"auxiliaryBytes")+number(info,"signBytes")+number(info,"idBytes")<=size);
                    number(info,"queryBits",0,8);
                    a->artifact=info;
                }
                a->validate(dir);
                return true;
            },Failure::KeepHandle);
            a->buildUs=elapsed(start);
            c.publishIfCurrent(data,[&] {
                std::lock_guard<std::mutex> lock(state);
                if (cancelled) throw Error(409,"cancelled","buildId","Worker build cancelled");
                saved[c.id]=a;
                active=id;
                lastError.clear();
                pending=nullptr;
                building.reset();
            });
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(state);
                // A cancellation during export never reached the worker. Only
                // an attempted dispatch can have replaced the previous handle.
                if (building) active.clear();
                pending=nullptr;
                building.reset();
            }
            std::error_code ignored;
            if (created) fs::remove_all(dir,ignored);
            if (cancelled) throw Error(409,"cancelled","buildId","Worker build cancelled");
            throw;
        }
        return describe(*a,data);
    }

public:
    const std::string name;
    const bool configured;
    LocalEngine(const std::string& engine,const std::string& endpoint,const std::string& ms,fs::path path)
        :port(positive(endpoint,65535)),timeout(positive(ms,60000)),root(std::move(path)),
         name(engine=="fixture" || engine=="ivfrabitq" || std::regex_match(engine,std::regex("cpu-[a-z0-9-]{1,32}")) ? engine : ""),
         configured(!endpoint.empty() && !name.empty()) {}

    bool handles(const std::string& algorithm) const { return !name.empty() && algorithm==name; }

    Json status(const Collection* c=nullptr,const Data* data=nullptr,Json* indexes=nullptr) {
        Json result={{"engine",name},{"label",name},{"state","Unavailable"},{"timeoutMs",timeout},
                     {"configured",configured},{"lastError","No local worker configured"}};
        if (!configured) return result;
        if (name=="ivfrabitq") {
            result["ivf"]=true;
            result["shortlistFactor"]=pq::shortlistFactor;
        }
        std::unique_lock<std::mutex> guard(lane,std::try_to_lock);
        if (!guard) {
            std::lock_guard<std::mutex> lock(state);
            if (indexes && saved.count(c->id)) indexes->push_back(describe(*saved.at(c->id),*data));
            if (indexes && pending.is_object() && pending.at("instanceId")==data->instanceId) {
                auto row=pending;
                row.update({{"type",name},{"state",row.at("revision")==data->revision?"Building":"Stale"}});
                indexes->push_back(row);
            }
            if (lastStatus.is_object()) result=lastStatus;
            result.update({{"state","Busy"},{"lastError","Worker busy. Retry shortly."}});
            return result;
        }
        try { refresh(); } catch (const Error&) {}
        if (indexes && saved.count(c->id)) indexes->push_back(describe(*saved.at(c->id),*data));
        for (auto key:{"label","version","device","runtime","architecture","features","settings",
                       "metrics","filters","limits","scoreKind","freeBytes","exact"})
            if (caps.contains(key)) result[key]=caps.at(key);
        result["state"]=online?"Available":"Unavailable";
        result["lastError"]=lastError;
        if (online && c) {
            try {
                auto bytes=checkSize(data->rows.size(),c->dimension);
                if (bytes>number(caps,"freeBytes",0,UINT64_MAX))
                    result["buildRestriction"]="Insufficient worker disk space";
            } catch (const Error& e) { result["restriction"]=e.what(); }
        }
        std::lock_guard<std::mutex> lock(state);
        lastStatus=result;
        lastStatus.erase("restriction");
        lastStatus.erase("buildRestriction");
        return result;
    }

    Json index(Collection& c,const Version& expected,const Json& j) {
        auto data=c.snapshot(&expected);
        auto op=j.contains("op")?text(j,"op"):"build";
        if (op=="build") {
            auto guard=acquire();
            return build(c,*data,j);
        }
        fields(j,{"type","op","instanceId","revision","buildId"});
        auto id=text(j,"buildId");
        if (op=="cancel") {
            std::lock_guard<std::mutex> lock(state);
            if (!pending.is_object() || pending.at("buildId")!=id || pending.at("instanceId")!=expected.instanceId)
                throw Error(409,"build_unavailable","buildId","No matching pending build");
            cancelled=true;
            if (building) building->stop();
            return {{"state","Cancelled"},{"buildId",id}};
        }
        if (op!="open" && op!="close") invalid("op","Unknown worker operation");
        auto guard=acquire();
        auto a=find(c,*data,id,op=="close");
        if (op=="close" && id!=active) throw Error(409,"build_unavailable","buildId","Worker index is closed");
        auto start=Clock::now();
        if (op=="open") {
            refresh();
            checkSize(data->rows.size(),c.dimension);
            checked([&] {
                for (auto key:{"version","runtime","settings"})
                    require(a->manifest.at(key)==caps.at(key),"Incompatible worker version or settings");
                a->validate(root/id);
                return true;
            },Failure::KeepHandle);
            c.snapshot(&expected);
        }
        checked([&]{
            Json request={{"manifest",a->manifest}};
            if (op=="open" && !a->artifact.is_null()) request["artifact"]=a->artifact;
            auto reply=exchange(op,request);
            if (request.contains("artifact"))
                require(reply.at("artifact")==a->artifact,"Worker artifact changed");
            return true;
        });
        {
            std::lock_guard<std::mutex> lock(state);
            active.clear();
        }
        c.publishIfCurrent(expected,[&]{
            std::lock_guard<std::mutex> lock(state);
            if (op=="open") {
                active=id;
                a->reloadUs=elapsed(start);
            }
        });
        lastError.clear();
        return describe(*a,*data);
    }

    Answer search(const Collection& c,const Read& read,const Method& method,int candidates,
                  const Ranking& reference) {
        if (read.filter() || read.excludeId()) invalid("filter","Worker does not support filters or exclusions");
        if (read.metric!="euclidean") invalid("metric","Worker requires Euclidean distance");
        if (!configured) throw Error(503,"worker_error","worker","No local worker configured");
        if (method.buildId.empty()) invalid("buildId","Select a worker build explicitly");
        auto guard=acquire();
        auto a=find(c,read.data(),method.buildId);
        if (active!=a->id()) throw Error(409,"build_unavailable","buildId","Reopen the worker index first.");
        checkSize(a->ids.size(),read.vector().size());
        const bool ivf=name=="ivfrabitq";
        if (ivf && (method.nprobe<1 || method.nprobe>a->manifest.at("nlist").get<int>()))
            invalid("nprobe","nprobe must be between 1 and nlist");
        if (!candidates) candidates=ivf ? std::min<int>(read.k*pq::shortlistFactor,
            number(caps.at("limits"),"maxCandidates")) : read.k;
        if (candidates<read.k || size_t(candidates)>number(caps.at("limits"),"maxCandidates"))
            invalid("candidateCount","Worker candidate count must cover k and fit the advertised limit");
        c.snapshot(&read.data());
        auto start=Clock::now();
        auto answer=checked([&] {
            Json request={{"manifest",a->manifest},{"vector",read.vector()},
                          {"k",read.k},{"candidateCount",candidates}};
            if (name=="fixture") request["scoreBits"]=std::numeric_limits<Score>::digits;
            if (ivf) request["nprobe"]=method.nprobe;
            auto reply=exchange("search",std::move(request));
            auto roundTrip=elapsed(start);
            fields(reply,{"v","op","engine","process","requestId","manifest","status",
                          "scoreKind","rows","scores","backendUs","nprobe"});
            require(ivf ? number(reply,"nprobe")==size_t(method.nprobe) : !reply.contains("nprobe"));
            const auto& rows=reply.at("rows");
            const auto& scores=reply.at("scores");
            auto backend=number(reply,"backendUs",0,roundTrip);
            const auto limit=std::min(size_t(candidates),a->ids.size());
            const bool partial=ivf && method.nprobe<a->manifest.at("nlist").get<int>();
            require(reply.at("scoreKind")==caps.at("scoreKind") && rows.is_array() && scores.is_array() &&
                    rows.size()==scores.size() && (partial ? rows.size()<=limit : rows.size()==limit));
            Answer out;
            std::unordered_set<int> seen;
            std::vector<int> order;
            auto distance=distanceFor(read.metric);
            auto& result=out.ranking;
            for (size_t i=0;i<rows.size();++i) {
                require(rows[i].is_number_unsigned() && rows[i].get<uint64_t>()<a->ids.size() &&
                        scores[i].is_number() && std::isfinite(scores[i].get<double>()) && scores[i]>=0);
                int id=a->ids.at(rows[i].get<size_t>());
                require(seen.insert(id).second && read.data().rows.count(id),"Unknown or duplicate worker result");
                const auto& original=read.data().rows.at(id)->emb;
                require(original.size()==read.vector().size());
                auto value=distance(read.vector(),original);
                require(std::isfinite(value));
                result.hits.emplace_back(value,id);
                order.push_back(id);
            }
            std::sort(result.hits.begin(),result.hits.end());
            if (result.hits.size()>size_t(read.k)) result.hits.resize(read.k);
            result.us=elapsed(start);
            const bool exact=caps.at("exact")==true || order.size()==a->ids.size();
            require(!exact || result.hits==reference.hits,"Worker disagrees with the exact reference");
            result.buildId=a->id();
            out.details={{"collectionId",c.id},{"exact",exact},
                         {"version",a->manifest.at("version")},{"settings",a->manifest.at("settings")},
                         {"seed",a->manifest.at("seed")},{"buildUs",a->buildUs},
                         {"candidateCount",candidates},{"rawIds",order},{"rawScores",scores},
                         {"scoreKind",reply.at("scoreKind")},{"rescored",order.size()},
                         {"backendUs",backend},{"roundTripUs",roundTrip},{"overheadUs",result.us-backend}};
            storage(out.details,*a);
            if (ivf) {
                out.details["nprobe"]=method.nprobe;
                size_t covered=0;
                for (auto hit:reference.hits) covered+=seen.count(hit.second);
                out.details["candidateRecall"]=reference.hits.empty() ? Json(nullptr) :
                    Json(double(covered)/reference.hits.size());
            }
            return out;
        });
        c.snapshot(&read.data());
        return answer;
    }
};
} // namespace collections::workers
