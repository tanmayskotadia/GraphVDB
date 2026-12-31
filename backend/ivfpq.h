#pragma once

// Separate CPU experiment. The IVFFlat build supplies the partition, never query rows.
#include "compact.h"
#include "../third_party/json.hpp"
#include <numeric>

namespace pq {
constexpr int shortlistFactor=5;
inline int defaultGroups(int dims) { return dims%8==0 ? dims/8 : 1; }
using Center = IVFFlat::Center;
using Json = nlohmann::json;

inline void require(bool condition, const char* reason) {
    if (!condition) throw std::invalid_argument(reason);
}

struct Partition {
    const IVFFlat& flat;
    collections::Version source;
    std::string id;
    // Keep an in-flight training job valid if a concurrent write retires the IVF build.
    std::shared_ptr<const collections::Index> owner{};

    template<class Build>
    static Partition from(const Build& build) {
        require(build.state==decltype(build.state)::Ready && build.index && build.index->ivf,
                "Expected a ready IVF-Flat build");
        return {*build.index->ivf,build.source,build.id,build.index};
    }
};

struct Settings {
    size_t groups;
    std::uint32_t seed;
    size_t representatives=256;
    size_t maxIterations=25;
};

inline double squared(const double* x, const double* y, size_t width) {
    double sum=0;
    for (size_t j=0;j<width;++j) {
        const double d=x[j]-y[j];
        sum+=d*d;
    }
    return sum;
}

inline size_t nearest(const double* x, const Center& book, size_t width) {
    size_t best=0;
    double score=std::numeric_limits<double>::infinity();
    for (size_t offset=0;offset<book.size();offset+=width) {
        double d=squared(x,book.data()+offset,width);
        if (d<score) { score=d; best=offset/width; }
    }
    return best;
}

// Each group shares one flattened k-means codebook across all coarse lists.
struct Model {
    static constexpr unsigned format=1;
    std::string id, partitionId;
    collections::Version source;
    Settings settings;
    std::vector<int> trainingIds;
    std::vector<Center> centers, books;

    size_t width() const { return centers.front().size()/settings.groups; }

    static void checkSettings(const Partition& p, const Settings& s) {
        require(p.flat.distanceMetric()=="euclidean","IVF-PQ requires Euclidean distance");
        require(!p.id.empty() && !p.source.instanceId.empty(),"Missing partition identity");
        auto dims=p.flat.summary().centers.front().size();
        require(s.groups && dims && dims%s.groups==0,"Groups must divide the dimension");
        require(s.representatives>=2 && s.representatives<=256,"Expected 2 to 256 representatives");
        require(s.maxIterations>0,"Expected a positive iteration limit");
    }

    void validate(const Partition& p) const {
        checkSettings(p,settings);
        require(!id.empty() && partitionId==p.id && source.instanceId==p.source.instanceId &&
                source.revision==p.source.revision,"Stale IVF-PQ partition");
        require(centers==p.flat.summary().centers,"IVF-PQ centers differ from the partition");
        require(trainingIds==p.flat.summary().trainingIds,"Mismatched training sample");
        require(books.size()==settings.groups,"Wrong codebook count");
        // A residual is the difference between a float32 coordinate and
        // the mean of float32 coordinates. Reject out-of-range persisted
        // values before they can overflow a squared lookup-table entry.
        for (const auto& book:books)
            require(book.size()==settings.representatives*width() &&
                std::all_of(book.begin(),book.end(),[](double x){
                    return std::abs(x) <= 2.0 * std::numeric_limits<float>::max();
                }),
                "Invalid residual codebook");
    }

    static Model fit(const Partition& p, Settings s) {
        checkSettings(p,s);
        const auto& info=p.flat.summary();
        // Use the same training sample as the coarse fit. Exclude held-out queries by construction.
        const size_t n=info.trainingIds.size();
        require(n>=s.representatives,"Too few IVF training rows for the codebook");
        Model m{VectorDB::newInstance(),p.id,p.source,s,info.trainingIds,info.centers,{}};
        const size_t dims=m.centers.front().size(), w=m.width(), k=s.representatives;
        std::unordered_map<int,size_t> slot;
        for (size_t i=0;i<n;++i) slot.emplace(m.trainingIds[i],i);
        std::vector<Center> samples(n);
        for (size_t c=0;c<m.centers.size();++c) {
            for (const auto& row:p.flat.buckets()[c]) {
                auto it=slot.find(row->id);
                if (it==slot.end()) continue;
                auto& residual=samples[it->second];
                residual.resize(dims);
                for (size_t j=0;j<dims;++j) residual[j]=row->emb[j]-m.centers[c][j];
            }
        }
        for (const auto& row:samples) require(row.size()==dims,"Missing training row");

        std::mt19937 rng(s.seed);
        std::vector<size_t> order(n);
        std::iota(order.begin(),order.end(),0);
        for (size_t g=0;g<s.groups;++g) {
            auto sub=[&](size_t i){return samples[i].data()+g*w;};
            auto& book=m.books.emplace_back(k*w);
            std::shuffle(order.begin(),order.end(),rng);
            for (size_t j=0;j<k;++j) std::copy_n(sub(order[j]),w,book.data()+j*w);
            std::vector<size_t> assignment(n,k);
            for (size_t iteration=0;iteration<s.maxIterations;++iteration) {
                Center sums(k*w);
                std::vector<size_t> counts(k);
                bool changed=false;
                for (size_t i=0;i<n;++i) {
                    const size_t code=nearest(sub(i),book,w);
                    changed |= assignment[i]!=code;
                    assignment[i]=code;
                    ++counts[code];
                    for (size_t j=0;j<w;++j) sums[code*w+j]+=sub(i)[j];
                }
                if (!changed) break;
                // Constant coordinate groups can have fewer distinct values than codes.
                // Retain the previous prototype for empty groups.
                for (size_t code=0;code<k;++code) if (counts[code])
                    for (size_t j=0;j<w;++j) book[code*w+j]=sums[code*w+j]/counts[code];
            }
        }
        m.validate(p);
        return m;
    }

    Center decode(size_t list, const std::vector<std::uint8_t>& codes) const {
        require(list<centers.size() && codes.size()==books.size(),"Invalid list or code length");
        auto out=centers[list];
        size_t w=width();
        for (size_t g=0;g<codes.size();++g) {
            require(codes[g]<settings.representatives,"Code outside codebook");
            for (size_t j=0;j<w;++j) out[g*w+j]+=books[g][codes[g]*w+j];
        }
        return out;
    }

    Json save() const {
        return {{"format",format},{"modelId",id},{"partitionId",partitionId},
                {"instanceId",source.instanceId},{"revision",source.revision},
                {"groups",settings.groups},{"seed",settings.seed},{"representatives",settings.representatives},
                {"iterations",settings.maxIterations},{"trainingIds",trainingIds},{"centers",centers},{"books",books}};
    }

    static Model load(const Json& j, const Partition& p, const std::string& expectedId) {
        require(j.at("format")==format && j.at("modelId")==expectedId,"Stale IVF-PQ codebook");
        Model m{expectedId,j.at("partitionId"),{j.at("instanceId"),j.at("revision")},
                {j.at("groups"),j.at("seed"),j.at("representatives"),j.at("iterations")},
                j.at("trainingIds"),j.at("centers"),j.at("books")};
        m.validate(p);
        require(m.save()==j,"Invalid IVF-PQ training identity");
        return m;
    }
};

struct Shortlist {
    std::vector<Neighbor> squaredScores;
    std::vector<int> lists;
    size_t eligible=0, scored=0;
};

struct Result {
    static constexpr bool exact=false;
    Reads io;
    Shortlist candidates;
    std::vector<Neighbor> hits;
};

class IVFPQ {
    struct List {
        std::vector<int> ids;
        std::vector<std::uint8_t> codes;
    };
    Model model;
    std::vector<List> lists;
    size_t count=0;

    // Residuals change with the coarse center, even for the same query.
    void lookup(const std::vector<float>& query, size_t c, Center& table) const {
        const auto w=model.width(), k=model.settings.representatives;
        Center sub(w);
        for (size_t g=0;g<model.books.size();++g) {
            for (size_t j=0;j<w;++j)
                sub[j]=query[g*w+j]-model.centers[c][g*w+j];
            for (size_t code=0;code<k;++code)
                table[g*k+code]=squared(sub.data(),model.books[g].data()+code*w,w);
        }
    }

public:
    IVFPQ(const Partition& p, Model trained):model(std::move(trained)) {
        model.validate(p);
        const size_t w=model.width();
        Center sub(w);
        for (const auto& rows:p.flat.buckets()) {
            const auto& center=model.centers[lists.size()];
            auto& list=lists.emplace_back();
            list.ids.reserve(rows.size());
            list.codes.reserve(rows.size()*model.books.size());
            for (const auto& row:rows) {
                list.ids.push_back(row->id);
                for (size_t g=0;g<model.books.size();++g) {
                    for (size_t j=0;j<w;++j) sub[j]=row->emb[g*w+j]-center[g*w+j];
                    list.codes.push_back(std::uint8_t(nearest(sub.data(),model.books[g],w)));
                }
            }
            count+=rows.size();
        }
    }

    const Model& codebook() const { return model; }
    const std::vector<std::uint8_t>& codes(size_t list) const { return lists.at(list).codes; }
    size_t codeBytes() const { return count*model.books.size(); }

    Shortlist shortlist(const collections::Data& data, const std::vector<float>& query,
                       int nprobe, int budget, int excluded=0,
                       const std::optional<std::string>& category={}) const {
        require(data.instanceId==model.source.instanceId && data.revision==model.source.revision &&
                data.rows.size()==count,"Stale IVF-PQ index");
        require(budget>0,"Shortlist budget must be positive");
        require(!excluded || data.rows.count(excluded),"Unknown excluded ID");
        require(nprobe>=1 && size_t(nprobe)<=lists.size(),"Invalid probe count");
        validateVector(query,model.centers.front().size());
        Eligibility eligible(data.categories,count,category,excluded);
        Shortlist result;
        result.eligible=eligible.count;
        if (!eligible.count) return result;
        auto order=IVFFlat::probeOrder(Center(query.begin(),query.end()),model.centers,nprobe);
        TopK best(int(std::min<size_t>(budget,eligible.count)));
        const size_t groups=model.books.size(), k=model.settings.representatives;
        Center table(groups*k);
        for (int probe=0;probe<nprobe;++probe) {
            int c=order[probe].second;
            result.lists.push_back(c);
            lookup(query,c,table);
            const auto& list=lists[c];
            for (size_t i=0;i<list.ids.size();++i) {
                int id=list.ids[i];
                if (!eligible.contains(id)) continue;
                ++result.scored;
                double score=0;
                for (size_t g=0;g<groups;++g)
                    score+=table[g*k+list.codes[i*groups+g]];
                best.offer({score,id});
            }
        }
        result.squaredScores=best.sorted();
        return result;
    }

    Result knn(const collections::Data& data, const std::vector<float>& query, int k,
               int nprobe, int budget, int excluded=0,
               const std::optional<std::string>& category={},const Originals* disk=nullptr,
               SearchTrace* log=nullptr) const {
        require(k>0 && budget>=k,"Shortlist budget must be at least k");
        Result result;
        result.candidates=shortlist(data,query,nprobe,budget,excluded,category);
        if (log) {
            for (int list:result.candidates.lists)
                if (auto event=log->add("select","Selected for residual scoring")) event->list=list;
            for (const auto& [score,id]:result.candidates.squaredScores)
                if (auto event=log->add("shortlist","Approximate distance before rescoring",id))
                    event->distance=std::sqrt(score);
        }
        if (result.candidates.squaredScores.empty()) return result;
        if (disk) {
            result.hits=disk->rescore(data,query,result.candidates.squaredScores,k,result.io,log);
            return result;
        }
        TopK best(std::min(k,int(result.candidates.squaredScores.size())));
        for (const auto& hit:result.candidates.squaredScores) {
            const auto& row=data.rows.at(hit.second);
            best.offer({euclidean(query,row->emb),row->id},log);
        }
        result.hits=best.sorted();
        return result;
    }
};
} // namespace pq
