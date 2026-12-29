#pragma once

#include "collection_data.h"

namespace collections {

struct VamanaSettings {
    static constexpr int maxDegree=128, maxList=4096, defaultSearchList=64;
    int degree=32, constructionList=64;
    double alpha=1.2;

    void validate() const {
        if (degree<1 || degree>maxDegree) invalid("R","Invalid Vamana degree");
        if (constructionList<1 || constructionList>maxList)
            invalid("constructionList","Invalid Vamana construction list");
        if (!std::isfinite(alpha) || alpha<1) invalid("alpha","Alpha must be finite and at least one");
    }
};

// The graph owns only directed stable-ID links. The collection pins the same
// original vectors throughout construction and each search.
class Vamana {
public:
    using Links=std::map<int,std::vector<int>>;
    struct Pass {
        double alpha;
        size_t edges=0, maxDegree=0, reached=0, reversePrunes=0;
    };
    struct Walk {
        std::vector<int> visited;
        size_t scored=0, edges=0;
        const char* stop="No eligible vectors";
    };

    static std::vector<int> prune(const Data& data, int origin, const std::vector<int>& existing,
                                  const std::vector<int>& candidates, int degree, double alpha) {
        std::unordered_set<int> seen{origin};
        std::vector<Neighbor> pool;
        const auto& point=data.rows.at(origin)->emb;
        for (const auto* ids:{&existing,&candidates})
            for (int id:*ids)
                if (seen.insert(id).second) pool.emplace_back(euclidean(point,data.rows.at(id)->emb),id);
        std::sort(pool.begin(),pool.end());
        std::vector<int> selected;
        for (auto [distance,id]:pool) {
            if (int(selected.size())==degree) break;
            // Equivalent to removing occluded candidates after each selection.
            const auto& x=data.rows.at(id)->emb;
            if (std::none_of(selected.begin(),selected.end(),[&](int neighbor) {
                return alpha*euclidean(x,data.rows.at(neighbor)->emb)<=distance;
            })) selected.push_back(id);
        }
        return selected;
    }

    // Retain the closest L discovered nodes, including expanded ones. Pending
    // contains only the unexpanded subset. A dropped node can never improve
    // against the tightening cutoff, even if another edge reaches it later.
    static Walk explore(const Data& data, const Links& graph, int entry,
                        const std::vector<float>& query, int breadth,
                        TopK* best=nullptr, const Eligibility* eligible=nullptr, SearchTrace* log=nullptr) {
        Walk walk;
        if (!entry) {
            if (log) log->add("stop",walk.stop);
            return walk;
        }
        std::set<Neighbor> closest, pending;
        std::unordered_set<int> seen;
        auto discover=[&](int id,int from) {
            if (!seen.insert(id).second) {
                if (log) if (auto e=log->add("edge","Already discovered",from)) e->child=id;
                return;
            }
            Neighbor candidate{euclidean(query,data.rows.at(id)->emb),id};
            const bool accept=int(closest.size())<breadth || candidate<*closest.rbegin();
            const bool allowed=!eligible || eligible->contains(id);
            if (log) {
                auto e=log->add(from?"edge":"entry",!from?"Start at the entry node":
                                accept?"Admit to search list":"Outside search list",from?from:id);
                if (e) {
                    if (from) e->child=id;
                    e->distance=candidate.first;
                    e->breadth=breadth;
                    e->eligible=allowed;
                    if (int(closest.size())==breadth) e->threshold=closest.rbegin()->first;
                }
            }
            if (allowed && best) best->offer(candidate,log);
            if (!accept) return;
            if (int(closest.size())==breadth) {
                pending.erase(*closest.rbegin());
                closest.erase(std::prev(closest.end()));
            }
            closest.insert(candidate);
            pending.insert(candidate);
        };
        discover(entry,0);
        while (!pending.empty()) {
            auto [distance,id]=*pending.begin();
            pending.erase(pending.begin());
            walk.visited.push_back(id);
            if (log) if (auto e=log->add("expand","Closest unexpanded node",id)) e->distance=distance;
            for (int next:graph.at(id)) {
                ++walk.edges;
                discover(next,id);
            }
        }
        walk.scored=seen.size();
        walk.stop=walk.visited.size()==data.rows.size() ? "All nodes expanded" : "Search list exhausted";
        if (log) log->add("stop",walk.stop);
        return walk;
    }

private:
    Links links;
    std::vector<Pass> diagnostics;
    int entry=0, limit=0, width=0;

    void validate(const Data& data, Pass& pass, std::uint32_t seed) const {
        for (const auto& [id,out]:links) {
            std::unordered_set<int> unique{id};
            if (int(out.size())>limit) throw std::logic_error("Vamana degree exceeded");
            for (int target:out)
                if (!data.rows.count(target) || !unique.insert(target).second)
                    throw std::logic_error("Invalid Vamana edge");
            pass.maxDegree=std::max(pass.maxDegree,out.size());
            pass.edges+=out.size();
        }
        std::vector<int> stack{entry};
        std::unordered_set<int> reached{entry};
        while (!stack.empty()) {
            int id=stack.back();
            stack.pop_back();
            for (int target:links.at(id))
                if (reached.insert(target).second) stack.push_back(target);
        }
        pass.reached=reached.size();
        if (pass.reached!=data.rows.size()) {
            std::string message="Vamana seed "+std::to_string(seed)+", pass "+
                std::to_string(diagnostics.size()+1)+", unreachable IDs";
            for (const auto& row:data.rows)
                if (!reached.count(row.first)) message+=" "+std::to_string(row.first);
            throw std::runtime_error(message);
        }
    }

public:
    const VamanaSettings config;
    const std::uint32_t trainingSeed;
    Vamana(const Data& data, VamanaSettings settings, std::uint32_t seed)
        :config(settings),trainingSeed(seed) {
        settings.validate();
        if (data.rows.empty()) return;
        const size_t n=data.rows.size();
        limit=int(std::min<size_t>(settings.degree,n-1));
        width=int(std::min<size_t>(settings.constructionList,n));
        std::vector<Score> centroid(data.rows.begin()->second->emb.size());
        std::vector<int> ids;
        for (const auto& [id,row]:data.rows) {
            ids.push_back(id);
            for (size_t j=0;j<centroid.size();++j) centroid[j]+=row->emb[j];
        }
        for (auto& x:centroid) x/=n;
        Neighbor nearest{std::numeric_limits<Score>::infinity(),0};
        std::mt19937 rng(seed);
        for (int id:ids) {
            const auto& point=data.rows.at(id)->emb;
            Score squared=0;
            for (size_t j=0;j<centroid.size();++j) {
                Score delta=point[j]-centroid[j];
                squared+=delta*delta;
            }
            nearest=std::min(nearest,Neighbor{squared,id});
            auto& out=links[id];
            std::unordered_set<int> chosen{id};
            std::uniform_int_distribution<size_t> pick(0,n-1);
            while (int(out.size())<limit) {
                int next=ids[pick(rng)];
                if (chosen.insert(next).second) out.push_back(next);
            }
        }
        entry=nearest.second;
        for (double alpha:{1.,settings.alpha}) {
            Pass pass{alpha};
            std::shuffle(ids.begin(),ids.end(),rng);
            for (int id:ids) {
                auto walk=explore(data,links,entry,data.rows.at(id)->emb,width);
                auto& out=links.at(id);
                out=prune(data,id,out,walk.visited,limit,alpha);
                for (int target:out) {
                    auto& back=links.at(target);
                    if (std::find(back.begin(),back.end(),id)!=back.end()) continue;
                    if (int(back.size())<limit) back.push_back(id);
                    else {
                        back=prune(data,target,back,{id},limit,alpha);
                        ++pass.reversePrunes;
                    }
                }
            }
            validate(data,pass,seed);
            diagnostics.push_back(pass);
        }
    }

    const Links& edges() const { return links; }
    const std::vector<Pass>& passes() const { return diagnostics; }
    int entryId() const { return entry; }
    int degree() const { return limit; }
    int constructionList() const { return width; }
};
} // namespace collections
