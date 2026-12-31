#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <mutex>
#include <list>
#include <map>
#include <set>
#include <memory>
#include <limits>
#include <numeric>
#include <iostream>
#include <unordered_set>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// =====================================================================
//  DATA TYPES
// =====================================================================

struct VectorItem {
    int id;
    std::string metadata;
    std::string category;
    std::vector<float> emb;
    std::uint64_t position = 0;
};

using Record = std::shared_ptr<const VectorItem>;
using CategoryIndex = std::map<std::string,std::set<int>>;

inline void removeMembership(CategoryIndex& index, const VectorItem& row) {
    auto it=index.find(row.category);
    it->second.erase(row.id);
    if (it->second.empty()) index.erase(it);
}

// A view into the same snapshot as the vectors. An empty category string
// is an ordinary key, distinct from an omitted filter.
struct Eligibility {
    const std::set<int>* members = nullptr;
    int excluded;
    size_t count;

    explicit Eligibility(const std::set<int>& ids) : members(&ids), excluded(0), count(ids.size()) {}

    Eligibility(const CategoryIndex& index, size_t total, const std::optional<std::string>& category,
                int exclude) : excluded(exclude), count(total) {
        if (category) {
            static const std::set<int> empty;
            const auto it=index.find(*category);
            members=it==index.end() ? &empty : &it->second;
            count=members->size();
        }
        if (count && excluded && (!members || members->count(excluded))) --count;
    }
    bool contains(int id) const { return id!=excluded && (!members || members->count(id)); }
};

using Score = long double;
using DistFn = Score (*)(const std::vector<float>&, const std::vector<float>&);
using Neighbor = std::pair<Score, int>; // Distance, then stable ID.

inline void validateVector(const std::vector<float>& v, size_t dims) {
    if (v.empty() || v.size() != dims ||
        !std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Expected " + std::to_string(dims) + " finite coordinates");
}

// Keep float32 storage. Accumulate and rank without rounding to display precision.
inline Score euclidean(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("Dimension mismatch");
    Score sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const Score d = Score(a[i]) - b[i];
        sum += d*d;
    }
    if (!std::isfinite(sum)) throw std::invalid_argument("Nonfinite coordinate");
    return std::sqrt(sum);
}

// Every finite float is an integer times a power of two. Remove the common
// odd divisor of the significands so that positive multiples differ at most
// by a binary exponent. Unlike division by the largest coordinate, this
// scaling is exact and cannot perturb a tie between different directions.
inline Score cosineScale(const std::vector<float>& v) {
    unsigned divisor = 0;
    for (float x : v) {
        if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite coordinate");
        if (!x) continue;
        int exponent;
        const unsigned significand = unsigned(std::ldexp(std::frexp(std::abs(x), &exponent),
                                                        std::numeric_limits<float>::digits));
        const unsigned odd = significand / (significand & -significand);
        divisor = std::gcd(divisor, odd);
        if (divisor == 1) break;
    }
    if (!divisor) throw std::invalid_argument("Cosine requires nonzero vectors");
    return divisor;
}

inline Score cosineDistance(const std::vector<float>& a, const std::vector<float>& b, bool legacy) {
    if (a.size() != b.size()) throw std::invalid_argument("Dimension mismatch");
    // Canonicalize positive multiples for collections so roundoff in the
    // norm products cannot split a distance tie. Preserve legacy arithmetic.
    const Score sa = legacy ? 1 : cosineScale(a);
    const Score sb = legacy ? 1 : cosineScale(b);
    Score dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const Score x = a[i]/sa, y = b[i]/sb;
        dot += x*y;
        na += x*x;
        nb += y*y;
    }
    if (!std::isfinite(na) || !std::isfinite(nb)) throw std::invalid_argument("Nonfinite coordinate");
    if (legacy && (na < 1e-9 || nb < 1e-9)) return 1;
    if (na == 0 || nb == 0) throw std::invalid_argument("Cosine requires nonzero vectors");
    // Divide before the square root so equivalent angles keep the same score.
    const Score squared = std::min(1.L, (dot * dot) / (na * nb));
    // 1 - cos(theta) loses the entire angle for nearly parallel directions.
    // Half the squared chord length is equivalent and keeps exact matches
    // ahead of nearby points. Scale positive multiples identically here too.
    if (dot > 0 && 1 - squared < std::sqrt(std::numeric_limits<Score>::epsilon())) {
        if (legacy) return cosineDistance(a, b, false);
        const Score normA = std::sqrt(na), normB = std::sqrt(nb);
        Score chord = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const Score delta = (a[i]/sa)/normA - (b[i]/sb)/normB;
            chord += delta*delta;
        }
        return chord/2;
    }
    return 1 - std::copysign(std::sqrt(squared), dot);
}

inline Score cosine(const std::vector<float>& a, const std::vector<float>& b) {
    return cosineDistance(a, b, true);
}

inline Score collectionCosine(const std::vector<float>& a, const std::vector<float>& b) {
    return cosineDistance(a, b, false);
}

inline Score manhattan(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("Dimension mismatch");
    Score sum = 0;
    for (size_t i = 0; i < a.size(); ++i) sum += std::abs(Score(a[i]) - b[i]);
    if (!std::isfinite(sum)) throw std::invalid_argument("Nonfinite coordinate");
    return sum;
}

inline DistFn getDistFn(const std::string& m) {
    if (m == "cosine") return cosine;
    if (m == "manhattan") return manhattan;
    if (m == "euclidean") return euclidean;
    throw std::invalid_argument("Unsupported metric");
}

// Request-local decision deltas. No copies of vectors, heaps or adjacency lists.
struct SearchTrace {
    static constexpr int maxEvents = 1024;
    struct Event {
        const char *type, *reason;
        int id = 0, list = -1, layer = -1, axis = -1, displaced = 0, child = 0, rank = 0;
        const char* side = nullptr;
        std::optional<bool> eligible;
        int breadth = 0;
        std::optional<Score> distance, bound, threshold;
        Event(const char* type, const char* reason, int id) : type(type), reason(reason), id(id) {}
    };
    int limit;
    bool truncated = false;
    std::vector<Event> events;

    explicit SearchTrace(int cap) : limit(cap) {
        if (cap < 1 || cap > maxEvents) throw std::invalid_argument("Invalid trace limit");
    }
    Event* add(const char* type, const char* reason, int id = 0) {
        if (int(events.size()) >= limit) {
            truncated = true;
            return nullptr;
        }
        return &events.emplace_back(type,reason,id);
    }
};

// The largest (distance, ID) pair is the first one to replace.
class TopK {
    std::vector<Neighbor> heap;
    size_t limit;
public:
    explicit TopK(int k) : limit(k) {
        if (k < 1) throw std::invalid_argument("k must be positive");
        heap.reserve(limit);
    }

    bool full() const { return heap.size() == limit; }
    Score worstDistance() const { return heap.front().first; }

    void offer(Neighbor candidate, SearchTrace* log = nullptr, int list = -1) {
        if (log) {
            const bool replace = full() && candidate < heap.front();
            if (auto e = log->add(!full() ? "retain" : replace ? "replace" : "reject",
                    !full() ? "Room in top k" : replace ? "Better distance or tie ID" :
                    "Outside top k", candidate.second)) {
                e->distance = candidate.first;
                e->list = list;
                if (full()) e->threshold = worstDistance();
                if (replace) e->displaced = heap.front().second;
                if (!full() || replace)
                    e->rank = 1 + int(std::count_if(heap.begin(),heap.end(),
                        [&](const Neighbor& hit) { return hit < candidate; }));
            }
        }
        if (full()) {
            if (candidate >= heap.front()) return;
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = candidate;
        } else heap.push_back(candidate);
        std::push_heap(heap.begin(), heap.end());
    }

    std::vector<Neighbor> sorted() {
        std::sort_heap(heap.begin(), heap.end());
        return std::move(heap);
    }
};

// =====================================================================
//  BRUTE FORCE
// =====================================================================

class BruteForce {
    std::vector<Record> items;
public:
    template<class Rows>
    static std::vector<Neighbor> scan(const Rows& rows, const Eligibility& eligible,
            const std::vector<float>& q, int k, DistFn dist, SearchTrace* log=nullptr) {
        TopK best(k);
        auto score=[&](const Record& row) {
            if (row->id!=eligible.excluded) best.offer({dist(q,row->emb),row->id},log);
        };
        if (eligible.members) {
            for (int id:*eligible.members) score(rows.at(id));
        } else {
            for (const auto& entry:rows) score(entry.second);
        }
        if (log) log->add("stop","All eligible vectors scored");
        return best.sorted();
    }
    void insert(const VectorItem& v) { insert(std::make_shared<const VectorItem>(v)); }
    void insert(const Record& v) {
        validateVector(v->emb, items.empty() ? v->emb.size() : items.front()->emb.size());
        items.push_back(v);
    }

    std::vector<Neighbor> knn(const std::vector<float>& q, int k, DistFn dist,
                              int excluded = 0, SearchTrace* log = nullptr) const {
        validateVector(q, items.empty() ? q.size() : items.front()->emb.size());
        TopK best(k);
        for (const auto& v : items)
            if (v->id != excluded) best.offer({dist(q, v->emb), v->id}, log);
        if (log) log->add("stop","All eligible vectors scored");
        return best.sorted();
    }

    void remove(int id) {
        items.erase(std::remove_if(items.begin(), items.end(),
            [id](const Record& v){ return v->id == id; }), items.end());
    }
};

// =====================================================================
//  KD-TREE
// =====================================================================

struct KDNode {
    Record item;
    KDNode* left  = nullptr;
    KDNode* right = nullptr;
    explicit KDNode(const Record& v) : item(v) {}
};

class KDTree {
    KDNode* root = nullptr;
    int dims;

    void destroy(KDNode* n) {
        if (!n) return;
        destroy(n->left);
        destroy(n->right);
        delete n;
    }

    // Bound recursion even when local inserts arrive sorted or all coincide.
    static constexpr int maxDepth = 96;
    static void collect(KDNode* n, std::vector<Record>& rows) {
        if (!n) return;
        rows.push_back(n->item);
        collect(n->left, rows);
        collect(n->right, rows);
    }

    template<bool count>
    void visit(const KDNode* n, const std::vector<float>& q, int depth,
               DistFn dist, int excluded, TopK& best, const std::optional<std::string>& category,
               size_t* evaluations, SearchTrace* log) const {
        if (!n) return;
        if (n->item->id != excluded && (!category || n->item->category == *category)) {
            if constexpr (count) ++*evaluations;
            best.offer({dist(q, n->item->emb), n->item->id},log);
        }

        // Excluded nodes still partition the search space.
        const int axis = depth % dims;
        const Score gap = Score(q[axis]) - n->item->emb[axis];
        const auto nearChild = gap < 0 ? n->left : n->right;
        const auto farChild = gap < 0 ? n->right : n->left;
        if (log) {
            if (auto e = log->add("split",nearChild ? "Visit near side" : "Near side empty",n->item->id)) {
                e->axis = axis;
                e->side = gap < 0 ? "left" : "right";
                if (nearChild) e->child = nearChild->item->id;
            }
        }
        visit<count>(nearChild, q, depth+1, dist, excluded, best, category, evaluations, log);

        // A split gap cannot bound cosine distance. At equality a smaller ID can win.
        if (!farChild) return;
        const bool explore = fullTraversal(dist) || !best.full() || std::abs(gap) <= best.worstDistance();
        if (log) {
            const char* why = fullTraversal(dist) ? "No axis bound for cosine" :
                !best.full() ? "Top k incomplete" : explore ? "Bound can improve or tie" : "Bound exceeds threshold";
            if (auto e = log->add(explore ? "visit" : "prune",why,n->item->id)) {
                e->axis = axis;
                e->side = gap < 0 ? "right" : "left";
                e->child = farChild->item->id;
                if (!fullTraversal(dist)) e->bound = std::abs(gap);
                if (best.full()) e->threshold = best.worstDistance();
            }
        }
        if (explore) visit<count>(farChild, q, depth+1, dist, excluded, best, category, evaluations, log);
    }

public:
    explicit KDTree(int d) : dims(d) {
        if (d < 1) throw std::invalid_argument("Dimensions must be positive");
    }
    ~KDTree() { destroy(root); }
    KDTree(const KDTree&) = delete;
    KDTree& operator=(const KDTree&) = delete;

    static bool fullTraversal(DistFn dist) {
        return dist != euclidean && dist != manhattan;
    }

    void insert(const VectorItem& v) { insert(std::make_shared<const VectorItem>(v)); }
    void insert(const Record& v) {
        validateVector(v->emb, dims);
        KDNode** link = &root;
        for (int depth = 0; *link; ++depth) {
            if (depth == maxDepth) {
                std::vector<Record> rows{v};
                collect(root, rows);
                rebuild(rows);
                return;
            }
            auto node = *link;
            int axis = depth % dims;
            link = v->emb[axis] < node->item->emb[axis] ? &node->left : &node->right;
        }
        *link = new KDNode(v);
    }

    std::vector<Neighbor> knn(const std::vector<float>& q, int k, DistFn dist,
                              int excluded = 0, const std::optional<std::string>& category = {},
                              size_t* evaluations = nullptr, SearchTrace* log = nullptr) const {
        validateVector(q, dims);
        TopK best(k);
        if (evaluations) {
            *evaluations = 0;
            visit<true>(root, q, 0, dist, excluded, best, category, evaluations, log);
        } else visit<false>(root, q, 0, dist, excluded, best, category, nullptr, log);
        if (log) log->add("stop","No remaining branches");
        return best.sorted();
    }

    // Median order keeps a sorted numeric import from forming a linear chain.
    void buildBalanced(std::vector<Record> items) {
        if (root) throw std::logic_error("Expected a new tree");
        for (const auto& v : items) validateVector(v->emb, dims);
        auto build = [&](auto&& self, KDNode*& node, auto first, auto last, int depth) -> void {
            if (first == last) return;
            const int axis = depth % dims;
            auto mid = first + (last - first)/2;
            std::nth_element(first, mid, last, [axis](const Record& a, const Record& b) {
                const float x=a->emb[axis], y=b->emb[axis];
                return x != y ? x < y : a->id < b->id;
            });
            node = new KDNode(*mid);
            self(self, node->left, first, mid, depth+1);
            self(self, node->right, mid+1, last, depth+1);
        };
        build(build, root, items.begin(), items.end(), 0);
    }

    void rebuild(const std::vector<Record>& items) {
        KDTree next(dims);
        next.buildBalanced(items);
        std::swap(root, next.root);
    }
};

// =====================================================================
//  HNSW — Hierarchical Navigable Small World
// =====================================================================

struct HnswSettings {
    static constexpr int minM = 2, maxM = 64, maxBreadth = 4096;
    int M = 16, efConstruction = 200;
    std::uint32_t seed = 42;

    void validate() const {
        if (M < minM || M > maxM)
            throw std::invalid_argument("M is outside the supported range");
        if (efConstruction < M || efConstruction > maxBreadth)
            throw std::invalid_argument("efConstruction must be at least M and within the supported range");
    }
};

struct HnswTrace {
    std::unordered_set<int> visited;
    std::size_t distanceCount = 0;
    std::string stopReason = "empty";
};

struct FilterBudget {
    int effective = 0, limit = 0, expanded = 0;
};

class HNSW {
    struct Node {
        Record item;
        int maxLyr;
        std::vector<std::vector<int>> nbrs;
    };

    std::unordered_map<int, Node> G;
    // Temporary storage for bulk construction. Never size buffers by an
    // arbitrary external ID or share mutable visit marks with query threads.
    struct BuildScratch {
        std::vector<Node*> nodes;
        std::vector<unsigned> visited;
        std::vector<bool> sorted;
        std::vector<Score> distances;
        unsigned generation = 0;
        explicit BuildScratch(size_t count, size_t degree)
            : nodes(count+1), visited(count+1), sorted(count+1), distances((count+1)*degree) {}
    };
    // A pruned backlink can leave a node unreachable from the base entry.
    // Keep a deterministic order for restarting a query with breadth left.
    std::vector<int> insertionOrder;
    HnswSettings settings;
    DistFn dist;
    float mL;
    int topLayer = -1, entryPt = -1;
    std::mt19937 rng;

    int randLevel() {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        return int(-std::log(std::max(u(rng), std::numeric_limits<float>::min())) * mL);
    }

    int capacity(int layer) const { return layer ? settings.M : 2 * settings.M; }

    int nextEntry(size_t& cursor, const std::unordered_set<int>& seen) const {
        while (cursor) {
            int id = insertionOrder[--cursor];
            if (!seen.count(id)) return id;
        }
        throw std::logic_error("No unseen graph entry");
    }

    // On the base layer a nonmatch can still be the only path to a match.
    // Bound expansions, not the eligible result heap or the number of links
    // read from an expanded node. Widen without revisiting previous nodes.
    std::vector<Neighbor> filteredLayer(const std::vector<float>& q, int ep, int k, int ef,
            const Eligibility& eligible, FilterBudget& budget, HnswTrace* counters, SearchTrace* log) const {
        budget={ef,std::min(HnswSettings::maxBreadth,ef*4),0};
        TopK matches(std::min<size_t>(k,eligible.count));
        std::priority_queue<Neighbor,std::vector<Neighbor>,std::greater<>> frontier;
        std::unordered_set<int> seen;
        auto record=[&](const char* type,const char* reason,Neighbor hit) {
            if (log) {
                if (auto e=log->add(type,reason,hit.second)) {
                    e->layer=0;
                    e->breadth=budget.effective;
                    e->distance=hit.first;
                    e->eligible=eligible.contains(hit.second);
                }
            }
        };
        auto enqueue=[&](int id, bool restart = false) {
            if (!seen.insert(id).second) return;
            if (counters) {
                counters->visited.insert(id);
                ++counters->distanceCount;
            }
            Neighbor hit{dist(q,G.at(id).item->emb),id};
            frontier.push(hit);
            const bool match=eligible.contains(id);
            if (match) matches.offer(hit);
            if (restart) record("entry","Restart after exhausting base links",hit);
            else record(id==ep ? "entry" : "candidate",match ? "Eligible for top k" : "Navigation only",hit);
        };
        enqueue(ep);
        const char* reason="candidates exhausted";
        Neighbor last=frontier.top();
        size_t cursor = insertionOrder.size();
        while (!frontier.empty() || seen.size() < G.size()) {
            if (budget.expanded==budget.effective) {
                if (matches.full() || budget.effective==budget.limit) {
                    reason=matches.full() ? "Search breadth reached" : "Filtered search limit reached";
                    break;
                }
                budget.effective=std::min(budget.limit,budget.effective*2);
                record("widen","Too few eligible hits",frontier.empty() ? last : frontier.top());
            }
            if (frontier.empty()) enqueue(nextEntry(cursor, seen), true);
            last=frontier.top();
            frontier.pop();
            ++budget.expanded;
            record("expand","Closest queued candidate",last);
            for (int id:G.at(last.second).nbrs[0]) enqueue(id);
        }
        if (counters) counters->stopReason=reason;
        record("stop",reason,last);
        return matches.sorted();
    }

    std::vector<Neighbor> searchLayer(const std::vector<float>& q, int ep, int ef,
                                      int layer, HnswTrace* trace = nullptr, SearchTrace* log = nullptr,
                                      bool restartBase = false, BuildScratch* work = nullptr) const {
        std::unordered_set<int> seen;
        if (work && ++work->generation == 0) {
            std::fill(work->visited.begin(),work->visited.end(),0);
            ++work->generation;
        }
        auto firstVisit = [&](int id) {
            if (!work) return seen.insert(id).second;
            return std::exchange(work->visited[id],work->generation) != work->generation;
        };
        auto node = [&](int id) -> const Node& { return work ? *work->nodes[id] : G.at(id); };
        firstVisit(ep);
        std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<>> candidates;
        std::priority_queue<Neighbor> found;
        auto measure = [&](int id) -> Neighbor {
            if (trace) {
                trace->visited.insert(id);
                ++trace->distanceCount;
            }
            return {dist(q, node(id).item->emb), id};
        };

        auto record = [&](const char* type, const char* reason, Neighbor node) {
            if (auto e = log->add(type,reason,node.second)) {
                e->layer = layer;
                e->distance = node.first;
                if (int(found.size()) >= ef) e->threshold = found.top().first;
            }
        };
        if (trace) trace->stopReason = "candidates exhausted";
        candidates.push(measure(ep));
        if (log) record("entry","Start layer",candidates.top());
        found.push(candidates.top());
        size_t cursor = insertionOrder.size();
        while (!candidates.empty()) {
            auto [score, id] = candidates.top();
            candidates.pop();
            if (int(found.size()) >= ef && score > found.top().first) {
                if (trace) trace->stopReason = "distance bound";
                if (log) record("stop","Next candidate exceeds distance bound",{score,id});
                break;
            }
            if (log) record("expand","Closest queued candidate",{score,id});
            for (int next : node(id).nbrs.at(layer)) {
                if (!firstVisit(next)) continue;
                auto candidate = measure(next);
                if (int(found.size()) < ef || candidate < found.top()) {
                    if (log) record("candidate",int(found.size()) < ef ?
                        "Room in search set" : "Improves search set",candidate);
                    candidates.push(candidate);
                    found.push(candidate);
                    if (int(found.size()) > ef) found.pop();
                } else if (log) record("skip","Outside search set",candidate);
            }
            // Never restart a construction or upper-layer walk. A completed
            // beam keeps its normal stopping rule even if other nodes exist.
            if (restartBase && candidates.empty() && int(found.size()) < ef && seen.size() < G.size()) {
                const int start = nextEntry(cursor, seen);
                seen.insert(start);
                auto hit = measure(start);
                if (log) record("entry","Restart after exhausting base links",hit);
                candidates.push(hit);
                found.push(hit);
            }
            if (log && candidates.empty()) record("stop","Candidates exhausted",{score,id});
        }
        std::vector<Neighbor> result(found.size());
        for (auto it = result.rbegin(); it != result.rend(); ++it) {
            *it = found.top();
            found.pop();
        }
        return result;
    }

public:
    explicit HNSW(DistFn distance = cosine, HnswSettings config = {})
        : settings(config), dist(distance), rng(config.seed) {
        settings.validate();
        mL = 1.0f / std::log(float(settings.M));
    }

    void insert(const VectorItem& item) { insert(std::make_shared<const VectorItem>(item)); }
    void insert(const Record& record) { insertOne(record,nullptr); }

    void insertAll(const std::vector<Record>& rows) {
        if (!G.empty() || (dist!=euclidean && dist!=collectionCosine && dist!=manhattan) ||
            !std::all_of(rows.begin(),rows.end(),[&](const auto& r) {
                return r->id > 0 && size_t(r->id) <= rows.size();
            })) {
            for (const auto& row : rows) insert(row);
            return;
        }
        G.reserve(rows.size());
        insertionOrder.reserve(rows.size());
        BuildScratch work(rows.size(),capacity(0));
        for (const auto& row : rows) insertOne(row,&work);
    }

private:
    void insertOne(const Record& record, BuildScratch* work) {
        const auto& item = *record;
        const int id = item.id;
        // Reject bad inputs before consuming a random level or publishing a node.
        if (id <= 0 || G.count(id)) throw std::invalid_argument("Expected a unique positive graph ID");
        validateVector(item.emb, G.empty() ? item.emb.size() : G.at(entryPt).item->emb.size());
        if (dist == collectionCosine && std::all_of(item.emb.begin(),item.emb.end(),[](float x){return x==0;}))
            throw std::invalid_argument("Cosine requires nonzero vectors");
        const int level = randLevel();
        G.emplace(id, Node{record, level, std::vector<std::vector<int>>(level + 1)});
        if (work) work->nodes[id]=&G.at(id);
        insertionOrder.push_back(id);
        int ep = entryPt;
        for (int layer = topLayer; layer > level; --layer)
            ep = searchLayer(item.emb, ep, 1, layer,nullptr,nullptr,false,work).front().second;
        for (int layer = std::min(topLayer, level); layer >= 0; --layer) {
            auto neighbors = searchLayer(item.emb, ep, settings.efConstruction, layer,nullptr,nullptr,false,work);
            ep = neighbors.front().second;
            const int limit = capacity(layer);
            auto& selected = G.at(id).nbrs.at(layer);
            selected.reserve(limit);
            for (auto candidate : neighbors) {
                if (int(selected.size()) == limit) break;
                const int other = candidate.second;
                if (work && !layer)
                    work->distances[size_t(id)*limit+selected.size()]=candidate.first;
                selected.push_back(other);
                auto& node = work ? *work->nodes[other] : G.at(other);
                auto& links = node.nbrs.at(layer);
                // Preserve append order up to the first overflow, then keep
                // exactly the nearest links by (distance, ID). Cache scores
                // only during the build, while all coordinates are immutable.
                if (work && !layer) {
                    auto scores=work->distances.data()+size_t(other)*limit;
                    if (int(links.size()) < limit) {
                        scores[links.size()]=candidate.first;
                        links.push_back(id);
                        continue;
                    }
                    if (!work->sorted[other]) {
                        std::vector<Neighbor> sorted;
                        for (int i=0;i<limit;++i) sorted.emplace_back(scores[i],links[i]);
                        std::sort(sorted.begin(),sorted.end());
                        for (int i=0;i<limit;++i) {
                            scores[i]=sorted[i].first;
                            links[i]=sorted[i].second;
                        }
                        work->sorted[other]=true;
                    }
                    Neighbor incoming{candidate.first,id};
                    if (incoming < Neighbor{scores[limit-1],links.back()}) {
                        int i=limit-1;
                        while (i && incoming < Neighbor{scores[i-1],links[i-1]}) {
                            scores[i]=scores[i-1];
                            links[i]=links[i-1];
                            --i;
                        }
                        scores[i]=incoming.first;
                        links[i]=id;
                    }
                    continue;
                }
                links.push_back(id);
                if (int(links.size()) > limit) {
                    std::vector<Neighbor> ranked;
                    for (int next : links)
                        ranked.emplace_back(dist(node.item->emb, G.at(next).item->emb), next);
                    std::sort(ranked.begin(), ranked.end());
                    links.clear();
                    for (int i = 0; i < limit; ++i) links.push_back(ranked[i].second);
                }
            }
        }
        if (level > topLayer) { topLayer = level; entryPt = id; }
    }

public:
    std::vector<Neighbor> knn(const std::vector<float>& q, int k, int ef,
                              HnswTrace* trace = nullptr, SearchTrace* log = nullptr,
                              const Eligibility* eligible = nullptr, FilterBudget* budget = nullptr) const {
        if (k < 1 || ef < 1 || (eligible && std::max(k,ef) > HnswSettings::maxBreadth))
            throw std::invalid_argument("Invalid HNSW k or search breadth");
        validateVector(q, G.empty() ? q.size() : G.at(entryPt).item->emb.size());
        if (trace) *trace = {};
        if (budget) *budget={};
        if (eligible && !eligible->count) {
            if (log) log->add("stop","No eligible vectors");
            return {};
        }
        if (entryPt == -1) {
            if (log) log->add("stop","Empty graph");
            return {};
        }
        int ep = entryPt;
        for (int layer = topLayer; layer > 0; --layer) {
            auto best = searchLayer(q, ep, 1, layer, trace, log).front();
            ep = best.second;
            if (log) {
                if (auto e = log->add("descend","Take closest node to next layer",ep)) {
                    e->layer = layer;
                    e->distance = best.first;
                }
            }
        }
        if (eligible) {
            if (!budget) throw std::invalid_argument("Missing filtered search budget");
            return filteredLayer(q,ep,k,std::max(ef,k),*eligible,*budget,trace,log);
        }
        auto hits = searchLayer(q, ep, std::max(ef, k), 0, trace, log, true);
        if (int(hits.size()) > k) hits.resize(k);
        return hits;
    }

    void remove(int id) {
        if (!G.count(id)) return;
        for (auto& [nid, nd] : G)
            for (auto& layer : nd.nbrs)
                layer.erase(std::remove(layer.begin(), layer.end(), id), layer.end());
        G.erase(id);
        insertionOrder.erase(std::remove(insertionOrder.begin(),insertionOrder.end(),id),insertionOrder.end());
        if (entryPt == id) {
            entryPt = topLayer = -1;
            for (int nid : insertionOrder) if (G.at(nid).maxLyr > topLayer) {
                entryPt = nid;
                topLayer = G.at(nid).maxLyr;
            }
        }
    }

    struct Summary {
        int topLayer = -1, entryPoint = -1, nodeCount = 0;
        int components = 0, unreachable = 0;
        std::size_t payloadBytes = 0;
        std::vector<int> nodesPerLayer, edgesPerLayer;
    };
    struct GraphInfo : Summary {
        struct NV { int id; std::string metadata, category; int maxLyr; };
        struct EV { int src, dst, lyr; };
        std::vector<NV> nodes;
        std::vector<EV> edges;
    };

    // Validate every endpoint before publishing. Pruning can leave one-way
    // links, so count weak components and entry reachability separately.
    GraphInfo getInfo(bool details = true) const {
        GraphInfo gi;
        gi.topLayer = topLayer;
        gi.entryPoint = entryPt;
        gi.nodeCount = int(G.size());
        gi.nodesPerLayer.resize(std::max(topLayer + 1, 1));
        gi.edgesPerLayer.resize(gi.nodesPerLayer.size());
        if (G.empty()) {
            if (entryPt != -1 || topLayer != -1) throw std::logic_error("Invalid empty graph");
            return gi;
        }
        if (G.at(entryPt).maxLyr != topLayer) throw std::logic_error("Invalid entry");
        std::unordered_map<int, std::vector<int>> incoming;
        for (const auto& [id, nd] : G) {
            if (details) gi.nodes.push_back({id, nd.item->metadata, nd.item->category, nd.maxLyr});
            gi.payloadBytes += nd.item->emb.size() * sizeof(float);
            for (int layer = 0; layer <= nd.maxLyr; ++layer) {
                ++gi.nodesPerLayer.at(layer);
                const auto& links = nd.nbrs.at(layer);
                if (int(links.size()) > capacity(layer)) throw std::logic_error("Degree exceeded");
                gi.payloadBytes += links.size() * sizeof(int);
                for (int other : links) {
                    const auto& back = G.at(other).nbrs.at(layer);
                    if (id == other) throw std::logic_error("Self link");
                    if (!layer) incoming[other].push_back(id);
                    if (id < other || std::find(back.begin(), back.end(), id) == back.end()) {
                        ++gi.edgesPerLayer[layer];
                        if (details) gi.edges.push_back({id, other, layer});
                    }
                }
            }
        }
        std::unordered_set<int> seen;
        auto visit = [&](int start, bool weak) {
            std::vector<int> pending{start};
            seen.insert(start);
            auto enqueue = [&](int id) {
                if (seen.insert(id).second) pending.push_back(id);
            };
            while (!pending.empty()) {
                int id = pending.back();
                pending.pop_back();
                const auto& links = G.at(id).nbrs.at(0);
                for (int next : links) enqueue(next);
                if (weak && incoming.count(id)) {
                    const auto& back = incoming.at(id);
                    for (int next : back) enqueue(next);
                }
            }
        };
        visit(entryPt, false);
        gi.unreachable = gi.nodeCount - int(seen.size());
        seen.clear();
        for (const auto& pair : G) if (!seen.count(pair.first)) {
            ++gi.components;
            visit(pair.first, true);
        }
        return gi;
    }

    // Owned payload only. Records are shared, allocator and hash table overhead
    // are captured by process measurements, not by this calculation.
    std::size_t indexBytes() const {
        size_t bytes = sizeof(*this) + G.size() * sizeof(decltype(G)::value_type)
                       + insertionOrder.capacity() * sizeof(int);
        for (const auto& entry : G) {
            const auto& layers = entry.second.nbrs;
            bytes += layers.capacity() * sizeof(std::vector<int>);
            for (const auto& links : layers) bytes += links.capacity() * sizeof(int);
        }
        return bytes;
    }

    std::size_t size() const { return G.size(); }
};

// IVF-Flat. Centers live in routing space. Lists share the immutable originals.
class IVFFlat {
public:
    using Center = std::vector<double>;
    static constexpr int defaultLists = 4, defaultProbes = 1, maxIterations = 50;
    static constexpr size_t sampleLimit = 1024;
    static int demoLists(size_t count) {
        return int(std::clamp<size_t>(count, 1, defaultLists));
    }
    struct Info {
        std::vector<Center> centers;
        std::vector<size_t> listSizes;
        std::vector<int> trainingIds;
        std::uint32_t seed = 0;
        int iterations = 0, reseeds = 0;
        std::string stopReason;
    };

private:
    Info info;
    std::vector<std::vector<Record>> lists;
    std::string metric;
    size_t dims;

    Center route(const std::vector<float>& point) const {
        validateVector(point, dims);
        Center out(point.begin(), point.end());
        if (metric == "cosine") {
            // Scale first so positive multiples also compare equal during deduplication.
            double scale = 0, sum = 0;
            for (double x : out) scale = std::max(scale, std::abs(x));
            if (!scale) throw std::invalid_argument("IVF-Flat cosine requires nonzero vectors");
            for (double& x : out) { x /= scale; sum += x*x; }
            const double norm = std::sqrt(sum);
            for (double& x : out) x /= norm;
        }
        return out;
    }

    static double squared(const Center& a, const Center& b) {
        double d = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            const double gap = a[j] - b[j];
            d += gap * gap;
        }
        // A finite but oversized fixed center can overflow when squared.
        // An infinite minimum would leave closest() with an invalid list ID.
        if (!std::isfinite(d)) throw std::invalid_argument("Nonfinite IVF routing distance");
        return d;
    }

    std::pair<double,int> closest(const Center& point) const {
        std::pair<double,int> best{std::numeric_limits<double>::infinity(),-1};
        for (int c = 0; c < int(info.centers.size()); ++c)
            best = std::min(best, std::make_pair(squared(point, info.centers[c]), c));
        return best;
    }

    void train(const std::vector<Record>& rows, int nlist) {
        // Sample distinct routing points without replacement. Stable input order
        // makes the same seed independent of the backing container's iteration.
        auto shuffled = rows;
        std::sort(shuffled.begin(), shuffled.end(), [](const Record& a, const Record& b) {
            return a->id < b->id;
        });
        std::mt19937 rng(info.seed);
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        std::set<Center> distinct;
        std::vector<Center> sample;
        for (const auto& row : shuffled) {
            auto point = route(row->emb);
            if (!distinct.insert(point).second) continue;
            sample.push_back(std::move(point));
            info.trainingIds.push_back(row->id);
            if (sample.size() == std::max(sampleLimit, size_t(nlist))) break;
        }
        if (int(sample.size()) < nlist)
            throw std::invalid_argument("nlist exceeds distinct training points");
        // K-Means++ spreads the initial centers out without consulting labels.
        info.centers.push_back(sample.front());
        std::vector<double> weights(sample.size(),std::numeric_limits<double>::infinity());
        while (int(info.centers.size()) < nlist) {
            for (size_t i=0; i<sample.size(); ++i)
                weights[i] = std::min(weights[i],squared(sample[i],info.centers.back()));
            std::discrete_distribution<size_t> choose(weights.begin(),weights.end());
            auto next = choose(rng);
            if (!weights[next]) next = std::max_element(weights.begin(),weights.end()) - weights.begin();
            info.centers.push_back(sample[next]);
        }
        std::vector<int> previous(sample.size(), -1);
        info.stopReason = "iteration limit";
        for (int step = 1; step <= maxIterations; ++step) {
            info.iterations = step;
            bool stable = true;
            std::vector<Center> next(nlist, Center(dims));
            std::vector<size_t> counts(nlist);
            std::vector<double> errors;
            for (size_t i = 0; i < sample.size(); ++i) {
                const auto [error, c] = closest(sample[i]);
                errors.push_back(error);
                if (previous[i] != c) stable = false;
                previous[i] = c;
                ++counts[c];
                for (size_t j = 0; j < dims; ++j) next[c][j] += sample[i][j];
            }
            auto available = counts;
            for (int c = 0; c < nlist; ++c) {
                if (counts[c]) {
                    for (double& x : next[c]) x /= counts[c];
                    continue;
                }
                // Do not empty the donor or reuse a point for two empty centers.
                size_t farthest = sample.size();
                for (size_t i = 0; i < sample.size(); ++i) {
                    if (errors[i] <= 0 || available[previous[i]] <= 1) continue;
                    if (farthest == sample.size() || errors[i] > errors[farthest] ||
                        (errors[i] == errors[farthest] && info.trainingIds[i] < info.trainingIds[farthest])) farthest = i;
                }
                if (farthest == sample.size()) throw std::invalid_argument("Unresolved empty IVF list");
                --available[previous[farthest]];
                errors[farthest] = -1;
                next[c] = sample[farthest];
                ++info.reseeds;
                stable = false;
            }
            info.centers = std::move(next);
            if (stable) { info.stopReason = "stable assignments"; break; }
        }
    }

    void assign(const std::vector<Record>& rows) {
        lists.resize(info.centers.size());
        std::unordered_set<int> seen;
        for (const auto& row : rows) {
            if (!seen.insert(row->id).second) throw std::invalid_argument("Duplicate IVF ID");
            lists[closest(route(row->emb)).second].push_back(row);
        }
        size_t total = 0;
        for (const auto& list : lists) {
            if (list.empty()) throw std::invalid_argument("Unresolved empty IVF list");
            info.listSizes.push_back(list.size());
            total += list.size();
        }
        if (total != rows.size()) throw std::logic_error("Incomplete IVF assignment");
    }

public:
    static bool supports(const std::string& m) { return m == "euclidean" || m == "cosine"; }
    IVFFlat(const std::vector<Record>& rows, const std::string& m, int nlist, std::uint32_t seed)
        : metric(m), dims(rows.empty() ? 0 : rows.front()->emb.size()) {
        if (!supports(m)) throw std::invalid_argument("IVF-Flat supports Euclidean and cosine only");
        if (nlist < 1 || size_t(nlist) > rows.size())
            throw std::invalid_argument("nlist must be between 1 and the live vector count");
        info.seed = seed;
        train(rows, nlist);
        assign(rows);
    }

    // Fixed routing centers allow the probe policy to be tested without fitting.
    IVFFlat(const std::vector<Record>& rows, std::vector<Center> fixed)
        : metric("euclidean"), dims(rows.empty() ? 0 : rows.front()->emb.size()) {
        if (fixed.empty() || !dims) throw std::invalid_argument("Expected centers and rows");
        for (const auto& center : fixed)
            if (center.size() != dims || !std::all_of(center.begin(),center.end(),[](double x){return std::isfinite(x);}))
                throw std::invalid_argument("Invalid fixed center");
        info.centers = std::move(fixed);
        info.stopReason = "fixed centers";
        assign(rows);
    }

    const std::string& distanceMetric() const { return metric; }

    // Both flat and compressed searches must route the same query to the same lists.
    static std::vector<std::pair<double,int>> probeOrder(const Center& point,
            const std::vector<Center>& centers, int nprobe) {
        if (nprobe < 1 || size_t(nprobe) > centers.size())
            throw std::invalid_argument("nprobe must be between 1 and nlist");
        std::vector<std::pair<double,int>> order;
        for (int c = 0; c < int(centers.size()); ++c) {
            if (point.size()!=centers[c].size()) throw std::invalid_argument("IVF dimension mismatch");
            order.emplace_back(squared(point,centers[c]),c);
        }
        std::partial_sort(order.begin(),order.begin()+nprobe,order.end());
        return order;
    }

    struct Probe {
        std::vector<int> scanned;
        size_t candidates = 0;
    };

    template<bool recordProbes = true>
    std::vector<Neighbor> knn(const std::vector<float>& query, int k, int nprobe, Probe& work,
                              int excluded = 0, const std::optional<std::string>& category = {},
                              bool legacy = false, SearchTrace* log = nullptr) const {
        const auto score = metric == "euclidean" ? euclidean : legacy ? cosine : collectionCosine;
        return knnWhere<recordProbes>(query, k, nprobe, work, score, [&](const Record& row) {
            return row->id != excluded && (!category || *category == row->category);
        }, log);
    }

    template<bool recordProbes = true, class Predicate>
    std::vector<Neighbor> knnWhere(const std::vector<float>& query, int k, int nprobe, Probe& work,
                                   DistFn score, Predicate eligible, SearchTrace* log = nullptr) const {
        work = {};
        auto order = probeOrder(route(query),info.centers,nprobe);
        if (log) {
            // Only the selected prefix is ordered by the search. Rank the skipped
            // centers for display without changing that prefix.
            std::sort(order.begin()+nprobe,order.end());
            for (int i=0; i<int(order.size()); ++i) {
                auto e = log->add(i<nprobe ? "select" : "skip",i<nprobe ?
                    "Inside probe budget" : "Outside probe budget");
                if (!e) break;
                e->list = order[i].second;
                e->distance = std::sqrt(order[i].first);
            }
        }
        TopK best(k);
        for (int i = 0; i < nprobe; ++i) {
            const int list = order[i].second;
            if constexpr (recordProbes) work.scanned.push_back(list);
            if (log) {
                if (auto e = log->add("probe","Scan selected list")) e->list = list;
            }
            for (const auto& row : lists[list]) {
                if (!eligible(row)) continue;
                if constexpr (recordProbes) ++work.candidates;
                best.offer({score(query,row->emb),row->id},log,list);
            }
        }
        if (log) log->add("stop","Selected lists exhausted");
        return best.sorted();
    }

    const Info& summary() const { return info; }
    const std::vector<std::vector<Record>>& buckets() const { return lists; }
    size_t indexBytes() const {
        size_t bytes = sizeof(*this) + lists.capacity()*sizeof(lists.front())
            + info.centers.capacity()*sizeof(Center) + info.listSizes.capacity()*sizeof(size_t)
            + info.trainingIds.capacity()*sizeof(int);
        for (const auto& list : lists) bytes += list.capacity()*sizeof(Record);
        for (const auto& c : info.centers) bytes += c.capacity()*sizeof(double);
        return bytes;
    }
};

// =====================================================================
//  VECTOR DATABASE  (demo index)
// =====================================================================

class VectorDB {
    std::unordered_map<int, Record> store;
    CategoryIndex categories;
    BruteForce bf;
    KDTree     kdt;
    std::mutex mu;
    int nextId = 1;
    std::uint64_t revision = 0;
    // Opaque identity for this workspace lifetime, independent of the graph seed.
public:
    static std::string newInstance() {
        std::random_device random;
        std::string id;
        for (int i = 0; i < 4; ++i) {
            if (i) id += '-';
            id += std::to_string(random());
        }
        return id;
    }
private:
    const std::string instanceId = newInstance();

public:
    static constexpr std::size_t demoLimit = 100;
    static constexpr float coordinateLimit = 1e10f;
    static constexpr int defaultK = 5, maxK = 100;
    static constexpr int defaultEfSearch = 50;
    struct GraphRequest {
        std::string metric = "cosine";
        HnswSettings settings;
        bool build = false;
    };
    struct BuildInfo : HNSW::Summary {
        std::string instanceId, metric, buildId;
        std::uint64_t revision;
        HnswSettings settings;
        long long buildUs;
    };
    struct GraphRequired : std::runtime_error { using std::runtime_error::runtime_error; };
    struct InvalidGraph : std::runtime_error { using std::runtime_error::runtime_error; };

private:
    struct Build {
        BuildInfo info;
        HNSW graph;
    };
    // Only this instance's current revision lives in the cache. Evict the
    // least recently used build after a replacement has passed validation.
    std::list<Build> graphs;
    std::uint64_t buildNumber = 0;

    const Build& resolveGraph(const GraphRequest& request) {
        const auto& config = request.settings;
        config.validate();
        const auto distance = getDistFn(request.metric);
        for (auto it = graphs.begin(); it != graphs.end(); ++it) {
            const auto& b = it->info;
            if (b.instanceId == instanceId && b.revision == revision &&
                b.metric == request.metric && b.settings.M == config.M &&
                b.settings.efConstruction == config.efConstruction && b.settings.seed == config.seed) {
                graphs.splice(graphs.begin(), graphs, it);
                return graphs.front();
            }
        }
        if (store.size() > demoLimit && !request.build)
            throw GraphRequired("No current graph for these settings. Build it or choose Brute Force.");

        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        std::vector<int> ids;
        for (const auto& entry : store) ids.push_back(entry.first);
        std::sort(ids.begin(), ids.end());
        HNSW candidate(distance, config);
        BuildInfo info;
        try {
            for (int id : ids) candidate.insert(store.at(id));
            static_cast<HNSW::Summary&>(info) = candidate.getInfo(false);
            if (info.nodeCount != int(ids.size())) throw std::logic_error("Incomplete graph");
            if (info.components > 1)
                throw std::logic_error("Disconnected graph with " + std::to_string(info.components) + " components");
        } catch (const std::logic_error& error) {
            std::cerr << "Rejected graph " << error.what() << " metric=" << request.metric
                      << " M=" << config.M << " efConstruction=" << config.efConstruction
                      << " seed=" << config.seed << " insert";
            for (int id : ids) std::cerr << ' ' << id;
            std::cerr << '\n';
            throw InvalidGraph(std::string(error.what()) + ". Try different settings or use Brute Force.");
        }
        info.buildUs = std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - start).count();
        info.instanceId = instanceId;
        info.revision = revision;
        info.buildId = instanceId + "-" + std::to_string(++buildNumber);
        info.metric = request.metric;
        info.settings = config;
        graphs.push_front({std::move(info), std::move(candidate)});
        if (graphs.size() > 6) graphs.pop_back();
        return graphs.front();
    }


    void validateDemo(const std::vector<float>& v) const {
        validateVector(v, dims);
        for (float x : v)
            if (std::abs(x) > coordinateLimit) throw std::invalid_argument("Coordinate out of range");
    }

public:
    const int dims;
    explicit VectorDB(int d) : kdt(d), dims(d) {}

    struct Version {
        std::string instanceId;
        std::uint64_t revision;
        std::size_t count = 0;
    };
    struct Stale : std::runtime_error { using std::runtime_error::runtime_error; };

private:
    void checkVersion(const std::optional<Version>& expected) const {
        if (expected && (expected->instanceId != instanceId || expected->revision != revision))
            throw Stale("The dataset changed. Refresh the vectors before editing.");
    }
public:
    int insert(const std::string& meta, const std::string& cat,
               const std::vector<float>& emb, DistFn /*legacyMetric*/, std::size_t limit = 0,
               const std::optional<Version>& expected = {})
    {
        std::lock_guard<std::mutex> lk(mu);
        checkVersion(expected);
        validateDemo(emb);
        if (limit && store.size() >= limit) return 0;
        const int id = nextId++;
        auto v = std::make_shared<const VectorItem>(VectorItem{id, meta, cat, emb, std::uint64_t(id)});
        store.emplace(id, v);
        categories[cat].insert(id);
        bf.insert(v); kdt.insert(v);
        graphs.clear();
        ivfBuild.reset();
        ++revision;
        return id;
    }

    bool remove(int id, const std::optional<Version>& expected = {}) {
        std::lock_guard<std::mutex> lk(mu);
        checkVersion(expected);
        if (!store.count(id)) return false;
        removeMembership(categories,*store.at(id));
        store.erase(id); bf.remove(id);
        graphs.clear();
        ivfBuild.reset();
        std::vector<Record> rem;
        for (auto& [i, v] : store) rem.push_back(v);
        kdt.rebuild(rem);
        ++revision;
        return true;
    }

    struct Hit { int id; std::string meta, cat; std::vector<float> emb; Score dist; };
    struct Query : GraphRequest {
        std::optional<std::string> category;
        int traceLimit = 0;
        int efSearch = defaultEfSearch;
        bool diagnostics = false;
        std::optional<int> nlist;
        int nprobe = IVFFlat::defaultProbes;
        std::vector<float> vector;
        int sourceId = 0, excludeId = 0, k = defaultK;
        std::string algo = "hnsw", instanceId;
        std::optional<std::uint64_t> revision;
    };
    struct IVFBuild {
        IVFFlat index;
        std::string metric, id;
        long long buildUs;
    };
    struct SearchOut {
        FilterBudget budget;
        size_t eligibleCount = 0, distanceEvaluations = 0;
        int requestedK = 0;
        std::vector<Hit> hits;
        long long us;
        std::string algo, metric;
        bool exact, fullTraversal;
        std::optional<BuildInfo> graph;
        int effectiveEfSearch = 0;
        std::optional<HnswTrace> trace;
        std::optional<SearchTrace> replay;
        std::shared_ptr<const IVFBuild> ivf;
        IVFFlat::Probe probes;
        std::string error;
        bool buildRequired = false;
        std::vector<int> missingIds;
        std::optional<double> recall;
    };
    struct Result {
        Version version;
        std::vector<float> vector;
        std::vector<SearchOut> methods;
    };
    Version version(std::vector<std::string>* builds = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        if (builds) {
            for (const auto& graph : graphs) builds->push_back(graph.info.buildId);
            if (ivfBuild) builds->push_back(ivfBuild->id);
        }
        return {instanceId, revision, store.size()};
    }

private:
    std::shared_ptr<const IVFBuild> ivfBuild;
    std::shared_ptr<const IVFBuild> resolveIVF(const Query& q, int nlist) {
        if (ivfBuild && ivfBuild->metric == q.metric &&
            ivfBuild->index.summary().seed == q.settings.seed &&
            int(ivfBuild->index.summary().centers.size()) == nlist) return ivfBuild;
        if (store.size() > demoLimit && !q.build)
            throw GraphRequired("Build a matching IVF-Flat index first.");
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        std::vector<Record> rows;
        for (const auto& [id,row] : store) rows.push_back(row);
        IVFFlat candidate(rows,q.metric,nlist,q.settings.seed);
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        ivfBuild = std::make_shared<IVFBuild>(IVFBuild{std::move(candidate),q.metric,
            instanceId+"-ivf-"+std::to_string(++buildNumber),us});
        return ivfBuild;
    }

public:
    // Version check, full-precision source resolution and all index calls share
    // the same lock. No write can be published between comparison methods.
    Result execute(const Query& q, bool compare) {
        if (q.k < 1 || q.k > maxK) throw std::invalid_argument("k must be between 1 and " + std::to_string(maxK));
        if (q.algo != "bruteforce" && q.algo != "kdtree" && q.algo != "hnsw" && q.algo != "ivfflat")
            throw std::invalid_argument("Unknown algorithm: "+q.algo);
        const auto dist = getDistFn(q.metric);
        if (q.algo == "ivfflat" && !IVFFlat::supports(q.metric))
            throw std::invalid_argument("IVF-Flat does not support Manhattan");
        q.settings.validate();
        if (q.efSearch < 1 || q.efSearch > HnswSettings::maxBreadth)
            throw std::invalid_argument("efSearch is outside the supported range");
        if (q.sourceId < 0 || q.excludeId < 0)
            throw std::invalid_argument("IDs must be positive");
        if ((q.sourceId > 0) == !q.vector.empty())
            throw std::invalid_argument("Supply exactly one of v or sourceId");
        if (!q.sourceId) validateDemo(q.vector);

        std::lock_guard<std::mutex> lk(mu);
        if ((!q.instanceId.empty() && q.instanceId != instanceId) ||
            (q.revision && *q.revision != revision))
            throw Stale("The dataset changed. Refresh the vectors and run the query again.");
        if (q.sourceId && !store.count(q.sourceId))
            throw std::out_of_range("Source ID not found");
        if (q.excludeId && !store.count(q.excludeId))
            throw std::out_of_range("Excluded ID not found");

        const int nlist = q.nlist.value_or(IVFFlat::demoLists(store.size()));
        if (nlist < 1 || q.nprobe < 1 || q.nprobe > nlist)
            throw std::invalid_argument("Expected 1 <= nprobe <= nlist");
        Result result{{instanceId, revision, store.size()},
                      q.sourceId ? store.at(q.sourceId)->emb : q.vector, {}};
        const Eligibility eligible(categories,store.size(),q.category,q.excludeId);
        const bool empty = !eligible.count && (q.category || q.excludeId);
        auto scan = [&](SearchTrace* log) {
            return q.category ? BruteForce::scan(store,eligible,result.vector,q.k,dist,log)
                              : bf.knn(result.vector,q.k,dist,q.excludeId,log);
        };
        // HNSW may need one extra candidate to replace an excluded hit.
        const int graphCount = q.k + (!q.category && q.excludeId != 0);
        const int breadth = std::max(graphCount, q.efSearch);
        auto run = [&](const std::string& method) {
            SearchOut out{};
            out.algo = method;
            out.metric = q.metric;
            out.requestedK = q.k;
            out.eligibleCount = eligible.count;
            out.fullTraversal = method == "kdtree" && KDTree::fullTraversal(dist);
            if (empty || (method == "ivfflat" && store.empty())) {
                out.exact=true;
                if (!compare && q.traceLimit)
                    out.replay.emplace(q.traceLimit).add("stop","No eligible vectors");
                result.methods.push_back(std::move(out));
                return;
            }
            out.exact = method == "ivfflat" ? q.nprobe == nlist : method != "hnsw";
            const Build* build = method == "hnsw" ? &resolveGraph(q) : nullptr;
            if (method == "ivfflat") out.ivf = resolveIVF(q, nlist);
            using Clock = std::chrono::steady_clock;
            const auto& v = result.vector;
            auto searchIndex = [&](SearchTrace* log, HnswTrace* counters, size_t* evaluations) {
                return method == "bruteforce" ? scan(log)
                     : method == "kdtree" ? kdt.knn(v, q.k, dist, q.excludeId, q.category,evaluations,log)
                     : out.ivf ? out.ivf->index.knn(v,q.k,q.nprobe,out.probes,q.excludeId,q.category,true,log)
                     : build->graph.knn(v, graphCount, breadth, counters, log,
                                        q.category ? &eligible : nullptr,&out.budget);
            };
            const auto start = Clock::now();
            auto raw = searchIndex(nullptr,nullptr,nullptr);
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                Clock::now() - start).count();
            out.us = us;
            if (method == "hnsw") {
                out.graph = build->info;
                out.effectiveEfSearch = q.category ? out.budget.effective : breadth;
            }
            // Replay the pinned search outside the timer. Comparisons never record events.
            auto log = !compare && q.traceLimit ? &out.replay.emplace(q.traceLimit) : nullptr;
            auto counters = method == "hnsw" && (q.diagnostics || q.category) ? &out.trace.emplace() : nullptr;
            auto evaluations = method=="kdtree" && q.category ? &out.distanceEvaluations : nullptr;
            if ((log || counters || evaluations) && searchIndex(log,counters,evaluations) != raw)
                throw std::logic_error("Diagnostic search disagrees with timed results");
            if (counters) out.distanceEvaluations=counters->distanceCount;
            if (method=="bruteforce") out.distanceEvaluations=eligible.count;
            if (out.ivf) out.distanceEvaluations=out.probes.candidates+nlist;
            for (auto [distance, id] : raw) {
                if (id == q.excludeId || !store.count(id)) continue;
                const auto& item = *store.at(id);
                out.hits.push_back({id, item.metadata, item.category, item.emb, distance});
                if (int(out.hits.size()) == q.k) break;
            }
            result.methods.push_back(std::move(out));
        };
        if (compare) {
            run("bruteforce");
            run("kdtree");
            // Build errors belong only to the affected comparison row. Keep
            // the reference and other indexes available on the same revision.
            auto compareIndex = [&](const std::string& algorithm) {
                auto unavailable = [&](const char* message, bool needsBuild) {
                    SearchOut failed{};
                    failed.algo = algorithm;
                    failed.error = message;
                    failed.buildRequired = needsBuild;
                    result.methods.push_back(std::move(failed));
                };
                try { run(algorithm); }
                catch (const std::invalid_argument& e) { unavailable(e.what(),false); }
                catch (const InvalidGraph& e) { unavailable(e.what(),false); }
                catch (const GraphRequired& e) { unavailable(e.what(),true); }
            };
            compareIndex("hnsw");
            if (IVFFlat::supports(q.metric)) compareIndex("ivfflat");
        } else run(q.algo);
        // Report overlap outside the timer, against the same locked revision.
        if (compare || q.algo == "ivfflat" || q.category || empty) {
            std::vector<int> reference;
            if (compare) {
                for (const auto& hit : result.methods.front().hits) reference.push_back(hit.id);
            } else {
                for (const auto& hit : scan(nullptr)) reference.push_back(hit.second);
            }
            for (auto& method : result.methods) {
                if (!method.error.empty()) continue;
                for (int id : reference)
                    if (std::none_of(method.hits.begin(),method.hits.end(),[id](const Hit& h){return h.id==id;}))
                        method.missingIds.push_back(id);
                if (!reference.empty())
                    method.recall = double(reference.size()-method.missingIds.size()) / reference.size();
            }
        }
        return result;
    }

    SearchOut search(const std::vector<float>& vector, int k,
                     const std::string& metric, const std::string& algo) {
        Query q;
        q.vector = vector;
        q.k = k;
        q.metric = metric;
        q.algo = algo;
        return execute(q, false).methods.front();
    }

    std::vector<VectorItem> all(Version* snapshot = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        if (snapshot) *snapshot = {instanceId, revision, store.size()};
        std::vector<VectorItem> r;
        for (const auto& [i, v] : store) r.push_back(*v);
        return r;
    }

    HNSW::GraphInfo hnswInfo(const GraphRequest& request, BuildInfo* info = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        const auto& build = resolveGraph(request);
        if (info) *info = build.info;
        return build.graph.getInfo();
    }

    HNSW::GraphInfo hnswInfo() { return hnswInfo(GraphRequest{}); }

    std::size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return store.size();
    }
};
