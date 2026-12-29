#pragma once

#include "vector_engine.h"
#include <optional>

namespace retrieval {

inline constexpr char tokenizerVersion[] = "ascii-alnum-v1";
using Terms = std::vector<std::string>;

inline Terms tokenize(const std::string& text) {
    Terms terms;
    std::string token;
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) token += char(c);
        else if (!token.empty()) {
            terms.push_back(token);
            token.clear();
        }
    }
    if (!token.empty()) terms.push_back(std::move(token));
    return terms;
}

inline Terms queryTerms(const std::string& question) {
    std::unordered_set<std::string> seen;
    Terms unique;
    for (auto& term : tokenize(question))
        if (seen.insert(term).second) unique.push_back(std::move(term));
    return unique;
}

struct LexicalHit {
    int id;
    double score;
    Terms terms;
};

class BM25 {
    std::unordered_map<std::string, std::unordered_map<int, size_t>> postings;
    std::unordered_map<int, size_t> lengths;

public:
    void insert(int id, const std::string& text) {
        const auto tokens = tokenize(text);
        lengths.emplace(id, tokens.size());
        for (const auto& term : tokens) ++postings[term][id];
    }

    void remove(int id, const std::string& text) {
        lengths.erase(id);
        for (const auto& term : queryTerms(text)) {
            auto& ids = postings.at(term);
            ids.erase(id);
            if (ids.empty()) postings.erase(term);
        }
    }

    std::vector<LexicalHit> search(const std::string& question, const std::set<int>& eligible,
                                   size_t depth) const {
        const auto terms = queryTerms(question);
        if (!depth || terms.empty() || eligible.empty()) return {};
        size_t total = 0;
        for (int id : eligible) total += lengths.at(id);
        if (!total) return {};
        const double n = eligible.size(), mean = total / n;
        std::unordered_map<int, LexicalHit> matches;
        for (const auto& term : terms) {
            const auto it = postings.find(term);
            if (it == postings.end()) continue;
            const auto& list = it->second;
            const double df = std::count_if(list.begin(), list.end(),
                [&](const auto& row) { return eligible.count(row.first); });
            if (!df) continue;
            const double idf = std::log(1 + (n - df + 0.5) / (df + 0.5));
            for (const auto& [id, tf] : list) {
                if (!eligible.count(id)) continue;
                auto& hit = matches[id];
                hit.id = id;
                hit.score += idf * (2.2 * tf) / (tf + 1.2 * (0.25 + 0.75 * lengths.at(id) / mean));
                hit.terms.push_back(term);
            }
        }
        std::vector<LexicalHit> hits;
        for (auto& [id, hit] : matches)
            if (hit.score > 0) hits.push_back(std::move(hit));
        depth = std::min(depth, hits.size());
        std::partial_sort(hits.begin(), hits.begin() + depth, hits.end(), [](const auto& a, const auto& b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        hits.resize(depth);
        return hits;
    }
};

inline size_t candidateDepth(size_t eligible, size_t k) {
    return std::min(eligible, std::max<size_t>(20, 3 * k));
}

struct PairScore {
    int id;
    double score;
    int tokens = 0;
    bool truncated = false;
};

struct Hit {
    int id = 0;
    int denseRank = 0, bm25Rank = 0, fusedRank = 0;
    Score distance = 0;
    double bm25Score = 0, rrfScore = 0;
    Terms matchedTerms;
    std::optional<PairScore> pair;
};

// A single list keeps its order. With two lists, each distinct ID contributes
// once per branch. Leave the entire shortlist available until final selection.
inline std::vector<Hit> rank(const std::vector<Neighbor>& dense, const std::vector<LexicalHit>& lexical) {
    std::map<int, Hit> byId;
    int denseRank = 0, bm25Rank = 0;
    for (const auto& [distance, id] : dense) {
        auto& hit = byId[id];
        if (hit.denseRank) continue;
        hit.id = id;
        hit.distance = distance;
        hit.denseRank = ++denseRank;
        hit.rrfScore += 1.0 / (60 + denseRank);
    }
    for (const auto& row : lexical) {
        auto& hit = byId[row.id];
        if (hit.bm25Rank) continue;
        hit.id = row.id;
        hit.bm25Score = row.score;
        hit.matchedTerms = row.terms;
        hit.bm25Rank = ++bm25Rank;
        hit.rrfScore += 1.0 / (60 + bm25Rank);
    }
    std::vector<Hit> hits;
    for (auto& [id, hit] : byId) hits.push_back(std::move(hit));
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        return a.rrfScore != b.rrfScore ? a.rrfScore > b.rrfScore : a.id < b.id;
    });
    for (size_t i = 0; i < hits.size(); ++i) hits[i].fusedRank = int(i + 1);
    return hits;
}

struct PairPassage {
    int id;
    std::string title, text;
};

struct PairBatch {
    std::vector<PairScore> scores;
    std::string model, revision, device;
    int maxTokens = 0, batches = 0;
    double elapsedMs = 0;
};

using PairScorer = std::function<PairBatch(
    const std::string& question, const std::vector<PairPassage>& passages)>;

// Only materialize the leading passages from the same view used for fusion.
// Validate the whole reply before changing the order or applying the caller's k.
template<class PassageFor>
PairBatch rerank(std::vector<Hit>& hits, const std::string& question,
                 const PairScorer& scorer, PassageFor passageFor) {
    if (hits.empty()) return {};
    constexpr size_t limit = 8;
    const size_t count = std::min(limit, hits.size());
    std::vector<PairPassage> passages;
    passages.reserve(count);
    for (size_t i = 0; i < count; ++i)
        passages.push_back(passageFor(hits[i].id));

    auto reply = scorer(question, passages);
    if (reply.scores.size() != count) throw std::runtime_error("Wrong number of passage scores.");
    std::map<int, PairScore> scores;
    for (const auto& row : reply.scores) {
        if (!std::isfinite(row.score) || !scores.emplace(row.id, row).second)
            throw std::runtime_error("Invalid or duplicate passage score.");
    }
    for (size_t i = 0; i < count; ++i)
        if (!scores.count(hits[i].id)) throw std::runtime_error("Missing passage score.");
    for (size_t i = 0; i < count; ++i)
        hits[i].pair = scores.at(hits[i].id);

    std::sort(hits.begin(), hits.begin() + count, [](const Hit& a, const Hit& b) {
        if (a.pair->score != b.pair->score) return a.pair->score > b.pair->score;
        return a.fusedRank != b.fusedRank ? a.fusedRank < b.fusedRank : a.id < b.id;
    });
    return reply;
}

} // namespace retrieval
