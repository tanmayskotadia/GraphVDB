#pragma once

#include "vector_engine.h"
#include <numeric>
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

enum class KeywordMethod { BM25, Tfidf };

class KeywordIndex {
    struct Chunk {
        size_t length = 0;
        std::map<std::string, size_t> counts;
        size_t commonFactor = 0;
    };
    std::unordered_map<int, Chunk> chunks;
    std::unordered_map<std::string, std::unordered_set<int>> postings;

public:
    const auto& chunk(int id) const { return chunks.at(id); }

    void insert(int id, const std::string& text) {
        remove(id);
        auto& chunk = chunks[id];
        for (const auto& term : tokenize(text)) {
            ++chunk.length;
            if (++chunk.counts[term] == 1) postings[term].insert(id);
        }
        // Cosine similarity is unchanged by a common scale. Reduce integer
        // frequencies first so repeating an entire passage cannot break a tie.
        for (const auto& [term, count] : chunk.counts) {
            chunk.commonFactor = std::gcd(chunk.commonFactor, count);
            if (chunk.commonFactor == 1) break;
        }
    }

    void remove(int id) {
        const auto it = chunks.find(id);
        if (it == chunks.end()) return;
        for (const auto& [term, count] : it->second.counts) {
            auto& ids = postings.at(term);
            ids.erase(id);
            if (ids.empty()) postings.erase(term);
        }
        chunks.erase(it);
    }

    void remove(int id, const std::string&) { remove(id); }

    std::vector<LexicalHit> search(const std::string& question, const std::set<int>& eligible,
                                   size_t depth, KeywordMethod method = KeywordMethod::BM25) const {
        const auto terms = queryTerms(question);
        if (!depth || terms.empty() || eligible.empty()) return {};
        const double n = eligible.size();
        const bool tfidf = method == KeywordMethod::Tfidf;
        double mean = 0;
        if (!tfidf) {
            for (int id : eligible) mean += chunks.at(id).length;
            if (!mean) return {};
            mean /= n;
        }
        // Weights belong to this eligible view only. A passage norm also
        // needs the weights of words that did not occur in the query.
        std::unordered_map<std::string, double> weights;
        auto weight = [&](const std::string& term) {
            auto [it, fresh] = weights.try_emplace(term, 0.0);
            if (fresh) {
                const auto& ids = postings.at(term);
                const double df = std::count_if(ids.begin(), ids.end(),
                    [&](int id) { return eligible.count(id); });
                if (df) it->second = tfidf ? 1 + std::log((n + 1) / (df + 1))
                                           : std::log(1 + (n - df + 0.5) / (df + 0.5));
            }
            return it->second;
        };
        double querySquared = 0;
        std::unordered_map<int, LexicalHit> matches;
        for (const auto& term : terms) {
            const auto it = postings.find(term);
            if (it == postings.end()) continue;
            const double idf = weight(term);
            if (!idf) continue;
            if (tfidf) querySquared += idf * idf;
            for (int id : it->second) {
                if (!eligible.count(id)) continue;
                const auto& chunk = chunks.at(id);
                const double tf = chunk.counts.at(term) / (tfidf ? chunk.commonFactor : 1);
                auto& hit = matches[id];
                hit.id = id;
                hit.score += tfidf ? tf * idf * idf
                                   : idf * (2.2 * tf) / (tf + 1.2 * (0.25 + 0.75 * chunk.length / mean));
                hit.terms.push_back(term);
            }
        }
        std::vector<LexicalHit> hits;
        for (auto& [id, hit] : matches) {
            if (tfidf) {
                double passageSquared = 0;
                const auto& chunk = chunks.at(id);
                for (const auto& [term, count] : chunk.counts) {
                    const double value = (count / chunk.commonFactor) * weight(term);
                    passageSquared += value * value;
                }
                if (!querySquared || !passageSquared) continue;
                hit.score = std::min(1.0, hit.score / (std::sqrt(querySquared) * std::sqrt(passageSquared)));
            }
            if (hit.score > 0) hits.push_back(std::move(hit));
        }
        depth = std::min(depth, hits.size());
        std::partial_sort(hits.begin(), hits.begin() + depth, hits.end(), [](const auto& a, const auto& b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        hits.resize(depth);
        return hits;
    }
};

using BM25 = KeywordIndex;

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
    KeywordMethod lexicalMethod = KeywordMethod::BM25;
    int denseRank = 0, lexicalRank = 0, fusedRank = 0;
    Score distance = 0;
    double lexicalScore = 0, rrfScore = 0;
    Terms matchedTerms;
    std::optional<PairScore> pair;
};

// A single list keeps its order. With two lists, each distinct ID contributes
// once per branch. Leave the entire shortlist available until final selection.
inline std::vector<Hit> rank(const std::vector<Neighbor>& dense, const std::vector<LexicalHit>& lexical,
                             KeywordMethod method = KeywordMethod::BM25) {
    std::map<int, Hit> byId;
    int denseRank = 0, lexicalRank = 0;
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
        if (hit.lexicalRank) continue;
        hit.id = row.id;
        hit.lexicalScore = row.score;
        hit.matchedTerms = row.terms;
        hit.lexicalRank = ++lexicalRank;
        hit.rrfScore += 1.0 / (60 + lexicalRank);
    }
    std::vector<Hit> hits;
    for (auto& [id, hit] : byId) {
        hit.lexicalMethod = method;
        hits.push_back(std::move(hit));
    }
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
