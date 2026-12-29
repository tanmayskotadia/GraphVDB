#include "../document_search.h"
#include <iostream>

using namespace retrieval;
using Corpus = std::map<int, std::string>;
const Corpus b1{{1,"graph graph search"}, {2,"graph search query"},
                {3,"sparse search query"}, {4,"near neighbors index"}};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Re-read the eligible text for every query. No postings or cached lengths.
std::vector<LexicalHit> reference(const Corpus& corpus, const std::set<int>& ids,
                                  const std::string& question) {
    const auto terms = queryTerms(question);
    std::map<int, Terms> rows;
    std::map<std::string, size_t> df;
    size_t total = 0;
    for (int id : ids) {
        auto& tokens = rows[id] = tokenize(corpus.at(id));
        total += tokens.size();
        for (const auto& term : std::set<std::string>(tokens.begin(), tokens.end())) ++df[term];
    }
    if (!total) return {};
    const double n = ids.size(), mean = total / n;
    std::vector<LexicalHit> hits;
    for (const auto& [id, tokens] : rows) {
        LexicalHit hit{id, 0, {}};
        for (const auto& word : terms) {
            double tf = std::count(tokens.begin(), tokens.end(), word);
            if (!tf) continue;
            double idf = std::log(1 + (n - df[word] + 0.5) / (df[word] + 0.5));
            hit.score += idf * (2.2 * tf) / (tf + 1.2 * (0.25 + 0.75 * tokens.size() / mean));
            hit.terms.push_back(word);
        }
        if (hit.score > 0) hits.push_back(hit);
    }
    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) {
        if (a.score == b.score) return a.id < b.id;
        return a.score > b.score;
    });
    return hits;
}

void checkPostings() {
    Corpus corpus = b1;
    corpus[5] = "???";
    corpus[6] = "graph 123 - GRAPH extra long row";
    corpus[7] = corpus[2];
    BM25 index;
    std::set<int> live;
    for (auto& [id, text] : corpus) {
        index.insert(id, text);
        live.insert(id);
    }
    int comparisons = 0;
    auto compare = [&](const std::set<int>& eligible) {
        for (auto query : {"gRaph", "123 GRAPH graph search", "query search", "missing", "", "!!"}) {
            auto want = reference(corpus, eligible, query);
            auto got = index.search(query, eligible, eligible.size());
            check(want.size() == got.size(), "postings hit count");
            for (size_t i = 0; i < want.size(); ++i)
                check(want[i].id == got[i].id && want[i].score == got[i].score &&
                      want[i].terms == got[i].terms, "scan and postings disagree");
            ++comparisons;
        }
    };
    compare(live);
    compare({2,3,5,6,7});
    compare({5});
    check(index.search("graph", {2,7}, 1).at(0).id == 2, "BM25 score tie");
    for (int id : {2,6,1,7,5,4,3}) {
        index.remove(id, corpus.at(id));
        live.erase(id);
        compare(live);
    }
    index.insert(8, "graph");
    check(index.search("graph", {8}, 1).at(0).id == 8, "reinsertion after empty");
    std::cout << "PASS 12b " << comparisons << " identical postings and reference results\n";
}

void checkFusion() {
    check(candidateDepth(4,1) == 4 && candidateDepth(100,1) == 20 &&
          candidateDepth(100,8) == 24 && candidateDepth(0,5) == 0, "branch depth");
    BM25 index;
    BruteForce vectors;
    std::set<int> live;
    const std::vector<float> x{5,3,2,4};
    for (const auto& [id, text] : b1) {
        index.insert(id, text);
        vectors.insert(VectorItem{id, "", "", {x[id-1]}});
        live.insert(id);
    }
    auto fuse = [&] {
        auto depth = candidateDepth(live.size(), 1);
        auto dense = vectors.knn({1}, int(depth), euclidean);
        auto words = index.search("graph", live, depth);
        auto hits = rank(dense, words);
        std::cout << "B1 winners " << dense.front().second << " " << words.front().id
                  << " " << hits.front().id << '\n';
        check(dense.front().second == 3 && words.front().id == 1, "B1 branch winners");
        return hits;
    };
    auto hits = fuse();
    check(hits.size() == 4 && hits[0].id == 2 && hits[1].id == 1 &&
          hits[2].id == 3 && hits[3].id == 4, "B1 full shortlist");
    check(hits[0].rrfScore == 2.0/62 && hits[1].rrfScore == 1.0/64 + 1.0/61 &&
          hits[2].rrfScore == 1.0/61 && hits[3].rrfScore == 1.0/63, "B1 unrounded scores");
    vectors.remove(2);
    index.remove(2, b1.at(2));
    live.erase(2);
    check(fuse().front().id == 1, "B1 deletion");
    auto b2 = rank({{0,1},{1,2}}, {{2,1,{}},{3,0.5,{}}});
    check(b2.size() == 3 && b2[0].id == 2 && b2[1].id == 1 && b2[2].id == 3 &&
          !b2[1].bm25Rank && !b2[2].denseRank, "B2 missing branches");
    auto dup = rank({{0,1},{0,1},{1,2}}, {{2,1,{}},{2,1,{}},{3,0.5,{}}});
    check(dup.size() == b2.size(), "B2 duplicate IDs");
    for (size_t i = 0; i < dup.size(); ++i)
        check(dup[i].id == b2[i].id && dup[i].rrfScore == b2[i].rrfScore, "duplicate contribution");
    auto tie = rank({{0,7},{1,3}}, {{3,9,{}},{7,1,{}}});
    check(tie[0].id == 3 && tie[0].rrfScore == tie[1].rrfScore, "equal RRF by ID");
    check(rank({}, {}).empty() && rank({{0,7},{1,3}}, {})[0].id == 7, "empty branch");
    std::cout << "PASS 12d B1, B2, duplicate contributions, tie and empty branches\n";
}

int main() {
    check(tokenize(" ABC-47_x99.0 /caf\xc3\xa9Z") == Terms{"abc","47","x99","0","caf","z"},
          "ASCII case, punctuation, non-ASCII and digits");
    check(queryTerms("42! A+a a 42 0042") == Terms{"42","a","0042"}, "query deduplication");
    check(tokenize("  \t\n!").empty() && tokenize("").empty(), "empty tokens");
    auto hits = reference(b1, {1,2,3,4}, "Graph... GRAPH");
    check(hits.size() == 2 && hits[0].id == 1 && hits[1].id == 2, "B1 lexical order");
    check(std::abs(hits[0].score - 1.375 * std::log(2)) < 1e-14 &&
          std::abs(hits[1].score - std::log(2)) < 1e-14, "B1 hand calculation");
    std::cout << "PASS 12a " << tokenizerVersion << " B1 scores "
              << hits[0].score << " " << hits[1].score << '\n';
    checkPostings();
    checkFusion();
}
