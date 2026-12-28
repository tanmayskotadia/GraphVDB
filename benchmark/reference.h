#pragma once

// Independent full sort shared by E1-E3 and the offline benchmark only.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace oracle {
using Point = std::vector<float>;
struct Expected { int id; long double distance; };

inline long double score(const Point& a, const Point& b, const std::string& metric, bool legacy) {
    if (metric == "cosine") {
        auto dot = [](const Point& x, const Point& y) {
            return std::inner_product(x.begin(), x.end(), y.begin(), 0.L,
                                       std::plus<>(), std::multiplies<long double>());
        };
        const auto aa = dot(a, a), bb = dot(b, b);
        if (legacy && (aa < 1e-9L || bb < 1e-9L)) return 1;
        // Equal directions at different scales must give exactly equal scores.
        const auto ab = dot(a, b);
        if (ab == 0) return 1;
        return 1 - std::copysign(1 / std::sqrt((aa * bb) / (ab * ab)), ab);
    }
    long double sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto delta = std::abs(static_cast<long double>(a[i]) - b[i]);
        sum += metric == "euclidean" ? delta * delta : delta;
    }
    return metric == "euclidean" ? std::sqrt(sum) : sum;
}

// Index i in the fixture has ID i+1, even after deletion.
inline std::vector<Expected> reference(const std::vector<Point>& rows, const Point& q,
                                const std::string& metric, int k, int excluded, int deleted, bool legacy = true,
                                const std::vector<std::string>& categories = {},
                                const std::optional<std::string>& category = {}) {
    std::vector<Expected> result;
    for (int id = 1; id <= int(rows.size()); ++id) {
        if (id != excluded && id != deleted && (!category || categories.at(id-1)==*category))
            result.push_back({id, score(q, rows[id-1], metric, legacy)});
    }
    std::sort(result.begin(), result.end(), [](const Expected& a, const Expected& b) {
        if (a.distance == b.distance) return a.id < b.id;
        return a.distance < b.distance;
    });
    if (int(result.size()) > k) result.resize(k);
    return result;
}

} // namespace oracle
