#pragma once

#include "../backend/vector_engine.h"
#include "../third_party/json.hpp"
#include "reference.h"
#include <fstream>

using Json = nlohmann::json;
using oracle::Point;

inline std::vector<Point> load(const char* file, int count, int dims, const std::string& metric) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const int one = 1;
    if (*reinterpret_cast<const char*>(&one) != 1)
        throw std::runtime_error("Expected a little-endian CPU");
    std::ifstream input(file, std::ios::binary);
    std::vector<Point> rows;
    for (int i = 0; i < count; ++i) {
        Point row(dims);
        if (!input.read(reinterpret_cast<char*>(row.data()), dims * sizeof(float)))
            throw std::runtime_error(std::string("Short input: ") + file);
        validateVector(row, dims);
        if (metric == "cosine" && std::all_of(row.begin(), row.end(), [](float x){return x == 0;}))
            throw std::runtime_error("Zero cosine vector");
        rows.push_back(std::move(row));
    }
    if (input.peek() != EOF) throw std::runtime_error("Unexpected trailing bytes");
    return rows;
}

struct Selection {
    std::vector<std::string> categories;
    std::optional<std::string> category;
    int excluded = 0;
    explicit Selection(const Json& data) {
        if (data.contains("categories")) categories=data.at("categories").get<std::vector<std::string>>();
        else categories.resize(data.at("count").get<size_t>());
        if (data.at("filters").contains("category")) category=data.at("filters").at("category").get<std::string>();
        if (!data.at("excludeId").is_null()) excluded=data.at("excludeId");
    }
};
