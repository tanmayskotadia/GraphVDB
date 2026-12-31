#pragma once

#include "vector_engine.h"
#include <map>
#include <set>

namespace collections {

struct Error : std::runtime_error {
    int status;
    std::string code, field;
    Error(int status, std::string code, std::string field, const std::string& message)
        : std::runtime_error(message), status(status), code(std::move(code)), field(std::move(field)) {}
};

[[noreturn]] inline void invalid(const std::string& field, const std::string& message) {
    throw Error(400, "invalid_input", field, message);
}

inline void validateMetric(const std::string& metric) {
    try { getDistFn(metric); }
    catch (const std::invalid_argument&) { invalid("metric", "Unsupported metric"); }
}

struct Version {
    // Revisions round-trip through JavaScript numbers in write preconditions.
    static constexpr std::uint64_t maxRevision = (1ULL << 53) - 1;
    std::string instanceId;
    std::uint64_t revision = 0;
};

struct Data : Version {
    CategoryIndex categories;
    int highestId = 0;
    std::uint64_t lastPosition = 0;
    std::map<int, Record> rows;
};
using Snapshot = std::shared_ptr<const Data>;

struct Index;
} // namespace collections
