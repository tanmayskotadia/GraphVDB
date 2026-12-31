#pragma once

#include "collection_data.h"
#include "../third_party/json.hpp"

namespace collections {
using Json = nlohmann::json;

inline Json parse(const std::string& body) {
    // Reject duplicate object members, even when a key uses a Unicode escape.
    std::vector<std::set<std::string>> keys;
    auto check = [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 32) invalid("body", "JSON nesting too deep");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            invalid("body", "Duplicate JSON field");
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    if (body.find('\0') != std::string::npos) invalid("body", "Unexpected null byte");
    try { return Json::parse(body, check); }
    catch (const Json::exception&) { invalid("body", "Malformed JSON or number outside range"); }
}

inline void fields(const Json& j, std::initializer_list<std::string> allowed) {
    if (!j.is_object()) invalid("body", "Expected a JSON object");
    for (auto it = j.begin(); it != j.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            invalid(it.key(), "Unknown field");
}

inline const Json& required(const Json& j, const char* key) {
    if (!j.contains(key)) invalid(key, std::string("Missing ") + key);
    return j.at(key);
}

inline std::string text(const Json& j, const char* key, bool allowEmpty = false) {
    const auto& value = required(j, key);
    if (!value.is_string()) invalid(key, "Expected text");
    auto s = value.get<std::string>();
    if (!allowEmpty && s.find_first_not_of(" \t\r\n") == std::string::npos)
        invalid(key, "Expected nonempty text");
    return s;
}

inline std::uint64_t number(const Json& j, const char* key, std::uint64_t low = 1,
                            std::uint64_t high = std::numeric_limits<int>::max()) {
    const auto& n = required(j, key);
    if (!n.is_number_unsigned() || n.get<std::uint64_t>() < low || n.get<std::uint64_t>() > high)
        invalid(key, std::string("Invalid integer for ") + key);
    return n.get<std::uint64_t>();
}

inline Version expectedVersion(const Json& j) {
    return {text(j, "instanceId"), number(j, "revision", 0, std::numeric_limits<std::uint64_t>::max())};
}

} // namespace collections
