#pragma once

#include "../json.hpp"
#include <fstream>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

// Peak is the OS high-water mark since this worker started. Capture it
// immediately after the build, before any diagnostic or timed searches.
inline nlohmann::json memoryUsage() {
    nlohmann::json result = {{"residentBytes", nullptr}, {"peakBytes", nullptr}};
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        result["residentBytes"] = counters.WorkingSetSize;
        result["peakBytes"] = counters.PeakWorkingSetSize;
    }
#elif defined(__linux__)
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        std::istringstream input(line);
        std::string key, unit;
        size_t value;
        if (input >> key >> value >> unit && unit == "kB") {
            if (key == "VmRSS:") result["residentBytes"] = value * 1024;
            if (key == "VmHWM:") result["peakBytes"] = value * 1024;
        }
    }
#endif
    return result;
}
