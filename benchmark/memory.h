#pragma once

#include "../third_party/json.hpp"
#include <fstream>
#include <sstream>
#include <ctime>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

// Apply the scale worker's limit before loading the dataset. The job handle
// lives for the entire process. Neither path changes the parent process.
inline void limitMemory(size_t bytes) {
    if (!bytes) throw std::runtime_error("Expected a positive memory limit");
#ifdef _WIN32
    HANDLE job=CreateJobObjectW(nullptr,nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    info.ProcessMemoryLimit=bytes;
    if (!job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&info,sizeof(info))
             || !AssignProcessToJobObject(job,GetCurrentProcess()))
        throw std::runtime_error("Cannot set process memory limit");
#elif defined(__linux__)
    struct rlimit limit{};
    if (getrlimit(RLIMIT_AS,&limit)) throw std::runtime_error("Cannot inspect address space limit");
    limit.rlim_cur=std::min(rlim_t(bytes),limit.rlim_cur);
    if (setrlimit(RLIMIT_AS,&limit)) throw std::runtime_error("Cannot set address space limit");
#else
    throw std::runtime_error("Scale benchmarks require Windows or Linux");
#endif
}

inline double cpuSeconds() {
#ifdef _WIN32
    FILETIME created,exited,kernel,user;
    if (!GetProcessTimes(GetCurrentProcess(),&created,&exited,&kernel,&user))
        throw std::runtime_error("Process CPU time unavailable");
    auto ticks=[](FILETIME t) { return (uint64_t(t.dwHighDateTime)<<32) + t.dwLowDateTime; };
    return (ticks(kernel)+ticks(user))*1e-7;
#else
    return double(std::clock())/CLOCKS_PER_SEC;
#endif
}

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
