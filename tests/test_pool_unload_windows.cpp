// Windows only: a host that unloads libstats with FreeLibrary after a PARALLEL batch has started
// the global pool (pool review, "Shutdown and unloading"; PLAN step 5, gate (6) (f)). The pool is a
// function-local static whose destructor joins its workers; under FreeLibrary that destructor runs
// in DLL_PROCESS_DETACH, under the loader lock. The test fails if FreeLibrary does not return
// within the timeout, and ends the process at once in that case, since a normal exit would block on
// the same lock.
//
// Usage: test_pool_unload_windows <plugin.dll> [--no-batch] [--watch <module.dll>] [--cycles N]
//   --no-batch      load and unload without running a batch (the pool is never built): the control
//   --watch NAME    report whether NAME is still loaded after FreeLibrary (stats.dll for the shared
//                   plugin)
//   --cycles N      load, run and unload N times (default 3)
// Exit codes: 0 pass, 1 setup error, 2 batch result wrong, 3 FreeLibrary did not return in time.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
// windows.h first: tlhelp32.h needs its types.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tlhelp32.h>

namespace {

constexpr DWORD kTimeoutMs = 20000;

struct UnloadArgs {
    HMODULE module = nullptr;
    BOOL result = FALSE;
};

DWORD WINAPI unloadThread(LPVOID raw) {
    auto* args = static_cast<UnloadArgs*>(raw);
    args->result = FreeLibrary(args->module);
    return 0;
}

DWORD processThreadCount() {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) {
        return 0;
    }
    DWORD count = 0;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    const DWORD self = GetCurrentProcessId();
    for (BOOL more = Thread32First(snapshot, &entry); more != FALSE;
         more = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID == self) {
            ++count;
        }
    }
    CloseHandle(snapshot);
    return count;
}

double msSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

// One load, optional batch, and FreeLibrary with a timeout. Returns the process exit code for a
// failure, or -1 to go on.
int loadRunUnload(const char* plugin, bool runBatch, const char* watch, int cycle) {
    HMODULE module = LoadLibraryA(plugin);
    if (module == nullptr) {
        std::fprintf(stderr, "LoadLibrary(%s) failed: %lu\n", plugin, GetLastError());
        return 1;
    }
    if (runBatch) {
        using RunBatch = int (*)();
        auto run = reinterpret_cast<RunBatch>(GetProcAddress(module, "libstats_unload_run_batch"));
        if (run == nullptr) {
            std::fprintf(stderr, "GetProcAddress failed: %lu\n", GetLastError());
            return 1;
        }
        const int mismatched = run();
        std::printf("cycle %d: batch mismatched=%d\n", cycle, mismatched);
        if (mismatched != 0) {
            return 2;
        }
    }

    std::printf("cycle %d: threads before FreeLibrary: %lu\n", cycle, processThreadCount());
    // FreeLibrary on a second thread, so this thread can time it out.
    UnloadArgs args;
    args.module = module;
    const auto start = std::chrono::steady_clock::now();
    HANDLE thread = CreateThread(nullptr, 0, unloadThread, &args, 0, nullptr);
    if (thread == nullptr) {
        std::fprintf(stderr, "CreateThread failed: %lu\n", GetLastError());
        return 1;
    }
    const DWORD wait = WaitForSingleObject(thread, kTimeoutMs);
    if (wait != WAIT_OBJECT_0) {
        std::printf("cycle %d: FreeLibrary did not return in %lu ms: HANG\n", cycle, kTimeoutMs);
        std::fflush(stdout);
        TerminateProcess(GetCurrentProcess(), 3);
    }
    CloseHandle(thread);
    std::printf("cycle %d: FreeLibrary returned %d in %.2f ms\n", cycle, args.result,
                msSince(start));
    if (args.result == FALSE) {
        return 1;
    }
    // The module may stay mapped: a thread started with _beginthreadex holds a reference on the
    // module of its thread procedure, so a running pool keeps its own DLL loaded.
    std::printf("cycle %d: plugin after FreeLibrary: %s\n", cycle,
                GetModuleHandleA(plugin) != nullptr ? "still loaded" : "unloaded");
    if (watch != nullptr) {
        std::printf("cycle %d: %s after FreeLibrary: %s\n", cycle, watch,
                    GetModuleHandleA(watch) != nullptr ? "still loaded" : "unloaded");
    }
    std::printf("cycle %d: threads after FreeLibrary: %lu\n", cycle, processThreadCount());
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <plugin.dll> [--no-batch] [--watch <module.dll>] [--cycles N]\n",
                     argv[0]);
        return 1;
    }
    const char* plugin = argv[1];
    bool runBatch = true;
    const char* watch = nullptr;
    int cycles = 3;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-batch") == 0) {
            runBatch = false;
        } else if (std::strcmp(argv[i], "--watch") == 0 && i + 1 < argc) {
            watch = argv[++i];
        } else if (std::strcmp(argv[i], "--cycles") == 0 && i + 1 < argc) {
            cycles = std::max(1, std::atoi(argv[++i]));
        }
    }
    // Several cycles: a host that unloads may load the plugin again and run batches.
    for (int cycle = 1; cycle <= cycles; ++cycle) {
        const int failed = loadRunUnload(plugin, runBatch, watch, cycle);
        if (failed >= 0) {
            return failed;
        }
    }
    std::printf("PASS\n");
    std::fflush(stdout);
    return 0;
}
