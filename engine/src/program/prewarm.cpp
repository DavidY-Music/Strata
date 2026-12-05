// src/program/prewarm.cpp - standalone CPU-only shared expert arena pre-warmer (zero CUDA calls).
//
// Populates a Linux --shared-expert-arena file (e.g. /dev/shm/strata-expert-arena) on boot or while
// another process owns the GPU, using the exact header, pack_hash, kArenaFilled state word, and expert
// layout that `strata --serve --shared-expert-arena <path>` expects.
//
// Usage:
//   strata-prewarm --pack <dir> [--native <gguf>] --shared-expert-arena <path> [--threads N] [--check] [--help]
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void usage(FILE* out) {
    std::fprintf(
        out,
        "Usage: strata-prewarm --pack <dir> [--native <gguf>] --shared-expert-arena <path> [--threads N] [--check]\n"
        "\n"
        "Pure-CPU shared expert arena pre-warmer (zero CUDA initialization; safe while GPU is busy).\n"
        "\n"
        "Options:\n"
        "  --pack <dir>                  Pack directory containing native_experts.txt or experts.bin (required)\n"
        "  --native <gguf>               First GGUF shard path (required for native packs without experts.bin)\n"
        "  --shared-expert-arena <path>  Target shared arena file, e.g. /dev/shm/strata-expert-arena (required)\n"
        "  --threads <N>                 Reader thread count (default: min(16, hw_concurrency))\n"
        "  --check                       Read-only check: exit 0 if already filled with matching pack hash, else 1\n"
        "  -h, --help                    Show this help and exit\n"
        "\n"
        "Environment:\n"
        "  STRATA_ARENA_DIRECT           1=force O_DIRECT, 0=buffered, unset/auto=O_DIRECT (with buffered fallback)\n"
        "  STRATA_ARENA_DROP_CACHE       1=posix_fadvise(POSIX_FADV_DONTNEED) on buffered reads\n"
        "  STRATA_ARENA_READ_THREADS     Override reader thread count (1..32)\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_dir;
    std::string gguf_path;
    std::string arena_file;
    int threads = 0;
    bool check_only = false;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-prewarm: %s requires a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            usage(stdout);
            return 0;
        } else if (std::strcmp(a, "--pack") == 0) {
            const char* v = need_val(a);
            if (!v) return 2;
            pack_dir = v;
        } else if (std::strcmp(a, "--native") == 0) {
            const char* v = need_val(a);
            if (!v) return 2;
            gguf_path = v;
        } else if (std::strcmp(a, "--shared-expert-arena") == 0) {
            const char* v = need_val(a);
            if (!v) return 2;
            arena_file = v;
        } else if (std::strcmp(a, "--threads") == 0) {
            const char* v = need_val(a);
            if (!v) return 2;
            threads = std::atoi(v);
            if (threads < 1 || threads > 64) {
                std::fprintf(stderr, "strata-prewarm: --threads must be in 1..64 (got %s)\n", v);
                return 2;
            }
        } else if (std::strcmp(a, "--check") == 0) {
            check_only = true;
        } else {
            std::fprintf(stderr, "strata-prewarm: unknown argument: %s\n", a);
            usage(stderr);
            return 2;
        }
    }

    if (pack_dir.empty() || arena_file.empty()) {
        std::fprintf(stderr, "strata-prewarm: --pack and --shared-expert-arena are required\n");
        usage(stderr);
        return 2;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    bool already_filled = false;
    const bool ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
        pack_dir, gguf_path, arena_file, threads, err, check_only, &already_filled);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (!ok) {
        if (check_only) {
            std::fprintf(stderr, "strata-prewarm: not ready: %s\n", err.c_str());
        } else {
            std::fprintf(stderr, "strata-prewarm: error: %s\n", err.c_str());
        }
        return 1;
    }

    if (check_only) {
        std::printf("strata-prewarm: %s is already filled (pack hash matched, %.2f ms)\n",
                    arena_file.c_str(), secs * 1000.0);
        return 0;
    }
    if (already_filled) {
        std::printf("strata-prewarm: %s already filled (pack hash matched; read skipped in %.2f ms)\n",
                    arena_file.c_str(), secs * 1000.0);
        return 0;
    }

    const uint64_t total = strata::kernels::cpu::expert_layout().total;
    const double gib = (double) total / 1073741824.0;
    const double gbps = secs > 0.0 ? gib / secs : 0.0;
    std::printf("strata-prewarm: filled %s (%.2f GiB in %.2f s, %.2f GiB/s)\n",
                arena_file.c_str(), gib, secs, gbps);
    return 0;
}
