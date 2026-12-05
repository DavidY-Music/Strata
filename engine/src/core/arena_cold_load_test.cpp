// src/core/arena_cold_load_test.cpp - CPU-only unit tests for cold arena load optimizations:
//   (a) Linux O_DIRECT vs buffered vs POSIX_FADV_DONTNEED in load_experts_gguf (packed and padded layouts)
//   (b) Pure-CPU ArenaExpertSource::prewarm_shared_arena: header/pack_hash/kArenaFilled + fast already-filled skip
//   (c) Header, pack_hash, size, and dead-PID mismatch invalidation & clean re-fill
// Zero CUDA calls; cleans up all temporary files in /tmp on exit.
#include "gguf_fixture.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/pinned.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using strata::kernels::cpu::ExpertLayout;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-arena-cold-load-test-" + std::to_string(ns));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream out(p, std::ios::binary);
    out << s;
}

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string prev;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k); cur != nullptr) {
            had = true;
            prev = cur;
        }
#if !defined(_WIN32)
        if (v != nullptr) ::setenv(k, v, 1);
        else ::unsetenv(k);
#endif
    }
    ~EnvGuard() {
#if !defined(_WIN32)
        if (had) ::setenv(key.c_str(), prev.c_str(), 1);
        else ::unsetenv(key.c_str());
#endif
    }
};

struct SharedArenaHeaderView {
    char magic[16];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t arena_bytes;
    uint64_t pack_hash;
    uint64_t reserved[4];
};
static_assert(sizeof(SharedArenaHeaderView) == 72);

bool read_file_bytes(const fs::path& p, uint64_t off, void* dst, size_t n) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    in.seekg((std::streamoff) off);
    in.read(static_cast<char*>(dst), (std::streamsize) n);
    return (size_t) in.gcount() == n;
}

bool patch_file_bytes(const fs::path& p, uint64_t off, const void* src, size_t n) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return false;
    f.seekp((std::streamoff) off);
    f.write(static_cast<const char*>(src), (std::streamsize) n);
    return (bool) f;
}

}  // namespace

int main() {
    using fixture::Tensor;
    constexpr int64_t H = 2560, FF = 640, NE = 4;
    const uint32_t Q4_K = 12, Q5_1 = 7, Q5_K = 13, Q8_0 = 8;

    strata::kernels::cpu::NativeFmt f0, f1;
    std::string err;
    if (!strata::kernels::cpu::native_fmt(Q4_K, Q5_1, H, FF, f0, err) ||
        !strata::kernels::cpu::native_fmt(Q5_K, Q8_0, H, FF, f1, err)) {
        std::fprintf(stderr, "arena_cold_load_test: native_fmt failed: %s\n", err.c_str());
        return 1;
    }

    TempDir tmp;
    const fs::path shard_a = tmp.path / "M-00001-of-00002.gguf";
    const fs::path shard_b = tmp.path / "M-00002-of-00002.gguf";
    // Split layer 1 across shards (gate+up in shard_b, down in shard_a) so both multi-shard
    // and unaligned tensor offsets are tested.
    const std::vector<Tensor> ta = {
        {"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q4_K, 11},
        {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q4_K, 12},
        {"blk.0.ffn_down_exps.weight", {FF, H, NE}, Q5_1, 13},
        {"blk.1.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 23},
    };
    const std::vector<Tensor> tb = {
        {"blk.1.ffn_gate_exps.weight", {H, FF, NE}, Q5_K, 21},
        {"blk.1.ffn_up_exps.weight", {H, FF, NE}, Q5_K, 22},
    };
    const auto wa = fixture::write(shard_a, {}, ta);
    const auto wb = fixture::write(shard_b, {}, tb);
    auto at = [](const fixture::Written& w, size_t i) {
        return std::to_string(w.data_start + w.offsets[i]);
    };

    const uint64_t total = (f0.bytes + f1.bytes) * (uint64_t) NE;
    const fs::path pack = tmp.path / "pack";
    fs::create_directories(pack);
    const std::string native_txt =
        "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
        "[shard | gate,up,down] (n_expert " + std::to_string(NE) + ", total " + std::to_string(total) + ")\n" +
        "0 12 7 0 " + std::to_string(f0.bytes) + " " + at(wa, 0) + " " + at(wa, 1) + " " + at(wa, 2) + "\n" +
        "1 13 8 " + std::to_string(f0.bytes * NE) + " " + std::to_string(f1.bytes) + " " + at(wb, 0) + " " +
        at(wb, 1) + " " + at(wa, 3) + " " + shard_b.filename().string() + "," + shard_b.filename().string() + ",\n";
    write_text(pack / "native_experts.txt", native_txt);

    std::printf("[a] O_DIRECT vs buffered vs POSIX_FADV_DONTNEED in load_experts_gguf\n");
    bool ok = strata::kernels::cpu::expert_layout_load(pack.string(), 2, NE, err);
    check(ok, "expert_layout_load synthetic 2-layer v4 pack" + (ok ? "" : ": " + err));
    if (!ok) return 1;
    const ExpertLayout& L = strata::kernels::cpu::expert_layout();
    ok = strata::core::check_experts_gguf(shard_a.string(), L, err);
    check(ok, "check_experts_gguf validates synthetic shards" + (ok ? "" : ": " + err));
    if (!ok) return 1;

    // Probe whether /tmp supports O_DIRECT natively (informational).
#if defined(__linux__) && defined(O_DIRECT)
    {
        const int probe_fd = ::open(shard_a.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        const bool fs_direct = probe_fd >= 0;
        if (probe_fd >= 0) ::close(probe_fd);
        std::printf("  (info: /tmp O_DIRECT open %s)\n", fs_direct ? "supported" : "not supported - testing fallback");
    }
#endif

    std::vector<uint8_t> buf_out((size_t) L.total, 0xAA);
    std::vector<uint8_t> direct_out((size_t) L.total, 0xBB);
    std::vector<uint8_t> drop_out((size_t) L.total, 0xCC);
    {
        EnvGuard e1("STRATA_ARENA_DIRECT", "0");
        EnvGuard e2("STRATA_ARENA_DROP_CACHE", "0");
        const auto st = strata::core::load_experts_gguf(shard_a.string(), buf_out.data(), L, 4, false);
        check(st.ok && st.bytes == L.total, "buffered load_experts_gguf succeeds (" + std::to_string(st.bytes) + " B)");
    }
    {
        EnvGuard e1("STRATA_ARENA_DIRECT", "1");
        const auto st = strata::core::load_experts_gguf(shard_a.string(), direct_out.data(), L, 4, false);
        check(st.ok && st.bytes == L.total, "STRATA_ARENA_DIRECT=1 load_experts_gguf succeeds");
    }
    {
        EnvGuard e1("STRATA_ARENA_DIRECT", "0");
        EnvGuard e2("STRATA_ARENA_DROP_CACHE", "1");
        const auto st = strata::core::load_experts_gguf(shard_a.string(), drop_out.data(), L, 4, false);
        check(st.ok && st.bytes == L.total, "STRATA_ARENA_DROP_CACHE=1 buffered load_experts_gguf succeeds");
    }
    check(buf_out == direct_out, "O_DIRECT (or fallback) output is bit-identical to buffered");
    check(buf_out == drop_out, "POSIX_FADV_DONTNEED buffered output is bit-identical to buffered");

    // Verify exact byte parity against the raw GGUF shard bytes.
    bool exact = true;
    for (int64_t l = 0; l < 2 && exact; ++l) {
        const auto& fm = L.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.up_off, fm.bytes - fm.down_off};
        const uint64_t at_off[3] = {0, fm.up_off, fm.down_off};
        for (int r = 0; r < 3 && exact; ++r) {
            const fs::path src_p = (l == 1 && r < 2) ? shard_b : shard_a;
            const uint64_t file_off = L.gguf_off[(size_t) (3 * l + r)];
            std::vector<uint8_t> raw((size_t) (per[r] * (uint64_t) NE));
            if (!read_file_bytes(src_p, file_off, raw.data(), raw.size())) {
                exact = false;
                break;
            }
            for (int64_t e = 0; e < NE && exact; ++e) {
                const uint8_t* got = direct_out.data() + L.blob_offset(l, e) + at_off[r];
                const uint8_t* want_p = raw.data() + (uint64_t) e * per[r];
                if (std::memcmp(got, want_p, (size_t) per[r]) != 0) exact = false;
            }
        }
    }
    check(exact, "every scattered expert role matches raw GGUF tensor bytes");

    // Also test PadMap padded destination under O_DIRECT vs buffered.
    {
        strata::core::PadMap pad;
        uint64_t cur = 0;
        for (int64_t l = 0; l < 2; ++l) {
            const uint64_t b = L.blob_bytes(l);
            const uint64_t s = (b + 4095) & ~uint64_t{4095};
            pad.dst_off.push_back(cur);
            pad.blob.push_back(b);
            pad.stride.push_back(s);
            cur += s * (uint64_t) NE;
        }
        pad.total = cur;
        std::vector<uint8_t> p_buf((size_t) pad.total, 0x55);
        std::vector<uint8_t> p_dir((size_t) pad.total, 0x55);
        {
            EnvGuard e1("STRATA_ARENA_DIRECT", "0");
            const auto st = strata::core::load_experts_gguf(shard_a.string(), p_buf.data(), L, 2, false, nullptr, &pad);
            check(st.ok && st.bytes == L.total, "padded buffered load_experts_gguf succeeds");
        }
        {
            EnvGuard e1("STRATA_ARENA_DIRECT", "1");
            const auto st = strata::core::load_experts_gguf(shard_a.string(), p_dir.data(), L, 2, false, nullptr, &pad);
            check(st.ok && st.bytes == L.total, "padded O_DIRECT load_experts_gguf succeeds");
        }
        check(p_buf == p_dir, "padded O_DIRECT output is bit-identical to padded buffered");
    }

#if !defined(_WIN32)
    std::printf("[b] prewarm_shared_arena creation, header/hash/kArenaFilled & fast skip\n");
    const fs::path arena_file = tmp.path / "shared-arena.bin";
    constexpr uint64_t kHeaderBytes = 4096;
    constexpr uint64_t kArenaFilled = ~uint64_t{0};
    const uint64_t expected_arena_bytes = L.total + L.max_blob;
    const uint64_t expected_file_bytes = kHeaderBytes + expected_arena_bytes;

    bool already_filled = true;
    ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
        pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/true, &already_filled);
    check(!ok && !fs::exists(arena_file), "--check on missing file returns false without creating file");

    ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
        pack.string(), shard_a.string(), arena_file.string(), 4, err, /*check_only=*/false, &already_filled);
    check(ok && !already_filled, "prewarm_shared_arena creates & fills shared arena" + (ok ? "" : ": " + err));

    SharedArenaHeaderView hdr{};
    const uint64_t fsz = fs::exists(arena_file) ? (uint64_t) fs::file_size(arena_file) : 0;
    const bool hdr_ok = read_file_bytes(arena_file, 0, &hdr, sizeof hdr);
    check(fsz == expected_file_bytes && hdr_ok &&
              std::memcmp(hdr.magic, "STRATA-ARENA-V1", 16) == 0 &&
              hdr.version == 1 && hdr.header_bytes == kHeaderBytes &&
              hdr.arena_bytes == expected_arena_bytes && hdr.pack_hash != 0 &&
              hdr.reserved[0] == kArenaFilled,
          "shared arena header, size, pack_hash, and kArenaFilled match PinnedArena contract");
    const uint64_t orig_hash = hdr.pack_hash;

    std::vector<uint8_t> arena_payload((size_t) L.total, 0);
    const bool pay_ok = read_file_bytes(arena_file, kHeaderBytes, arena_payload.data(), arena_payload.size());
    check(pay_ok && arena_payload == buf_out, "shared arena payload is bit-identical to load_experts_gguf");

    already_filled = false;
    const auto t_chk0 = std::chrono::steady_clock::now();
    ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
        pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/true, &already_filled);
    const double chk_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_chk0).count() * 1000.0;
    check(ok && already_filled, "--check detects already filled (" + std::to_string(chk_ms) + " ms)");

    already_filled = false;
    const auto t_skip0 = std::chrono::steady_clock::now();
    ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
        pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/false, &already_filled);
    const double skip_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_skip0).count() * 1000.0;
    check(ok && already_filled && skip_ms < 200.0,
          "second prewarm call detects already filled and skips read (" + std::to_string(skip_ms) + " ms)");

    std::printf("[c] Header / pack_hash / size / dead-PID mismatch invalidation & clean re-fill\n");
    // 1. Pack hash mismatch
    {
        const uint64_t bad_hash = orig_hash ^ 0xdeadbeefcafebabeull;
        check(patch_file_bytes(arena_file, offsetof(SharedArenaHeaderView, pack_hash), &bad_hash, sizeof bad_hash),
              "corrupt pack_hash in shared arena header");
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/true, &already_filled);
        check(!ok && err.find("pack hash") != std::string::npos, "--check rejects mismatched pack_hash");
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/false, &already_filled);
        SharedArenaHeaderView hdr2{};
        std::vector<uint8_t> pay2((size_t) L.total, 0);
        const bool r2 = read_file_bytes(arena_file, 0, &hdr2, sizeof hdr2) &&
                        read_file_bytes(arena_file, kHeaderBytes, pay2.data(), pay2.size());
        check(ok && !already_filled && r2 && hdr2.pack_hash == orig_hash && hdr2.reserved[0] == kArenaFilled &&
                  pay2 == buf_out,
              "pack_hash mismatch invalidates and re-fills cleanly");
    }

    // 2. Magic header corruption
    {
        const char bad_magic[16] = "CORRUPT-HEADER!";
        check(patch_file_bytes(arena_file, 0, bad_magic, sizeof bad_magic), "corrupt magic in shared arena header");
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/false, &already_filled);
        SharedArenaHeaderView hdr2{};
        const bool r2 = read_file_bytes(arena_file, 0, &hdr2, sizeof hdr2);
        check(ok && !already_filled && r2 && std::memcmp(hdr2.magic, "STRATA-ARENA-V1", 16) == 0 &&
                  hdr2.pack_hash == orig_hash && hdr2.reserved[0] == kArenaFilled,
              "corrupt header magic invalidates and re-fills cleanly");
    }

    // 3. Size mismatch (truncated file)
    {
        fs::resize_file(arena_file, 128);
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/false, &already_filled);
        SharedArenaHeaderView hdr2{};
        const bool r2 = read_file_bytes(arena_file, 0, &hdr2, sizeof hdr2);
        check(ok && !already_filled && r2 && (uint64_t) fs::file_size(arena_file) == expected_file_bytes &&
                  hdr2.pack_hash == orig_hash && hdr2.reserved[0] == kArenaFilled,
              "truncated shared arena invalidates and re-fills cleanly");
    }

    // 4. Dead loader PID recovery
    {
        const uint64_t dead_pid = 999999999ull;
        check(patch_file_bytes(arena_file, offsetof(SharedArenaHeaderView, reserved), &dead_pid, sizeof dead_pid),
              "set state word to dead loader PID");
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/true, &already_filled);
        check(!ok, "--check reports unfilled for dead loader PID");
        ok = strata::core::ArenaExpertSource::prewarm_shared_arena(
            pack.string(), shard_a.string(), arena_file.string(), 2, err, /*check_only=*/false, &already_filled);
        SharedArenaHeaderView hdr2{};
        const bool r2 = read_file_bytes(arena_file, 0, &hdr2, sizeof hdr2);
        check(ok && !already_filled && r2 && hdr2.reserved[0] == kArenaFilled,
              "dead loader PID is taken over and re-filled cleanly");
    }

    std::printf("[d] Hot-first Phase 1 + on-demand fallback + Phase 2 streaming & kArenaFilled\n");
    {
        const fs::path hf_file = tmp.path / "hot-first-arena.bin";
        EnvGuard e_hf("STRATA_ARENA_HOT_FIRST", "1");
        EnvGuard e_pin("STRATA_ARENA_PIN_GIB", "none");
        EnvGuard e_dir("STRATA_ARENA_DIRECT", "1");

        strata::core::ArenaExpertSource src;
        src.set_gguf(shard_a.string());
        // Mark only 2 experts as hot (one in layer 0, one in layer 1); leave the other 6 for Phase 2 / on-demand.
        const std::vector<std::pair<int32_t, int32_t>> prof = {{0, 1}, {1, 2}, {0, 0}, {1, 3}};
        src.set_hot_first_profile(prof, 2);

        std::string hf_err;
        const bool opened = src.open(pack.string(), 2, NE, 2, hf_err, 0, hf_file.string());
        check(opened && src.is_arena_streaming() && src.bg_reg_pending(),
              "hot-first open succeeds in streaming mode" + (opened ? "" : ": " + hf_err));

        // Verify shared_state is NOT yet kArenaFilled before Phase 2 completes.
        SharedArenaHeaderView hdr_mid{};
        const bool r_mid = read_file_bytes(hf_file, 0, &hdr_mid, sizeof hdr_mid);
        check(r_mid && hdr_mid.reserved[0] != kArenaFilled && hdr_mid.reserved[0] != 0,
              "shared_state stays in-progress (not kArenaFilled) before Phase 2");

        // Verify hot experts are NOT transient and match exact bytes without on-demand reads.
        check(!src.transient(0, 1) && !src.transient(1, 2) && src.transient(0, 3) && src.transient(1, 0),
              "hot experts are non-transient; cold experts report transient before Phase 2");
        const uint8_t* hot0 = src.blob(0, 1);
        const uint8_t* hot1 = src.blob(1, 2);
        const bool hot_match = hot0 != nullptr && hot1 != nullptr &&
                               std::memcmp(hot0, buf_out.data() + L.blob_offset(0, 1), (size_t) L.blob_bytes(0)) == 0 &&
                               std::memcmp(hot1, buf_out.data() + L.blob_offset(1, 2), (size_t) L.blob_bytes(1)) == 0 &&
                               src.on_demand_reads() == 0;
        check(hot_match, "Phase 1 hot experts return bit-exact bytes with zero on-demand reads");

        // On-demand fallback BEFORE Phase 2 starts: copy_blob on cold (0, 3) and blob_at on cold (1, 0).
        std::vector<uint8_t> tmp_copy((size_t) L.blob_bytes(0), 0);
        const bool cb_ok = src.copy_blob(0, 3, tmp_copy.data());
        const uint8_t* cold1 = src.blob_at(1, 0);
        const bool od_match = cb_ok && cold1 != nullptr &&
                              std::memcmp(tmp_copy.data(), buf_out.data() + L.blob_offset(0, 3), (size_t) L.blob_bytes(0)) == 0 &&
                              std::memcmp(cold1, buf_out.data() + L.blob_offset(1, 0), (size_t) L.blob_bytes(1)) == 0 &&
                              src.on_demand_reads() == 2 && !src.transient(0, 3) && !src.transient(1, 0);
        check(od_match, "on-demand copy_blob & blob_at populate cold experts bit-identically");

        // Launch Phase 2 while concurrent reader threads race across all experts.
        src.start_shared_bg_reg();
        std::atomic<bool> race_ok{true};
        std::vector<std::thread> racers;
        for (int t = 0; t < 4; ++t) {
            racers.emplace_back([&, t] {
                for (int iter = 0; iter < 4; ++iter) {
                    for (int64_t l = 0; l < 2; ++l) {
                        for (int64_t e = 0; e < NE; ++e) {
                            const int64_t ee = (e + t) % NE;
                            const uint8_t* p = src.blob(l, ee);
                            if (p == nullptr ||
                                std::memcmp(p, buf_out.data() + L.blob_offset(l, ee), (size_t) L.blob_bytes(l)) != 0) {
                                race_ok.store(false, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : racers) th.join();
        src.wait_hot_stream();
        check(race_ok.load() && !src.hot_stream_active(), "concurrent readers racing Phase 2 read bit-exact bytes");

        // After Phase 2, every expert is non-transient and shared_state == kArenaFilled with bit-exact file payload.
        bool all_nt = true;
        for (int64_t l = 0; l < 2; ++l)
            for (int64_t e = 0; e < NE; ++e)
                if (src.transient(l, e)) all_nt = false;
        SharedArenaHeaderView hdr_done{};
        std::vector<uint8_t> hf_pay((size_t) L.total, 0);
        const bool r_done = read_file_bytes(hf_file, 0, &hdr_done, sizeof hdr_done) &&
                            read_file_bytes(hf_file, kHeaderBytes, hf_pay.data(), hf_pay.size());
        check(all_nt && r_done && hdr_done.reserved[0] == kArenaFilled && hf_pay == buf_out,
              "Phase 2 publishes kArenaFilled and full arena payload matches load_experts_gguf");
        src.close();

        // Closing before Phase 2 completes resets shared_state to 0 so next launch recovers cleanly.
        const fs::path hf_abort = tmp.path / "hot-first-abort.bin";
        strata::core::ArenaExpertSource src_ab;
        src_ab.set_gguf(shard_a.string());
        src_ab.set_hot_first_profile(prof, 1);
        const bool ab_open = src_ab.open(pack.string(), 2, NE, 2, hf_err, 0, hf_abort.string());
        src_ab.close();  // closed without ever completing Phase 2
        SharedArenaHeaderView hdr_ab{};
        const bool r_ab = read_file_bytes(hf_abort, 0, &hdr_ab, sizeof hdr_ab);
        check(ab_open && r_ab && hdr_ab.reserved[0] == 0,
              "early close before Phase 2 completion resets shared_state to 0");
    }
#endif

    std::printf("arena_cold_load_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
