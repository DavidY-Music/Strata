// tools/vision/own/cpu_ops.cpp - the dispatcher of the CPU tower's kernel tiers and the tiers' out-of-line library helpers (ISA-neutral, no special compile flags)
#include "cpu_kernels.h"

#include <cmath>
#include <cstdlib>
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#include <cpuid.h>
#endif

namespace strata_vit {

bool cpu_avx512_bf16_ok() {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    static const bool ok = [] {
        if (!quant::isa_ok(quant::Isa::Avx512)) return false;
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) return false;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        if (eax < 1) return false;
        __cpuid_count(7, 1, eax, ebx, ecx, edx);
        return ((eax >> 5) & 1u) != 0;   // CPUID.(EAX=7,ECX=1):EAX[5] = AVX512_BF16
    }();
    return ok;
#else
    return false;
#endif
}

const CpuOps& cpu_ops(quant::Isa isa) {
    if (isa == quant::Isa::Neon) return quant::isa_ok(quant::Isa::Neon) ? cpu_ops_neon() : cpu_ops_scalar();
    if (isa == quant::Isa::Avx512 && quant::isa_ok(quant::Isa::Avx512)) {
        if (cpu_avx512_bf16_ok()) {
            static const CpuOps ops_bf16 = [] {
                CpuOps t = cpu_ops_avx512();
                cpu_ops_install_avx512_bf16(t);
                return t;
            }();
            return ops_bf16;
        }
        return cpu_ops_avx512();
    }
    if (isa >= quant::Isa::Avx2 && quant::isa_ok(quant::Isa::Avx2)) return cpu_ops_avx2();      // (Neon was handled above: it ranks outside x86)
    if (isa >= quant::Isa::Avx && quant::isa_ok(quant::Isa::Avx)) return cpu_ops_avx();
    if (isa >= quant::Isa::Sse41 && quant::isa_ok(quant::Isa::Sse41)) return cpu_ops_sse41();
    return cpu_ops_scalar();
}

float cpu_tier_expf(float x) { return std::exp(x); }

bool cpu_tier_one_vector_tail() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VIT_CPU_TAIL1"); return !(e && std::atoi(e) == 0); }();
    return on;
}

}  // namespace strata_vit
