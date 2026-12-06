// tools/vision/own/cpu_kernels_avx512_bf16.cpp - Zen 5 / Sapphire Rapids AVX-512 BF16 (VDPBF16PS) GEMM kernels.
// Compiled with -O3 -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16;
// ONLY called when cpu_avx512_bf16_ok() is true (runtime CPUID leaf 7 subleaf 1 EAX bit 5).
// Strictly isolated from C++ standard library headers (see cpu_tier.h).
#include "cpu_tier.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512BF16__)
#include <immintrin.h>

namespace strata_vit {
namespace {
namespace bf16kn {

constexpr int kMR = 12;
constexpr int kNR = 32;
constexpr int kMaxKC = 256;

inline int kmin(int a, int b) { return b < a ? b : a; }

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &x, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);  // quiet NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

inline void cvt_f32_bf16_impl(const float* src, int n, uint16_t* dst) {
    int k = 0;
    for (; k + 32 <= n; k += 32) {
        const __m512 lo = _mm512_loadu_ps(src + k);
        const __m512 hi = _mm512_loadu_ps(src + k + 16);
        const __m512bh v = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(dst + k, (__m512i) v);
    }
    for (; k + 16 <= n; k += 16) {
        const __m256bh v = _mm512_cvtneps_pbh(_mm512_loadu_ps(src + k));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), (__m256i) v);
    }
    for (; k < n; ++k) dst[k] = f32_to_bf16_rne(src[k]);
}

// Convert MR rows x kc (kc even, <= kMaxKC) of FP32 A into contiguous BF16 pairs `Ap[MR][kc/2]` (as uint32_t).
inline void pack_a_bf16(const float* A, size_t lda, int mr, int kc, uint32_t* Ap) {
    const int kpairs = kc >> 1;
    for (int r = 0; r < mr; ++r) {
        cvt_f32_bf16_impl(A + (size_t) r * lda, kc, reinterpret_cast<uint16_t*>(Ap + (size_t) r * kpairs));
    }
}

// Pack kc rows (kc even, <= kMaxKC) x nc (<= 32) of FP32 B into pair-interleaved BF16 panel `Bp[kc/2][32][2]`
// (as 64 uint16_t per k-pair: cols 0..15 interleaved pairs, then cols 16..31 interleaved pairs).
inline void pack_b_f32_to_bf16(const float* B, size_t ldb, int kc, int nc, uint16_t* Bp) {
    const int kpairs = kc >> 1;
    if (nc == 32) {
        for (int kp = 0; kp < kpairs; ++kp) {
            const float* r0 = B + (size_t) (2 * kp) * ldb;
            const float* r1 = B + (size_t) (2 * kp + 1) * ldb;
            const __m256i lo0 = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(r0));
            const __m256i lo1 = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(r1));
            const __m512i p0 = _mm512_or_si512(_mm512_cvtepu16_epi32(lo0),
                                               _mm512_slli_epi32(_mm512_cvtepu16_epi32(lo1), 16));
            _mm512_storeu_si512(Bp + (size_t) kp * 64, p0);

            const __m256i hi0 = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(r0 + 16));
            const __m256i hi1 = (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(r1 + 16));
            const __m512i p1 = _mm512_or_si512(_mm512_cvtepu16_epi32(hi0),
                                               _mm512_slli_epi32(_mm512_cvtepu16_epi32(hi1), 16));
            _mm512_storeu_si512(Bp + (size_t) kp * 64 + 32, p1);
        }
        return;
    }
    const __mmask16 m_lo = (nc >= 16) ? (__mmask16) 0xffffu : (__mmask16) ((1u << nc) - 1u);
    const __mmask16 m_hi = (nc > 16) ? (__mmask16) ((1u << (nc - 16)) - 1u) : (__mmask16) 0u;
    for (int kp = 0; kp < kpairs; ++kp) {
        const float* r0 = B + (size_t) (2 * kp) * ldb;
        const float* r1 = B + (size_t) (2 * kp + 1) * ldb;
        const __m256i lo0 = (__m256i) _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m_lo, r0));
        const __m256i lo1 = (__m256i) _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m_lo, r1));
        const __m512i p0 = _mm512_or_si512(_mm512_cvtepu16_epi32(lo0),
                                           _mm512_slli_epi32(_mm512_cvtepu16_epi32(lo1), 16));
        _mm512_storeu_si512(Bp + (size_t) kp * 64, p0);

        if (m_hi != 0) {
            const __m256i hi0 = (__m256i) _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m_hi, r0 + 16));
            const __m256i hi1 = (__m256i) _mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m_hi, r1 + 16));
            const __m512i p1 = _mm512_or_si512(_mm512_cvtepu16_epi32(hi0),
                                               _mm512_slli_epi32(_mm512_cvtepu16_epi32(hi1), 16));
            _mm512_storeu_si512(Bp + (size_t) kp * 64 + 32, p1);
        } else {
            _mm512_storeu_si512(Bp + (size_t) kp * 64 + 32, _mm512_setzero_si512());
        }
    }
}

template <int MR>
inline void micro_bf16_32(const uint32_t* Ap, int kpairs, const uint16_t* Bp,
                          float* C, size_t ldc, int init, const float* bias) {
    __m512 acc[MR][2];
    for (int r = 0; r < MR; ++r) {
        for (int c = 0; c < 2; ++c) {
            __m512 v = _mm512_setzero_ps();
            if (init != 0) v = _mm512_loadu_ps(C + (size_t) r * ldc + c * 16);
            if (init != 1 && bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c * 16));
            acc[r][c] = v;
        }
    }
    for (int kp = 0; kp < kpairs; ++kp) {
        const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
        const __m512bh b1 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64 + 32);
        for (int r = 0; r < MR; ++r) {
            const __m512bh a = (__m512bh) _mm512_set1_epi32((int) Ap[(size_t) r * kpairs + kp]);
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, b0);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], a, b1);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm512_storeu_ps(C + (size_t) r * ldc, acc[r][0]);
        _mm512_storeu_ps(C + (size_t) r * ldc + 16, acc[r][1]);
    }
}

template <int MR>
inline void micro_bf16_tail(const uint32_t* Ap, int kpairs, const uint16_t* Bp, int nc,
                            float* C, size_t ldc, int init, const float* bias) {
    const __mmask16 m_lo = (nc >= 16) ? (__mmask16) 0xffffu : (__mmask16) ((1u << nc) - 1u);
    const __mmask16 m_hi = (nc > 16) ? (__mmask16) ((1u << (nc - 16)) - 1u) : (__mmask16) 0u;
    if (m_hi == 0) {
        __m512 acc[MR];
        for (int r = 0; r < MR; ++r) {
            __m512 v = _mm512_setzero_ps();
            if (init != 0) v = _mm512_maskz_loadu_ps(m_lo, C + (size_t) r * ldc);
            if (init != 1 && bias) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m_lo, bias));
            acc[r] = v;
        }
        for (int kp = 0; kp < kpairs; ++kp) {
            const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
            for (int r = 0; r < MR; ++r) {
                const __m512bh a = (__m512bh) _mm512_set1_epi32((int) Ap[(size_t) r * kpairs + kp]);
                acc[r] = _mm512_dpbf16_ps(acc[r], a, b0);
            }
        }
        for (int r = 0; r < MR; ++r) _mm512_mask_storeu_ps(C + (size_t) r * ldc, m_lo, acc[r]);
        return;
    }
    __m512 acc[MR][2];
    for (int r = 0; r < MR; ++r) {
        __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
        if (init != 0) {
            v0 = _mm512_loadu_ps(C + (size_t) r * ldc);
            v1 = _mm512_maskz_loadu_ps(m_hi, C + (size_t) r * ldc + 16);
        }
        if (init != 1 && bias) {
            v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
            v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m_hi, bias + 16));
        }
        acc[r][0] = v0;
        acc[r][1] = v1;
    }
    for (int kp = 0; kp < kpairs; ++kp) {
        const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
        const __m512bh b1 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64 + 32);
        for (int r = 0; r < MR; ++r) {
            const __m512bh a = (__m512bh) _mm512_set1_epi32((int) Ap[(size_t) r * kpairs + kp]);
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, b0);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], a, b1);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm512_storeu_ps(C + (size_t) r * ldc, acc[r][0]);
        _mm512_mask_storeu_ps(C + (size_t) r * ldc + 16, m_hi, acc[r][1]);
    }
}

void run_packed_tile(const float* A, size_t lda, int M, const uint16_t* Bp, int kc, int nc,
                     float* C, size_t ldc, int init, const float* bias) {
    alignas(64) uint32_t Ap[kMR * (kMaxKC / 2)];
    const int kpairs = kc >> 1;
    int r = 0;
    if (nc == kNR) {
        for (; r + kMR <= M; r += kMR) {
            pack_a_bf16(A + (size_t) r * lda, lda, kMR, kc, Ap);
            micro_bf16_32<kMR>(Ap, kpairs, Bp, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r + 4 <= M; r += 4) {
            pack_a_bf16(A + (size_t) r * lda, lda, 4, kc, Ap);
            micro_bf16_32<4>(Ap, kpairs, Bp, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r + 2 <= M; r += 2) {
            pack_a_bf16(A + (size_t) r * lda, lda, 2, kc, Ap);
            micro_bf16_32<2>(Ap, kpairs, Bp, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r < M; ++r) {
            pack_a_bf16(A + (size_t) r * lda, lda, 1, kc, Ap);
            micro_bf16_32<1>(Ap, kpairs, Bp, C + (size_t) r * ldc, ldc, init, bias);
        }
    } else {
        for (; r + kMR <= M; r += kMR) {
            pack_a_bf16(A + (size_t) r * lda, lda, kMR, kc, Ap);
            micro_bf16_tail<kMR>(Ap, kpairs, Bp, nc, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r + 4 <= M; r += 4) {
            pack_a_bf16(A + (size_t) r * lda, lda, 4, kc, Ap);
            micro_bf16_tail<4>(Ap, kpairs, Bp, nc, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r + 2 <= M; r += 2) {
            pack_a_bf16(A + (size_t) r * lda, lda, 2, kc, Ap);
            micro_bf16_tail<2>(Ap, kpairs, Bp, nc, C + (size_t) r * ldc, ldc, init, bias);
        }
        for (; r < M; ++r) {
            pack_a_bf16(A + (size_t) r * lda, lda, 1, kc, Ap);
            micro_bf16_tail<1>(Ap, kpairs, Bp, nc, C + (size_t) r * ldc, ldc, init, bias);
        }
    }
}

template <int MR>
inline void micro_bf16_32_strided(const uint16_t* A_bf16, size_t lda_u16, int kpairs, const uint16_t* Bp,
                                  float* C, size_t ldc, int init, const float* bias) {
    __m512 acc[MR][2];
    for (int r = 0; r < MR; ++r) {
        for (int c = 0; c < 2; ++c) {
            __m512 v = _mm512_setzero_ps();
            if (init != 0) v = _mm512_loadu_ps(C + (size_t) r * ldc + c * 16);
            if (init != 1 && bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c * 16));
            acc[r][c] = v;
        }
    }
    for (int kp = 0; kp < kpairs; ++kp) {
        const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
        const __m512bh b1 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64 + 32);
        for (int r = 0; r < MR; ++r) {
            int pair = 0;
            __builtin_memcpy(&pair, A_bf16 + (size_t) r * lda_u16 + (size_t) (2 * kp), sizeof pair);
            const __m512bh a = (__m512bh) _mm512_set1_epi32(pair);
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, b0);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], a, b1);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm512_storeu_ps(C + (size_t) r * ldc, acc[r][0]);
        _mm512_storeu_ps(C + (size_t) r * ldc + 16, acc[r][1]);
    }
}

template <int MR>
inline void micro_bf16_tail_strided(const uint16_t* A_bf16, size_t lda_u16, int kpairs, const uint16_t* Bp, int nc,
                                    float* C, size_t ldc, int init, const float* bias) {
    const __mmask16 m_lo = (nc >= 16) ? (__mmask16) 0xffffu : (__mmask16) ((1u << nc) - 1u);
    const __mmask16 m_hi = (nc > 16) ? (__mmask16) ((1u << (nc - 16)) - 1u) : (__mmask16) 0u;
    if (m_hi == 0) {
        __m512 acc[MR];
        for (int r = 0; r < MR; ++r) {
            __m512 v = _mm512_setzero_ps();
            if (init != 0) v = _mm512_maskz_loadu_ps(m_lo, C + (size_t) r * ldc);
            if (init != 1 && bias) v = _mm512_add_ps(v, _mm512_maskz_loadu_ps(m_lo, bias));
            acc[r] = v;
        }
        for (int kp = 0; kp < kpairs; ++kp) {
            const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
            for (int r = 0; r < MR; ++r) {
                int pair = 0;
                __builtin_memcpy(&pair, A_bf16 + (size_t) r * lda_u16 + (size_t) (2 * kp), sizeof pair);
                const __m512bh a = (__m512bh) _mm512_set1_epi32(pair);
                acc[r] = _mm512_dpbf16_ps(acc[r], a, b0);
            }
        }
        for (int r = 0; r < MR; ++r) _mm512_mask_storeu_ps(C + (size_t) r * ldc, m_lo, acc[r]);
        return;
    }
    __m512 acc[MR][2];
    for (int r = 0; r < MR; ++r) {
        __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps();
        if (init != 0) {
            v0 = _mm512_loadu_ps(C + (size_t) r * ldc);
            v1 = _mm512_maskz_loadu_ps(m_hi, C + (size_t) r * ldc + 16);
        }
        if (init != 1 && bias) {
            v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
            v1 = _mm512_add_ps(v1, _mm512_maskz_loadu_ps(m_hi, bias + 16));
        }
        acc[r][0] = v0;
        acc[r][1] = v1;
    }
    for (int kp = 0; kp < kpairs; ++kp) {
        const __m512bh b0 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64);
        const __m512bh b1 = (__m512bh) _mm512_loadu_si512(Bp + (size_t) kp * 64 + 32);
        for (int r = 0; r < MR; ++r) {
            int pair = 0;
            __builtin_memcpy(&pair, A_bf16 + (size_t) r * lda_u16 + (size_t) (2 * kp), sizeof pair);
            const __m512bh a = (__m512bh) _mm512_set1_epi32(pair);
            acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, b0);
            acc[r][1] = _mm512_dpbf16_ps(acc[r][1], a, b1);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm512_storeu_ps(C + (size_t) r * ldc, acc[r][0]);
        _mm512_mask_storeu_ps(C + (size_t) r * ldc + 16, m_hi, acc[r][1]);
    }
}

void gemm_bf16_ab_packed_impl(const uint16_t* A_bf16, size_t lda_u16, int M, const uint16_t* B_pk, int K, int N,
                              float* C, size_t ldc, int init, const float* bias) {
    const int kpairs = K >> 1;
    int r = 0;
    if (N == kNR) {
        for (; r + kMR <= M; r += kMR)
            micro_bf16_32_strided<kMR>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, C + (size_t) r * ldc, ldc, init, bias);
        for (; r + 4 <= M; r += 4)
            micro_bf16_32_strided<4>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, C + (size_t) r * ldc, ldc, init, bias);
        for (; r + 2 <= M; r += 2)
            micro_bf16_32_strided<2>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, C + (size_t) r * ldc, ldc, init, bias);
        for (; r < M; ++r)
            micro_bf16_32_strided<1>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, C + (size_t) r * ldc, ldc, init, bias);
    } else {
        for (; r + kMR <= M; r += kMR)
            micro_bf16_tail_strided<kMR>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, N, C + (size_t) r * ldc, ldc, init, bias);
        for (; r + 4 <= M; r += 4)
            micro_bf16_tail_strided<4>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, N, C + (size_t) r * ldc, ldc, init, bias);
        for (; r + 2 <= M; r += 2)
            micro_bf16_tail_strided<2>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, N, C + (size_t) r * ldc, ldc, init, bias);
        for (; r < M; ++r)
            micro_bf16_tail_strided<1>(A_bf16 + (size_t) r * lda_u16, lda_u16, kpairs, B_pk, N, C + (size_t) r * ldc, ldc, init, bias);
    }
}

void gemm_bf16_packed_impl(const float* A, size_t lda, int M, const uint16_t* B_pk, int K, int N,
                           float* C, size_t ldc, int init, const float* bias) {
    // Caller passes a single NR-wide (32-col) panel B_pk of shape [K/2][32][2] (N <= 32, K even).
    for (int k0 = 0; k0 < K; k0 += kMaxKC) {
        const int kc = kmin(kMaxKC, K - k0);
        run_packed_tile(A + k0, lda, M, B_pk + (size_t) k0 * kNR, kc, N, C, ldc, k0 == 0 ? init : 1, bias);
    }
}

void gemm_bf16_f32_impl(const float* A, size_t lda, int M, const float* B, size_t ldb, int K, int N,
                        float* C, size_t ldc, int init, const float* bias) {
    alignas(64) uint16_t Bp[(kMaxKC / 2) * 64];
    for (int j0 = 0; j0 < N; j0 += kNR) {
        const int nc = kmin(kNR, N - j0);
        for (int k0 = 0; k0 < K; k0 += kMaxKC) {
            const int kc = kmin(kMaxKC, K - k0);
            pack_b_f32_to_bf16(B + (size_t) k0 * ldb + j0, ldb, kc, nc, Bp);
            run_packed_tile(A + k0, lda, M, Bp, kc, nc, C + j0, ldc, k0 == 0 ? init : 1, bias ? bias + j0 : nullptr);
        }
    }
}

}  // namespace bf16kn
}  // namespace

void cpu_ops_install_avx512_bf16(CpuOps& ops) {
    ops.cvt_f32_bf16 = bf16kn::cvt_f32_bf16_impl;
    ops.gemm_bf16_ab_packed = bf16kn::gemm_bf16_ab_packed_impl;
    ops.gemm_bf16_packed = bf16kn::gemm_bf16_packed_impl;
    ops.gemm_bf16_f32 = bf16kn::gemm_bf16_f32_impl;
}

}  // namespace strata_vit
#else
namespace strata_vit {
void cpu_ops_install_avx512_bf16(CpuOps&) {}
}  // namespace strata_vit
#endif
