/* AVX-512 VNNI integer dots for the D=128 XPv4 engine.
   Build: gcc -O3 -mavx512f -mavx512bw -mavx512vnni -c xp512_d128.c
   vpdpwssd is a signed 16x16 dot-accumulate into int32: the exact same
   integer sum as the AVX2 vpmaddwd path, only 32 lanes wide. */
#include "xp512_d128.h"
#include <immintrin.h>

#define D 128

int32_t xp512_dot_i16_i8_128(const int16_t *q, const int8_t *k) {
    __m512i acc = _mm512_setzero_si512();
    for (int d = 0; d < D; d += 32) {
        __m256i k8 = _mm256_loadu_si256((const __m256i *)(k + d));
        __m512i k16 = _mm512_cvtepi8_epi16(k8);
        __m512i q16 = _mm512_loadu_si512((const void *)(q + d));
        acc = _mm512_dpwssd_epi32(acc, q16, k16);
    }
    return _mm512_reduce_add_epi32(acc);
}

int32_t xp512_box_dot_128(const int16_t *q, const int8_t *neg_mask,
                         const int8_t *L_q, const int8_t *U_q) {
    __m512i acc = _mm512_setzero_si512();
    for (int d = 0; d < D; d += 32) {
        __m256i l8 = _mm256_loadu_si256((const __m256i *)(L_q + d));
        __m256i u8 = _mm256_loadu_si256((const __m256i *)(U_q + d));
        __m256i n8 = _mm256_loadu_si256((const __m256i *)(neg_mask + d));
        __m256i b8 = _mm256_blendv_epi8(u8, l8, n8);
        __m512i b16 = _mm512_cvtepi8_epi16(b8);
        __m512i q16 = _mm512_loadu_si512((const void *)(q + d));
        acc = _mm512_dpwssd_epi32(acc, q16, b16);
    }
    return _mm512_reduce_add_epi32(acc);
}
