#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include "xp512_d128.h"

#define D_DIM     128
#ifndef N_TOK
#define N_TOK     (1u << 20) /* 1,048,576 tokens */
#endif
#define PAGE_SZ   256
#ifndef CHUNK_SZ
#define CHUNK_SZ  16
#endif
#define N_PAGES   (N_TOK / PAGE_SZ)
#define N_CHUNKS  (N_TOK / CHUNK_SZ)
#define DELTA_CUT 5.0f

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t k_mean[D_DIM];
    int8_t v_mean[D_DIM];
    float  scale;
    float  k_sc;
    float  v_sc;
    float  radius;
    float  pad[12];
} XPv4Page128;

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t k_l2[D_DIM];
    int8_t v_l2[D_DIM];
    float  scale;
    float  k_l2_sc;
    float  v_l2_sc;
    float  radius;
} XPv4Chunk128;

typedef struct {
    float q_f32[D_DIM];
    int16_t q_i16[D_DIM];
    int8_t neg_mask[D_DIM];
    float q_s;
    float eps_Q1;
    float q_norm2;
    float inv_sqrt_d;
    int32_t sum_pos_i16;
} Query128;

/* CHUNK_SZ=1: compact per-token metadata. The chunk struct repeats the same
   128-d key four times (box lo, box hi, mean) plus the value; one int8 key and
   one scale hold it, with U_q <= L_q + 1 and the value taken from V_i8/V_sc. */
static int8_t *g_c1_key = NULL;
static float *g_c1_scale = NULL;

static void *xalloc64(size_t bytes) {    size_t aligned = (bytes + 63ULL) & ~63ULL;
    void *p = aligned_alloc(64, aligned);
    if (!p) { fprintf(stderr, "OOM %zu\n", aligned); exit(1); }
    memset(p, 0, aligned);
    return p;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static inline __m256 fast_exp256_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.0f);
    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    __m256 z = _mm256_mul_ps(x, log2e);
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_sub_ps(x, _mm256_mul_ps(n, c1));
    x = _mm256_sub_ps(x, _mm256_mul_ps(n, c2));
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
    ni = _mm256_slli_epi32(ni, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(ni));
}

/* Runtime dispatch: the AVX-512 VNNI kernels return exactly the same integers
   as the AVX2 code below, so enabling them cannot change any metric. */
static int g_avx512 = -1;
static inline int use_avx512(void) {
    if (g_avx512 < 0)
        g_avx512 = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512vnni")) ? 1 : 0;
    return g_avx512;
}

/* INT4 Tier-0: 64 packed bytes per token (byte j holds components j and j+64,
   each nibble offset by +8), plus one scale per token. The accessors return the
   int8 key (unpacking into a stack buffer when needed) and its scale, so every
   call site stays identical between INT8 and INT4. */
static int g_int4 = 0;
static uint8_t *g_K_i4 = NULL, *g_V_i4 = NULL;
static float *g_K4_sc = NULL, *g_V4_sc = NULL;

static void quantize_vec_i4_128(const float *src, uint8_t *dst, float *out_sc) {
    float mx = 0.0f;
    for (int d = 0; d < D_DIM; d++) if (fabsf(src[d]) > mx) mx = fabsf(src[d]);
    float sc = (mx > 0.0f) ? (mx / 7.0f) * (1.0f + 1e-6f) : 1.0f;
    for (int j = 0; j < D_DIM / 2; j++) {
        long a = lrintf(src[j] / sc), b = lrintf(src[j + D_DIM / 2] / sc);
        a = a < -7 ? -7 : (a > 7 ? 7 : a);
        b = b < -7 ? -7 : (b > 7 ? 7 : b);
        dst[j] = (uint8_t)(((a + 8) & 0xF) | (((b + 8) & 0xF) << 4));
    }
    *out_sc = sc;
}
static inline const int8_t *tier0_k(const int8_t *K_i8, uint32_t tok, int8_t *tmp) {
    if (!g_int4) return K_i8 + (size_t)tok * D_DIM;
    const uint8_t *pk = g_K_i4 + (size_t)tok * (D_DIM / 2);
    for (int j = 0; j < D_DIM / 2; j++) { int v = pk[j]; tmp[j] = (int8_t)((v & 0xF) - 8); tmp[j + D_DIM / 2] = (int8_t)(((v >> 4) & 0xF) - 8); }
    return tmp;
}
static inline const int8_t *tier0_v(const int8_t *V_i8, uint32_t tok, int8_t *tmp) {
    if (!g_int4) return V_i8 + (size_t)tok * D_DIM;
    const uint8_t *pv = g_V_i4 + (size_t)tok * (D_DIM / 2);
    for (int j = 0; j < D_DIM / 2; j++) { int v = pv[j]; tmp[j] = (int8_t)((v & 0xF) - 8); tmp[j + D_DIM / 2] = (int8_t)(((v >> 4) & 0xF) - 8); }
    return tmp;
}
static inline float tier0_ksc(const float *K_sc, uint32_t tok) { return g_int4 ? g_K4_sc[tok] : K_sc[tok]; }
static inline float tier0_vsc(const float *V_sc, uint32_t tok) { return g_int4 ? g_V4_sc[tok] : V_sc[tok]; }

static inline int32_t dot_i16_i8_128(const int16_t *q, const int8_t *k) {
    if (use_avx512()) return xp512_dot_i16_i8_128(q, k);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (int d = 0; d < 128; d += 32) {
        __m256i k0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k + d)));
        __m256i k1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k + d + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(k0, _mm256_loadu_si256((const __m256i *)(q + d))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(k1, _mm256_loadu_si256((const __m256i *)(q + d + 16))));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    __m128i s2 = _mm_hadd_epi32(s1, s1);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s2, s2));
}

static inline int32_t ub_box_dot_128(const int16_t *q, const int8_t *neg_mask,
                                     const int8_t *L_q, const int8_t *U_q) {
    if (use_avx512()) return xp512_box_dot_128(q, neg_mask, L_q, U_q);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    for (int d = 0; d < 128; d += 32) {
        __m256i b = _mm256_blendv_epi8(
            _mm256_loadu_si256((const __m256i *)(U_q + d)),
            _mm256_loadu_si256((const __m256i *)(L_q + d)),
            _mm256_loadu_si256((const __m256i *)(neg_mask + d)));
        __m256i k_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
        __m256i k_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(k_lo, _mm256_loadu_si256((const __m256i *)(q + d))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(k_hi, _mm256_loadu_si256((const __m256i *)(q + d + 16))));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    __m128i s2 = _mm_hadd_epi32(s1, s1);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s2, s2));
}

static inline float fp32_dot_128(const float *a, const float *b) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int d = 0; d < 128; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    __m128 s2 = _mm_hadd_ps(s1, s1);
    return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
}

static inline void accum_i8_vec_128(float *out, const int8_t *v_i8, float coeff) {
    __m256 c = _mm256_set1_ps(coeff);
    for (int d = 0; d < 128; d += 8) {
        __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(v_i8 + d))));
        __m256 o = _mm256_loadu_ps(out + d);
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(vf, c, o));
    }
}
static inline void accum_f32_vec_128(float *out, const float *v, float coeff) {
    __m256 c = _mm256_set1_ps(coeff);
    for (int d = 0; d < 128; d += 8)
        _mm256_storeu_ps(out + d, _mm256_fmadd_ps(_mm256_loadu_ps(v + d), c, _mm256_loadu_ps(out + d)));
}

static void prepare_query128(Query128 *qq, const float *q) {
    qq->inv_sqrt_d = 1.0f / sqrtf((float)D_DIM);
    float q_max = 0.0f, norm2_sq = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        qq->q_f32[d] = q[d];
        float a = fabsf(q[d]);
        if (a > q_max) q_max = a;
        norm2_sq += q[d] * q[d];
    }
    qq->q_s = (q_max > 0.0f) ? (q_max / 32767.0f) * (1.0f + 1e-6f) : 1.0f;
    qq->q_norm2 = sqrtf(norm2_sq) * (1.0f + 1e-6f);
    float eps = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(q[d] / qq->q_s);
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        qq->q_i16[d] = (int16_t)v;
        qq->neg_mask[d] = (v < 0) ? (int8_t)-1 : (int8_t)0;
        eps += fabsf(q[d] - (float)v * qq->q_s);
    }
    qq->eps_Q1 = eps * (1.0f + 1e-6f);
    int32_t sp = 0;
    for (int d = 0; d < D_DIM; d++) if (qq->q_i16[d] > 0) sp += qq->q_i16[d];
    qq->sum_pos_i16 = sp;
}

static inline float eval_ub128(const Query128 *qq, const int8_t *L_q, const int8_t *U_q, float sc,
                               const int8_t *mu_q, float k_sc, float radius) {
    int32_t d_box = ub_box_dot_128(qq->q_i16, qq->neg_mask, L_q, U_q);
    float ub_box = ((float)d_box * qq->q_s * sc + 127.0f * qq->eps_Q1 * sc) * qq->inv_sqrt_d;
    int32_t d_mu = dot_i16_i8_128(qq->q_i16, mu_q);
    float ub_ball = ((float)d_mu * qq->q_s * k_sc + 127.0f * qq->eps_Q1 * k_sc + qq->q_norm2 * radius) * qq->inv_sqrt_d;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static inline float eval_mean_score128(const Query128 *qq, const int8_t *mu_q, float k_sc) {
    return (float)dot_i16_i8_128(qq->q_i16, mu_q) * qq->q_s * k_sc * qq->inv_sqrt_d;
}

static void quantize_vec_128(const float *src, int8_t *dst, float *out_sc) {
    float mx = 0.0f;
    for (int d = 0; d < D_DIM; d++) if (fabsf(src[d]) > mx) mx = fabsf(src[d]);
    float sc = (mx > 0.0f) ? (mx / 127.0f) * (1.0f + 1e-6f) : 1.0f;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(src[d] / sc);
        dst[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    *out_sc = sc;
}

static void build_xpv4_128(const float *K_fp32, const float *V_fp32,
                           int8_t *K_i8, int8_t *V_i8, float *K_sc, float *V_sc,
                           XPv4Page128 *pages, XPv4Chunk128 *chunks)
{
#if CHUNK_SZ == 1
    if (!g_c1_key) {
        g_c1_key = xalloc64((size_t)N_TOK * D_DIM);
        g_c1_scale = xalloc64((size_t)N_TOK * sizeof(float));
    }
#endif
    #pragma omp parallel for schedule(static)
    for (uint32_t t = 0; t < N_TOK; t++) {
        if (g_int4) {
            quantize_vec_i4_128(K_fp32 + (size_t)t * D_DIM, g_K_i4 + (size_t)t * (D_DIM / 2), &g_K4_sc[t]);
            quantize_vec_i4_128(V_fp32 + (size_t)t * D_DIM, g_V_i4 + (size_t)t * (D_DIM / 2), &g_V4_sc[t]);
        } else {
            quantize_vec_128(K_fp32 + (size_t)t * D_DIM, K_i8 + (size_t)t * D_DIM, &K_sc[t]);
            quantize_vec_128(V_fp32 + (size_t)t * D_DIM, V_i8 + (size_t)t * D_DIM, &V_sc[t]);
        }
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        XPv4Chunk128 tmpck;
        XPv4Chunk128 *ck = chunks ? &chunks[g] : &tmpck;        float kmin[D_DIM], kmax[D_DIM], kmean[D_DIM] = {0}, vmean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float abs_max = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = K_fp32 + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            const float *v = V_fp32 + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > abs_max) abs_max = fabsf(k[d]);
                kmean[d] += k[d]; vmean[d] += v[d];
            }
        }
        ck->scale = (abs_max > 0.0f) ? (abs_max / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / ck->scale), uq = (long)ceilf(kmax[d] / ck->scale);
            ck->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            ck->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            kmean[d] *= (1.0f / CHUNK_SZ); vmean[d] *= (1.0f / CHUNK_SZ);
        }
        quantize_vec_128(kmean, ck->k_l2, &ck->k_l2_sc);
        quantize_vec_128(vmean, ck->v_l2, &ck->v_l2_sc);
        float max_r2 = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = K_fp32 + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            float r2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float diff = k[d] - (float)ck->k_l2[d] * ck->k_l2_sc; r2 += diff * diff; }
            if (r2 > max_r2) max_r2 = r2;
        }
        ck->radius = sqrtf(max_r2) * (1.0f + 1e-6f);
#if CHUNK_SZ == 1
        memcpy(g_c1_key + (size_t)g * D_DIM, ck->L_q, D_DIM);
        g_c1_scale[g] = ck->scale;
#endif
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < N_PAGES; p++) {
        XPv4Page128 *pg = &pages[p];
        float kmin[D_DIM], kmax[D_DIM], kmean[D_DIM] = {0}, vmean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float abs_max = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            const float *v = V_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > abs_max) abs_max = fabsf(k[d]);
                kmean[d] += k[d]; vmean[d] += v[d];
            }
        }
        pg->scale = (abs_max > 0.0f) ? (abs_max / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / pg->scale), uq = (long)ceilf(kmax[d] / pg->scale);
            pg->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            pg->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            kmean[d] *= (1.0f / PAGE_SZ); vmean[d] *= (1.0f / PAGE_SZ);
        }
        quantize_vec_128(kmean, pg->k_mean, &pg->k_sc);
        quantize_vec_128(vmean, pg->v_mean, &pg->v_sc);
        float max_r2 = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float d2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - (float)pg->k_mean[d] * pg->k_sc; d2 += df * df; }
            if (d2 > max_r2) max_r2 = d2;
        }
        pg->radius = sqrtf(max_r2) * (1.0f + 1e-6f);
    }
}

typedef struct { float score; uint32_t page; } PageCandidate;

/* ---- ellipsoid (Mahalanobis) page bound, diagonal metric ----
   For members x of a page with mean mu and per-dim std sigma:
     <q, x-mu> = sum_d (q_d sigma_d) * ((x_d-mu_d)/sigma_d)
               <= ||diag(sigma) q|| * ||diag(1/sigma)(x-mu)||
   and the second factor is at most R_M = max_t ||diag(1/sigma)(x_t-mu)||.
   Both factors are computed exactly from the tokens, so the bound is valid. */
static float *g_pmu = NULL, *g_psig = NULL, *g_prm = NULL;
static int g_ell_on = 0;

static inline float ub_ell_128(const Query128 *qq, uint32_t p) {
    const float *mu = g_pmu + (size_t)p * D_DIM, *sg = g_psig + (size_t)p * D_DIM;
    float d = 0.0f, v = 0.0f;
    for (int i = 0; i < D_DIM; i++) {
        float qd = qq->q_f32[i];
        d += qd * mu[i];
        float t = qd * sg[i];
        v += t * t;
    }
    return (d + sqrtf(v) * g_prm[p]) * qq->inv_sqrt_d;
}


static void build_ellipsoid(const float *K_fp32) {
    g_pmu = xalloc64((size_t)N_PAGES * D_DIM * sizeof(float));
    g_psig = xalloc64((size_t)N_PAGES * D_DIM * sizeof(float));
    g_prm = xalloc64((size_t)N_PAGES * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < N_PAGES; p++) {
        float *mu = g_pmu + (size_t)p * D_DIM, *sg = g_psig + (size_t)p * D_DIM;
        for (int d = 0; d < D_DIM; d++) mu[d] = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) mu[d] += k[d];
        }
        for (int d = 0; d < D_DIM; d++) mu[d] *= (1.0f / PAGE_SZ);
        for (int d = 0; d < D_DIM; d++) sg[d] = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - mu[d]; sg[d] += df * df; }
        }
        float floor_sig = 1e-6f;
        for (int d = 0; d < D_DIM; d++) {
            sg[d] = sqrtf(sg[d] * (1.0f / PAGE_SZ));
            if (sg[d] < floor_sig) sg[d] = floor_sig;
        }
        float rm2 = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_fp32 + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float m2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float t = (k[d] - mu[d]) / sg[d]; m2 += t * t; }
            if (m2 > rm2) rm2 = m2;
        }
        g_prm[p] = sqrtf(rm2) * (1.0f + 1e-6f);
    }
}


/* ---- hierarchical AABB over pages (k-d tree of pages) ----
   Each node stores the same stats as a page (box + mean + radius) for the whole
   token range it covers. Built bottom-up from the page stats, which keeps it
   exact-but-conservative: a node box is the union of its children's boxes and a
   node radius is max(radius_c + ||mean_c - mean_node||). */
typedef struct {
    XPv4Page128 *nodes;
    int *left, *right;
    uint32_t *lo, *hi;
    int count;
} PageTree;
static PageTree g_tree;
static int g_tree_on = 0;
static float g_cut = 21.0f;
static float g_far = 5.0f;
static uint8_t *g_page_pruned = NULL;

static int tree_build_rec(PageTree *tr, uint32_t lo, uint32_t hi, const XPv4Page128 *pages) {
    int id = tr->count++;
    tr->lo[id] = lo; tr->hi[id] = hi;
    XPv4Page128 *nd = &tr->nodes[id];
    if (hi - lo == 1) {
        *nd = pages[lo];
        tr->left[id] = tr->right[id] = -1;
        return id;
    }
    uint32_t mid = lo + (hi - lo) / 2;
    int l = tree_build_rec(tr, lo, mid, pages);
    int r = tree_build_rec(tr, mid, hi, pages);
    tr->left[id] = l; tr->right[id] = r;
    const XPv4Page128 *A = &tr->nodes[l], *B = &tr->nodes[r];
    float nA = (float)(tr->hi[l] - tr->lo[l]) * PAGE_SZ, nB = (float)(tr->hi[r] - tr->lo[r]) * PAGE_SZ;
    float mn[D_DIM], mx[D_DIM], mu[D_DIM], dA = 0.0f, dB = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        float a_lo = (float)A->L_q[d] * A->scale, a_hi = (float)A->U_q[d] * A->scale;
        float b_lo = (float)B->L_q[d] * B->scale, b_hi = (float)B->U_q[d] * B->scale;
        mn[d] = fminf(a_lo, b_lo); mx[d] = fmaxf(a_hi, b_hi);
        float ma = (float)A->k_mean[d] * A->k_sc, mb = (float)B->k_mean[d] * B->k_sc;
        mu[d] = (nA * ma + nB * mb) / (nA + nB);
        float da = ma - mu[d], db = mb - mu[d];
        dA += da * da; dB += db * db;
    }
    dA = sqrtf(dA); dB = sqrtf(dB);
    float amax = 0.0f;
    for (int d = 0; d < D_DIM; d++) { amax = fmaxf(amax, fabsf(mn[d])); amax = fmaxf(amax, fabsf(mx[d])); }
    nd->scale = (amax > 0.0f) ? (amax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
    for (int d = 0; d < D_DIM; d++) {
        long lq = (long)floorf(mn[d] / nd->scale), uq = (long)ceilf(mx[d] / nd->scale);
        nd->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
        nd->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
    }
    float mmax = 0.0f;
    for (int d = 0; d < D_DIM; d++) mmax = fmaxf(mmax, fabsf(mu[d]));
    float s_mu = (mmax > 0.0f) ? (mmax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
    nd->k_sc = s_mu;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(mu[d] / s_mu);
        nd->k_mean[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    nd->radius = fmaxf((float)A->radius + dA, (float)B->radius + dB) * (1.0f + 1e-6f);
    return id;
}

static void tree_build(const XPv4Page128 *pages) {
    g_tree.nodes = xalloc64((size_t)(2 * N_PAGES) * sizeof(XPv4Page128));
    g_tree.left = malloc((size_t)(2 * N_PAGES) * sizeof(int));
    g_tree.right = malloc((size_t)(2 * N_PAGES) * sizeof(int));
    g_tree.lo = malloc((size_t)(2 * N_PAGES) * sizeof(uint32_t));
    g_tree.hi = malloc((size_t)(2 * N_PAGES) * sizeof(uint32_t));
    g_tree.count = 0;
    tree_build_rec(&g_tree, 0, N_PAGES, pages);
}

/* Mark every page whose ancestor bound is already below the cutoff. The page
   loop still applies its own bound, so this can only skip work, never change
   which chunks are opened... unless a node bound is tighter than a descendant
   page bound, which is measured, not assumed. */
static int tree_prune_pass(int B, const Query128 *qq, const float *m_best, float dscale_ref, uint8_t *pruned) {
    int P = (int)N_PAGES, cnt = 0;
    for (int b = 0; b < B; b++) {
        uint8_t *pr = pruned + (size_t)b * P;
        memset(pr, 0, (size_t)P);
        float rel = fminf(fmaxf(fabsf(m_best[b]) / dscale_ref, 0.02f), 1.0f);
        float thr = m_best[b] - g_cut * rel;
        int stack[128], sp = 0;
        stack[sp++] = 0;
        while (sp) {
            int id = stack[--sp];
            const XPv4Page128 *nd = &g_tree.nodes[id];
            float ub = eval_ub128(&qq[b], nd->L_q, nd->U_q, nd->scale, nd->k_mean, nd->k_sc, nd->radius);
            if (ub < thr) {
                for (uint32_t p = g_tree.lo[id]; p < g_tree.hi[id]; p++) pr[p] = 1;
                continue;
            }
            if (g_tree.left[id] >= 0) { stack[sp++] = g_tree.left[id]; stack[sp++] = g_tree.right[id]; }
        }
        for (int p = 0; p < P; p++) cnt += pr[p];
    }
    return cnt;
}


static inline float page_ub_128(const Query128 *qq, const XPv4Page128 *pg, uint32_t p) {
    float ub = eval_ub128(qq, pg->L_q, pg->U_q, pg->scale, pg->k_mean, pg->k_sc, pg->radius);
    if (g_ell_on) { float e = ub_ell_128(qq, p); if (e < ub) ub = e; }
    return ub;
}

static void xpv4_128_batch(
    int B, const float *Q_batch,
    const int8_t *K_i8, const int8_t *V_i8, const float *K_sc, const float *V_sc,
    const float *K_fp32, const float *V_fp32,
    const XPv4Page128 *pages, const XPv4Chunk128 *chunks,
    float *out_V, uint32_t *out_arg, float *out_logZ, uint64_t *out_ck_opened)
{
    Query128 qq[16];
    for (int b = 0; b < B; b++) prepare_query128(&qq[b], Q_batch + b * D_DIM);

    float m_best[16];
    uint32_t arg_best[16];
    float g_acc[16][D_DIM];
    uint64_t total_ck = 0;

    for (int b = 0; b < B; b++) {
        m_best[b] = -FLT_MAX;
        arg_best[b] = 0;
        memset(g_acc[b], 0, sizeof(g_acc[b]));
    }
    float dscale_ref = getenv("DSCALE") ? (float)atof(getenv("DSCALE")) : 10.0f;
    float band = getenv("BAND") ? (float)atof(getenv("BAND")) : 0.0f;
    g_cut = getenv("CUT") ? (float)atof(getenv("CUT")) : 21.0f;
    g_far = getenv("FAR") ? (float)atof(getenv("FAR")) : 5.0f;
    g_page_pruned = calloc((size_t)B * N_PAGES, 1);

    int nth = omp_get_max_threads();
    PageCandidate (*top8_local)[16][8] = calloc((size_t)nth, sizeof(*top8_local));
    float (*t_gl)[16] = calloc((size_t)nth, sizeof(*t_gl));
    float (*t_acc)[16][D_DIM] = calloc((size_t)nth, sizeof(*t_acc));
    float (*t_l0max)[16] = calloc((size_t)nth, sizeof(*t_l0max));
    uint32_t (*t_l0arg)[16] = calloc((size_t)nth, sizeof(*t_l0arg));
    PageCandidate global_top8[16][8];
    for (int b = 0; b < B; b++)
        for (int k = 0; k < 8; k++) { global_top8[b][k].score = -FLT_MAX; global_top8[b][k].page = 0; }

    #pragma omp parallel reduction(+:total_ck)
    {
        int tid = omp_get_thread_num();
        for (int b = 0; b < B; b++) {
            t_gl[tid][b] = 0.0f;
            t_l0max[tid][b] = -FLT_MAX; t_l0arg[tid][b] = 0;
            for (int k = 0; k < 8; k++) { top8_local[tid][b][k].score = -FLT_MAX; top8_local[tid][b][k].page = 0; }
        }

        #pragma omp for schedule(static)
        for (uint32_t p = 0; p < N_PAGES; p++) {
            const XPv4Page128 *pg = &pages[p];
            for (int b = 0; b < B; b++) {
                float ub = page_ub_128(&qq[b], pg, p);
                if (ub > top8_local[tid][b][7].score) {
                    int pos = 7;
                    while (pos > 0 && ub > top8_local[tid][b][pos - 1].score) {
                        top8_local[tid][b][pos] = top8_local[tid][b][pos - 1]; pos--;
                    }
                    top8_local[tid][b][pos].score = ub; top8_local[tid][b][pos].page = p;
                }
            }
        }

        #pragma omp single
        {
            for (int t = 0; t < nth; t++) {
                for (int b = 0; b < B; b++) {
                    for (int k = 0; k < 8; k++) {
                        float sc = top8_local[t][b][k].score;
                        if (sc > global_top8[b][7].score) {
                            int pos = 7;
                            while (pos > 0 && sc > global_top8[b][pos - 1].score) {
                                global_top8[b][pos] = global_top8[b][pos - 1]; pos--;
                            }
                            global_top8[b][pos] = top8_local[t][b][k];
                        }
                    }
                }
            }
            for (int b = 0; b < B; b++) {
                for (int k = 0; k < 8; k++) {
                    if (global_top8[b][k].score == -FLT_MAX) continue;
                    uint32_t p = global_top8[b][k].page;
                    uint32_t base = p * PAGE_SZ;
                    for (uint32_t i = 0; i < PAGE_SZ; i++) {
                        uint32_t tok = base + i;
                        int8_t ktmp[D_DIM];
                        float s = (float)dot_i16_i8_128(qq[b].q_i16, tier0_k(K_i8, tok, ktmp))
                                  * qq[b].q_s * tier0_ksc(K_sc, tok) * qq[b].inv_sqrt_d;
                        if (s > m_best[b]) { m_best[b] = s; arg_best[b] = tok; }
                    }
                }
            }
#ifdef DBG
            if (getenv("DBG") && B == 1) {
                for (int k = 0; k < 2; k++) {
                    int p = global_top8[0][k].page; const XPv4Page128 *pg = &pages[p];
                    int32_t d_box = ub_box_dot_128(qq[0].q_i16, qq[0].neg_mask, pg->L_q, pg->U_q);
                    float ub_box = ((float)d_box * qq[0].q_s * pg->scale + 127.0f * qq[0].eps_Q1 * pg->scale) * qq[0].inv_sqrt_d;
                    int32_t d_mu = dot_i16_i8_128(qq[0].q_i16, pg->k_mean);
                    float ub_ball = ((float)d_mu * qq[0].q_s * pg->k_sc + 127.0f * qq[0].eps_Q1 * pg->k_sc + qq[0].q_norm2 * pg->radius) * qq[0].inv_sqrt_d;
                    fprintf(stderr, "[dbg] m_best=%.4f thresh=%.4f page%d ub_box=%.3f ub_ball=%.3f (radius=%.2f qnorm2=%.3f)\n",
                            m_best[0], m_best[0]-DELTA_CUT, p, ub_box, ub_ball, pg->radius, qq[0].q_norm2);
                }
            }
#endif
        }

        #pragma omp single
        {
            if (g_tree_on) {
                uint8_t *pr = calloc((size_t)B * N_PAGES, 1);
                int cnt = tree_prune_pass(B, qq, m_best, dscale_ref, pr);
                memcpy(g_page_pruned, pr, (size_t)B * N_PAGES);
                free(pr);
                fprintf(stderr, "[tree] pages pruned by ancestors: %d / %d\n", cnt, B * (int)N_PAGES);
            }
        }

        #pragma omp for schedule(dynamic, 16)
        for (uint32_t p = 0; p < N_PAGES; p++) {
            const XPv4Page128 *pg = &pages[p];
            uint32_t active_mask = 0, force_exact = 0;
            for (int b = 0; b < B; b++) {
                if (g_tree_on && g_page_pruned[(size_t)b * N_PAGES + p]) continue;
                float ub = page_ub_128(&qq[b], pg, p);
                float relb = fminf(fmaxf(fabsf(m_best[b]) / dscale_ref, 0.02f), 1.0f);
                float diff = m_best[b] - ub;
                if (diff > g_cut * relb) continue;
                if (diff > (DELTA_CUT + 7.0f) * relb) {
                    if (diff < (DELTA_CUT + 7.0f + band) * relb) {
                        force_exact |= (1u << b);
                        active_mask |= (1u << b);
                    } else {
                        float ms = eval_mean_score128(&qq[b], pg->k_mean, pg->k_sc);
                        float w = 256.0f * expf(ms - m_best[b]);
#ifdef DIAG_PAGE
                        /* exact page accumulation: log-sum-exp over the 256 keys
                           and their exact FP32 values, instead of the page mean */
                        {
                            float mx = -FLT_MAX;
                            for (uint32_t i = 0; i < PAGE_SZ; i++) {
                                float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)(p * PAGE_SZ + i) * D_DIM) * qq[b].inv_sqrt_d;
                                if (s > mx) mx = s;
                            }
                            double se = 0;
                            for (uint32_t i = 0; i < PAGE_SZ; i++) {
                                float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)(p * PAGE_SZ + i) * D_DIM) * qq[b].inv_sqrt_d;
                                se += exp((double)(s - mx));
                            }
                            w = expf((mx + (float)log(se)) - m_best[b]);
                            float acc[D_DIM] = {0};
                            for (uint32_t i = 0; i < PAGE_SZ; i++) {
                                float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)(p * PAGE_SZ + i) * D_DIM) * qq[b].inv_sqrt_d;
                                float wi = expf(s - mx);
                                accum_f32_vec_128(acc, V_fp32 + (size_t)(p * PAGE_SZ + i) * D_DIM, wi);
                            }
                            float ise = (float)(1.0 / se);
                            for (int d = 0; d < D_DIM; d++) acc[d] *= ise;
                            accum_f32_vec_128(t_acc[tid][b], acc, w);
                        }
#else
                        t_gl[tid][b] += w;
                        accum_i8_vec_128(t_acc[tid][b], pg->v_mean, w * pg->v_sc);
#endif
                    }
                    continue;
                }
                active_mask |= (1u << b);
            }
            if (!active_mask) continue;

            for (uint32_t c_rel = 0; c_rel < PAGE_SZ / CHUNK_SZ; c_rel++) {
                uint32_t g = p * (PAGE_SZ / CHUNK_SZ) + c_rel;
#if !(CHUNK_SZ == 1 && defined(XP_FP32_RERANK))
                const XPv4Chunk128 *ck = &chunks[g];
#endif
                uint32_t m_ck = active_mask;
                while (m_ck) {
                    int b = __builtin_ctz(m_ck);
                    m_ck &= (m_ck - 1);
#if CHUNK_SZ == 1 && defined(XP_FP32_RERANK)
                    /* one token per chunk: the bound IS the exact score and the
                       metadata is one int8 key + scale (U_q <= L_q + 1, the
                       value is V_i8/V_sc), instead of four 128-d vectors */
                    uint32_t tok1 = g;
                    const int8_t *kq = g_c1_key + (size_t)tok1 * D_DIM;
                    float sc1 = g_c1_scale[tok1];
                    float relb1 = fminf(fmaxf(fabsf(m_best[b]) / dscale_ref, 0.02f), 1.0f);
                    int32_t d1 = dot_i16_i8_128(qq[b].q_i16, kq);
                    float ub1 = ((float)(d1 + qq[b].sum_pos_i16) * qq[b].q_s * sc1
                                 + 127.0f * qq[b].eps_Q1 * sc1) * qq[b].inv_sqrt_d;
                    if (!(force_exact & (1u << b)) && ub1 < m_best[b] - g_far * relb1) {
                        float ms = (float)d1 * qq[b].q_s * sc1 * qq[b].inv_sqrt_d;
                        float w1 = expf(ms - m_best[b]);
                        t_gl[tid][b] += w1;
                        int8_t vtmp[D_DIM];
                        accum_i8_vec_128(t_acc[tid][b], tier0_v(V_i8, tok1, vtmp), w1 * tier0_vsc(V_sc, tok1));
                        continue;
                    }
                    float s1 = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)tok1 * D_DIM) * qq[b].inv_sqrt_d;
                    float w1 = expf(s1 - m_best[b]);
                    total_ck++;
                    if (s1 > t_l0max[tid][b]) { t_l0max[tid][b] = s1; t_l0arg[tid][b] = tok1; }
                    t_gl[tid][b] += w1;
#ifdef VAL_I8
                    int8_t vtmp[D_DIM];
                    accum_i8_vec_128(t_acc[tid][b], tier0_v(V_i8, tok1, vtmp), w1 * tier0_vsc(V_sc, tok1));
#else
                    accum_f32_vec_128(t_acc[tid][b], V_fp32 + (size_t)tok1 * D_DIM, w1);
#endif
                    continue;
#endif
#if !(CHUNK_SZ == 1 && defined(XP_FP32_RERANK))
                    float ub_c = eval_ub128(&qq[b], ck->L_q, ck->U_q, ck->scale, ck->k_l2, ck->k_l2_sc, ck->radius);
                    float relb2 = fminf(fmaxf(fabsf(m_best[b]) / dscale_ref, 0.02f), 1.0f);
                    if (!(force_exact & (1u << b)) && ub_c < m_best[b] - DELTA_CUT * relb2) {
                        float ms = eval_mean_score128(&qq[b], ck->k_l2, ck->k_l2_sc);
                        float w = CHUNK_SZ * expf(ms - m_best[b]);
                        uint32_t bbase = g * CHUNK_SZ;
#ifdef DIAG_B
                        /* exact score half: log-sum-exp of the members */
                        float mx = -FLT_MAX;
                        for (int i = 0; i < CHUNK_SZ; i++) { float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)(bbase+i)*D_DIM) * qq[b].inv_sqrt_d; if (s > mx) mx = s; }
                        double se = 0; for (int i = 0; i < CHUNK_SZ; i++) { float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)(bbase+i)*D_DIM) * qq[b].inv_sqrt_d; se += exp((double)(s - mx)); }
                        w = expf((mx + (float)log(se)) - m_best[b]);
#endif
                        t_gl[tid][b] += w;
#ifdef DIAG_A
                        /* exact value half: FP32 mean of the member values */
                        float mv[D_DIM] = {0};
                        for (int i = 0; i < CHUNK_SZ; i++) for (int d = 0; d < D_DIM; d++) mv[d] += V_fp32[(size_t)(bbase+i)*D_DIM+d] * (1.0f/CHUNK_SZ);
                        accum_f32_vec_128(t_acc[tid][b], mv, w);
#else
                        accum_i8_vec_128(t_acc[tid][b], ck->v_l2, w * ck->v_l2_sc);
#endif
                        continue;
                    }
                    total_ck++;
                    uint32_t base_t = g * CHUNK_SZ;
                    float s_arr[16];
                    for (int i = 0; i < CHUNK_SZ; i++) {
                        uint32_t tok = base_t + i;
#ifdef XP_FP32_RERANK
                        float s = fp32_dot_128(qq[b].q_f32, K_fp32 + (size_t)tok * D_DIM) * qq[b].inv_sqrt_d;
#else
                        int8_t ktmp[D_DIM];
                        float s = (float)dot_i16_i8_128(qq[b].q_i16, tier0_k(K_i8, tok, ktmp))
                                  * qq[b].q_s * tier0_ksc(K_sc, tok) * qq[b].inv_sqrt_d;
#endif
                        s_arr[i] = s;
                        if (s > t_l0max[tid][b]) { t_l0max[tid][b] = s; t_l0arg[tid][b] = tok; }
                    }
                    float w_arr[16];
#if CHUNK_SZ == 16
                    __m256 mb = _mm256_set1_ps(m_best[b]);
                    _mm256_storeu_ps(w_arr,     fast_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(s_arr), mb)));
                    _mm256_storeu_ps(w_arr + 8, fast_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(s_arr + 8), mb)));
#else
                    for (int i = 0; i < CHUNK_SZ; i++) w_arr[i] = expf(s_arr[i] - m_best[b]);
#endif
                    for (int i = 0; i < CHUNK_SZ; i++) {
                        uint32_t tok = base_t + i;
                        t_gl[tid][b] += w_arr[i];
#ifdef XP_FP32_RERANK
                        accum_f32_vec_128(t_acc[tid][b], V_fp32 + (size_t)tok * D_DIM, w_arr[i]);
#else
                        int8_t vtmp[D_DIM];
                        accum_i8_vec_128(t_acc[tid][b], tier0_v(V_i8, tok, vtmp), w_arr[i] * tier0_vsc(V_sc, tok));
#endif
                    }
#endif
                }
            }
        }
    }

    for (int b = 0; b < B; b++) {
        float final_max = m_best[b];
        uint32_t final_arg = arg_best[b];
        float sum_w = 0.0f;
        for (int t = 0; t < nth; t++) {
            if (t_l0max[t][b] > final_max) { final_max = t_l0max[t][b]; final_arg = t_l0arg[t][b]; }
            sum_w += t_gl[t][b];
            for (int d = 0; d < D_DIM; d++) g_acc[b][d] += t_acc[t][b][d];
        }
        float inv_w = 1.0f / sum_w;
        for (int d = 0; d < D_DIM; d++) out_V[b * D_DIM + d] = g_acc[b][d] * inv_w;
        out_arg[b] = final_arg;
        out_logZ[b] = m_best[b] + logf(sum_w);
    }
    *out_ck_opened = total_ck;
    free(g_page_pruned); g_page_pruned = NULL;
    free(top8_local); free(t_gl); free(t_acc); free(t_l0max); free(t_l0arg);
}

static uint32_t rng_s = 0xDEADBEEFu;
static float randn_approx(void) {
    float s = 0.0f;
    for (int k = 0; k < 6; k++) {
        rng_s = rng_s * 1664525u + 1013904223u;
        s += ((float)(rng_s >> 8) / 16777216.0f) - 0.5f;
    }
    return s * 1.4142f;
}

static float cosine128(const float *a, const float *b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int d = 0; d < D_DIM; d++) { dot += (double)a[d]*b[d]; na += (double)a[d]*a[d]; nb += (double)b[d]*b[d]; }
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

/* Optional k-d clustering (CLUSTER=1): reorder tokens so each page is a tight
   cluster (recursive median split on the widest dimension) instead of a
   contiguous window of the key sequence. */
static const float *gK;
static int gDim;
static int cmp_proj(const void *a, const void *b) {
    uint32_t ia = *(const uint32_t *)a, ib = *(const uint32_t *)b;
    float pa = gK[(size_t)ia * D_DIM + gDim], pb = gK[(size_t)ib * D_DIM + gDim];
    return (pa > pb) - (pa < pb);
}
static void kd_build(uint32_t *idx, uint32_t n) {
    if (n <= PAGE_SZ) return;
    double bestv = -1.0; int bd = 0;
    for (int d = 0; d < D_DIM; d++) {
        double s = 0.0, s2 = 0.0;
        for (uint32_t i = 0; i < n; i++) { double v = gK[(size_t)idx[i] * D_DIM + d]; s += v; s2 += v * v; }
        double vv = s2 - s * s / n;
        if (vv > bestv) { bestv = vv; bd = d; }
    }
    gDim = bd;
    qsort(idx, n, sizeof(uint32_t), cmp_proj);
    uint32_t half = (n / 2 / PAGE_SZ) * PAGE_SZ;
    kd_build(idx, half);
    kd_build(idx + half, n - half);
}
static void apply_perm_f32(float *a, const uint32_t *perm, uint32_t n) {
    uint8_t *done = calloc(n, 1);
    for (uint32_t i = 0; i < n; i++) {
        if (done[i]) continue;
        float tmp[D_DIM];
        memcpy(tmp, a + (size_t)i * D_DIM, sizeof(tmp));
        uint32_t j = i;
        while (perm[j] != i) {
            memcpy(a + (size_t)j * D_DIM, a + (size_t)perm[j] * D_DIM, sizeof(tmp));
            done[j] = 1;
            j = perm[j];
        }
        memcpy(a + (size_t)j * D_DIM, tmp, sizeof(tmp));
        done[j] = 1;
    }
    free(done);
}

int main(void) {
    float *K_fp32 = xalloc64((size_t)N_TOK * D_DIM * sizeof(float));
    float *V_fp32 = xalloc64((size_t)N_TOK * D_DIM * sizeof(float));
    g_int4 = getenv("D128_INT4") ? 1 : 0;
    int8_t *K_i8 = NULL, *V_i8 = NULL;
    float *K_sc = NULL, *V_sc = NULL;
    if (g_int4) {
        g_K_i4 = xalloc64((size_t)N_TOK * (D_DIM / 2));
        g_V_i4 = xalloc64((size_t)N_TOK * (D_DIM / 2));
        g_K4_sc = xalloc64((size_t)N_TOK * sizeof(float));
        g_V4_sc = xalloc64((size_t)N_TOK * sizeof(float));
    } else {
        K_i8 = xalloc64((size_t)N_TOK * D_DIM);
        V_i8 = xalloc64((size_t)N_TOK * D_DIM);
        K_sc = xalloc64((size_t)N_TOK * sizeof(float));
        V_sc = xalloc64((size_t)N_TOK * sizeof(float));
    }
    XPv4Page128 *pages = xalloc64((size_t)N_PAGES * sizeof(XPv4Page128));
    XPv4Chunk128 *chunks = NULL;
#if CHUNK_SZ != 1
    chunks = xalloc64((size_t)N_CHUNKS * sizeof(XPv4Chunk128));
#endif

    float prev_k[D_DIM] = {0};
    for (uint32_t t = 0; t < N_TOK; t++) {
        float *k = K_fp32 + (size_t)t * D_DIM;
        float *v = V_fp32 + (size_t)t * D_DIM;
        for (int d = 0; d < D_DIM; d++) {
            prev_k[d] = 0.96f * prev_k[d] + 0.28f * randn_approx();
            k[d] = prev_k[d];
            v[d] = randn_approx();
        }
    }

    float Q_batch[16 * D_DIM];
    uint32_t step = N_TOK / 20;
    for (int b = 0; b < 16; b++) {
        uint32_t needle = 1000u + b * step;
        float norm2 = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            Q_batch[b * D_DIM + d] = randn_approx();
            norm2 += Q_batch[b * D_DIM + d] * Q_batch[b * D_DIM + d];
        }
        for (int d = 0; d < D_DIM; d++) {
            Q_batch[b * D_DIM + d] /= sqrtf(norm2);
            K_fp32[(size_t)needle * D_DIM + d] = Q_batch[b * D_DIM + d] * 14.5f;
        }
    }

    if (getenv("CLUSTER")) {
        uint32_t *perm = malloc((size_t)N_TOK * sizeof(uint32_t));
        for (uint32_t i = 0; i < N_TOK; i++) perm[i] = i;
        gK = K_fp32;
        double tc = now_ms();
        kd_build(perm, N_TOK);
        apply_perm_f32(K_fp32, perm, N_TOK);
        apply_perm_f32(V_fp32, perm, N_TOK);
        printf("k-d clustering: %.2f ms\n", now_ms() - tc);
        free(perm);
    }

#if CHUNK_SZ == 1
#define META_BYTES (1ULL * N_TOK * (D_DIM + 4))
#else
#define META_BYTES (1ULL * N_CHUNKS * sizeof(XPv4Chunk128))
#endif
    double tb = now_ms();
    build_xpv4_128(K_fp32, V_fp32, K_i8, V_i8, K_sc, V_sc, pages, chunks);
    printf("Build XPv4-D128 (T=%u, D=128): %.2f ms | L3 SuperPages=%.2f MiB | Total XPv4=%.2f MiB (vs %.1f MiB FP32)\n",
           N_TOK, now_ms() - tb,
           (double)(N_PAGES * sizeof(XPv4Page128)) / (1024.0 * 1024.0),
           (double)(N_PAGES * sizeof(XPv4Page128) + META_BYTES + (g_int4 ? 2ULL * N_TOK * (D_DIM / 2) : 2ULL * N_TOK * D_DIM) + 2ULL * N_TOK * 4) / (1024.0 * 1024.0),
           (double)(2ULL * N_TOK * D_DIM * 4) / (1024.0 * 1024.0));
    if (g_int4) printf("Tier-0: INT4 (64 B/token + per-token scale)\n");

    int batches[3] = {1, 8, 16};
    if (getenv("ELL")) {
        double te = now_ms();
        build_ellipsoid(K_fp32);
        g_ell_on = 1;
        printf("Ellipsoid page bound: %.2f MiB, %.2f ms\n", (double)N_PAGES * (2.0 * D_DIM + 1) * 4 / (1024.0 * 1024.0), now_ms() - te);
    }
    if (getenv("TREE")) {
        double tt = now_ms();
        tree_build(pages);
        g_tree_on = 1;
        printf("Page k-d tree: %d nodes, %.2f MiB, %.2f ms\n", g_tree.count,
               (double)g_tree.count * sizeof(XPv4Page128) / (1024.0 * 1024.0), now_ms() - tt);
    }
    for (int bi = 0; bi < 3; bi++) {
        int B = batches[bi];
        float xp_V[16 * D_DIM], xp_logZ[16];
        uint32_t xp_arg[16];
        uint64_t ck = 0;

        xpv4_128_batch(B, Q_batch, K_i8, V_i8, K_sc, V_sc, K_fp32, V_fp32, pages, chunks, xp_V, xp_arg, xp_logZ, &ck);

        double min_ms = 1e9, sum_ms = 0.0;
        int runs = (B == 1) ? 10 : 5;
        for (int r = 0; r < runs; r++) {
            double t0 = now_ms();
            xpv4_128_batch(B, Q_batch, K_i8, V_i8, K_sc, V_sc, K_fp32, V_fp32, pages, chunks, xp_V, xp_arg, xp_logZ, &ck);
            double dt = now_ms() - t0;
            if (dt < min_ms) min_ms = dt;
            sum_ms += dt;
        }

        float bf_V[16 * D_DIM], bf_logZ[16];
        uint32_t bf_arg[16];
        memset(bf_V, 0, sizeof(bf_V));
        double t_bf0 = now_ms();
        float inv_sqd = 1.0f / sqrtf((float)D_DIM);
        for (int b = 0; b < B; b++) {
            float mx = -FLT_MAX; uint32_t arg = 0;
            const float *q = Q_batch + b * D_DIM;
            #pragma omp parallel
            {
                float tmx = -FLT_MAX; uint32_t targ = 0;
                #pragma omp for schedule(static)
                for (uint32_t t = 0; t < N_TOK; t++) {
                    float s = fp32_dot_128(q, K_fp32 + (size_t)t * D_DIM) * inv_sqd;
                    if (s > tmx) { tmx = s; targ = t; }
                }
                #pragma omp critical
                { if (tmx > mx) { mx = tmx; arg = targ; } }
            }
            double sum_w = 0.0;
            double acc[D_DIM] = {0};
            #pragma omp parallel reduction(+:sum_w, acc[:128])
            {
                #pragma omp for schedule(static)
                for (uint32_t t = 0; t < N_TOK; t++) {
                    float s = fp32_dot_128(q, K_fp32 + (size_t)t * D_DIM) * inv_sqd;
                    double w = exp((double)(s - mx));
                    sum_w += w;
                    const float *v = V_fp32 + (size_t)t * D_DIM;
                    for (int d = 0; d < D_DIM; d++) acc[d] += w * v[d];
                }
            }
            bf_arg[b] = arg;
            bf_logZ[b] = mx + (float)log(sum_w);
            for (int d = 0; d < D_DIM; d++) bf_V[b * D_DIM + d] = (float)(acc[d] / sum_w);
        }
        double dt_bf = now_ms() - t_bf0;

        int hits = 0;
        float min_cos = 1.0f, max_dlogZ = 0.0f;
        for (int b = 0; b < B; b++) {
            if (xp_arg[b] == bf_arg[b]) hits++;
            float c = cosine128(xp_V + b * D_DIM, bf_V + b * D_DIM);
            if (c < min_cos) min_cos = c;
            float dl = fabsf(xp_logZ[b] - bf_logZ[b]);
            if (dl > max_dlogZ) max_dlogZ = dl;
        }
        printf("[D=128 B=%2d] XPv4: min=%.3f ms avg=%.3f ms (%.0f q/s) | Van FP32: %.2f ms -> %.1fx | hits=%d/%d | min_cos=%.6f | max_dlogZ=%.5f | ck=%llu\n",
               B, min_ms, sum_ms / runs, (1000.0 * B) / (sum_ms / runs),
               dt_bf, dt_bf / min_ms, hits, B, min_cos, max_dlogZ, (unsigned long long)ck);
    }

    free(K_fp32); free(V_fp32); free(K_i8); free(V_i8); free(K_sc); free(V_sc); free(pages); free(chunks);
    free(g_K_i4); free(g_V_i4); free(g_K4_sc); free(g_V4_sc);
    return 0;
}
