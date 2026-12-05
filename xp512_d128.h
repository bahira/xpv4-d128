#ifndef XP512_D128_H
#define XP512_D128_H
#include <stdint.h>

/* AVX-512 VNNI versions of the two integer dots in xp_d128_gqa.c.
   They return exactly the same integers as the AVX2 code, so switching
   paths cannot change any metric. Compiled with -mavx512f -mavx512bw
   -mavx512vnni and called only when the CPU supports them. */
int32_t xp512_dot_i16_i8_128(const int16_t *q, const int8_t *k);
int32_t xp512_box_dot_128(const int16_t *q, const int8_t *neg_mask,
                         const int8_t *L_q, const int8_t *U_q);

#endif
