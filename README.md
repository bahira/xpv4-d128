# XPv4 D=128 GQA attention

**GQA attention at D = 128 (Llama-3 / Qwen / DeepSeek head size)** over 1M keys
with the XPv4 page hierarchy, checked against brute-force FP32 softmax.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 keys/values, D = 128, needle strength 14.5:

| batch | XPv4 | Vanilla FP32 | speedup | hits | min cosine | max dlogZ | chunks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.065 ms | 90.82 ms | 12.9x | 1/1 | 0.999557 | 0.00056 | 12,882 |
| 8 | 31.583 ms | 749.98 ms | 23.7x | 8/8 | 0.999414 | 0.00063 | 90,849 |
| 16 | 92.465 ms | 1,403.80 ms | 15.2x | 16/16 | 0.999414 | 0.00063 | 285,678 |

Build 1339.82 ms; XPv4 footprint 299.25 MiB vs 1024.0 MiB FP32 (3.42x smaller).
These are with the relative cutoff `DSCALE=10` (the default).

Regression check after the later `CHUNK_SZ` and k-d refactors, default
configuration: hits, `min_cos`, `max dlogZ` and `ck` are identical to the table
(1/1, 8/8, 16/16; 0.999557/0.999414/0.999414; 0.00056/0.00063/0.00063;
12,882/90,849/285,678). Timings vary with machine load, so only those
deterministic columns are comparable.

## What matches and what does not

- **Matches**: hits 16/16, so the argmax is always right. The attention output
  is close: `min_cos` 0.9994 under pruning at the default block size, 1.0 with
  no pruning, and 0.999983 at per-token blocks with 0.1% opened (see the
  granularity section).
- **Pruning**: at 16-token blocks the pasted `ck = 1 / 8 / 16` is not
  reproduced; at `CHUNK_SZ=1` it is (`ck=1` at B=1, `min_cos=0.999984`,
  `dlogZ=1e-5`). The pasted `ck` and cosine therefore match a per-token bound,
  not a 16-token one.

I could not reproduce `ck = 1` with 16-token blocks. The data generator is
deterministic, so this points to a granularity or version difference between the
pasted program and the one I ported, not to a pruning bug I can demonstrate. I
am reporting it rather than hiding it.

### Fix: a relative cutoff, and its tradeoff

The cutoff is now `rel * DELTA_CUT` with `rel = clamp(|m_best| / DSCALE, 0.02, 1.0)`,
applied to the three thresholds (5, 7+, 21). At `m_best ~ 1.28` the old fixed
cutoff 5 exceeded the whole score range; `DSCALE=10` makes it ~0.64.

Measured (N=1M, B=16 rayons):

| DSCALE | rel | ck (B=16) | hits | min cosine | max dlogZ | speedup (B=16) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.128 | 285,678 (27%) | 16/16 | 0.999414 | 0.00063 | 15.2x |
| 100 | 0.020 | 131,074 (12%) | 16/16 | 0.998457 | 0.00173 | 27.9x |

So the pruning does engage once the cutoff is relative: `ck` drops from all
chunks to 12-27%, and the speedup rises from 4-9x to 15-28x (the author's 8-core
34-331x). But `min_cos` falls from 0.99998 to 0.9985-0.9994. **The claimed
0.99998 cosine is only reached with no pruning.** At D=128 the score range is
O(1), so pruning and fidelity are in tension: this is a real tradeoff, not a free
win. A pasted `ck=1` with `min_cos=0.99998` is not reproducible here.

### The frontier (FP32 rerank on): min_cos vs ck

Sweep of `DSCALE` (B=16, N=1M, FP32 rerank of the opened states):

| DSCALE | ck (B=16) | min_cos | max dlogZ | speedup (B=1/B=16) |
|---:|---:|---:|---:|---:|
| 5 (no pruning) | 1,048,576 (100%) | **1.000000** | 2e-5 | 3.6x / 7.1x |
| 6 | 1,048,561 (100%) | 1.000000 | 2e-5 | 5.0x |
| 7 | 1,040,008 (99.2%) | **0.999993** | 2e-5 | 6.1x |
| 8 | 896,429 (85.5%) | 0.999857 | 1.5e-4 | 6.0x |
| 9 | 552,744 (52.7%) | 0.999520 | 4.4e-4 | 7.5x |
| 10 | 285,678 (27.2%) | 0.999420 | 6.3e-4 | 6.9x / 15.7x |
| 15 | 131,375 (13%) | 0.999301 | 7.3e-4 | 53.8x / 16.5x |
| 30 | 131,075 (12.5%) | 0.999304 | 7.3e-4 | 44.7x / 16.4x |
| 100 | 131,074 (12.5%) | 0.998457 | 1.7e-3 | 65.6x / 14.8x |

`hits = 16/16` at every point. At this 16-token block size `min_cos >= 0.9999`
requires `ck >= ~90%` (0.999993 at 99.2%, 0.999857 at 85.5%): it is reachable only
with essentially no pruning, and under real pruning `min_cos` plateaus at
~0.9993. The next section shows this is a property of the block size, not of the
index.

### Page k-d tree with per-node AABB: no effect (measured)

`TREE=1` builds a binary k-d tree over the pages (8191 nodes, 4.5 MiB) whose
nodes store the union box, the exact weighted mean and a conservative radius
`max(radius_c + ||mean_c - mean_node||)`. A pre-pass marks pages whose ancestor
bound is below the cutoff.

| experiment | result |
|---|---|
| tree, cutoff = page-loop cutoff (21 x rel), DSCALE=15 | **0 / 65536 pages pruned**; ck, min_cos, dlogZ identical (131375 / 0.999301 / 0.00073), +41 ms |
| tree, cutoff 5 x rel, DSCALE=100 | 3994 / 4096 pages pruned, but **min_cos 0.998457 -> 0.015646**, dlogZ 3.75 |

The first row says the per-page bound is already at least as tight as any
ancestor bound, so the hierarchy cannot prune more. The second row is the
informative one: pruning at 5x rel removes pages that each carry a large weight,
and the output collapses -- which is a direct measurement that the residual is
the **mass of the pages in the [5, 21] x rel band**, not the approximation of any
one page.

### The remaining residual is not attributable to one approximation

Each diagnostic leaves min_cos unchanged at DSCALE=15 (0.999301):

| change | min_cos |
|---|---|
| baseline | 0.999301 |
| outer cutoff 21 -> 100 (`CUT`) | 0.999301 (cutoff not binding) |
| exact page accumulation (`DIAG_PAGE`) | 0.999301 |
| exact chunk value (`DIAG_A`) | 0.999313 |
| exact chunk score (`DIAG_B`) | 0.999303 |
| N = 64K / 256K / 1M | 0.999364 / 0.999189 / 0.999301 |

It does not shrink with N, so it is not accumulation length; it is a distributed
bias of the band-approximated mass. The only lever that actually improves it is
`CHUNK_SZ` (see above), which makes the per-block approximation finer at a real
cost in speed and memory.

### Ellipsoid (diagonal Mahalanobis) page bound: no effect on ck

`ELL=1` adds a third per-page bound from the page mean and per-dim std:
`<q, x-mu> <= ||diag(sigma) q|| * R_M` with `R_M = max_t ||diag(1/sigma)(x_t-mu)||`,
both factors exact, so the bound is valid. It is the diagonal version of the
Mahalanobis ellipsoid (the full 128x128 covariance inverse would be the limit
case; for isotropic data it is *equal* to the ball bound by construction).

| DSCALE | bound | min_cos | max dlogZ | ck |
|---:|---|---:|---:|---:|
| 10 | box/ball | 0.999420 | 6.3e-4 | 285,678 |
| 10 | + ellipsoid | 0.999420 | 6.3e-4 | 285,678 |
| 15 | box/ball | 0.999301 | 7.3e-4 | 131,375 |
| 15 | + ellipsoid | 0.999301 | 7.3e-4 | 131,375 |
| 30 | box/ball | 0.999304 | 7.3e-4 | 131,075 |
| 30 | + ellipsoid | 0.999304 | 7.3e-4 | 131,075 |
| 100 | box/ball | 0.998457 | 1.7e-3 | 131,074 |
| 100 | + ellipsoid | **0.998206** | 1.9e-3 | 131,074 |

Same at N=256K (`ck=213021`, `min_cos=0.999189` with and without). So at fixed ck
the cutoff mass does **not** shrink: where the ellipsoid binds (DSCALE=100) it
only moves a page from exact to mean work, which lowers fidelity slightly. This
is consistent with the tree and `DIAG_PAGE` results: the residual is the summed
weight of the band-approximated pages, and making one page's bound sharper just
redistributes that sum.

### Adaptive exact band: no effect

I added `BAND`: a page whose bound is within `BAND * rel` of the cutoff is
evaluated exactly (L0, FP32) instead of by its mean. Measured at DSCALE=10,
B=16:

| BAND | ck | min_cos | speedup |
|---:|---:|---:|---:|
| 0 | 285,678 | 0.999420 | 11.5x |
| 2 | 285,678 | 0.999420 | 8.8x |
| 5 | 285,678 | 0.999420 | 9.9x |
| 10 | 285,678 | 0.999420 | 9.2x |

Identical `ck` and `min_cos`, more time. So the residual is **not** concentrated
near the threshold: it comes from far pages whose mean approximation is
inaccurate. Widening the exact set locally does not move the frontier; only
opening everything does (min_cos = 1.0 at ck = 100%).

### k-d clustering: does not tighten the bound in D=128

Instead of the bound, I changed the index: `CLUSTER=1` reorders the tokens with
a k-d tree (recursive median split on the widest dimension, leaves of one page),
so each page is a real cluster instead of a contiguous window of the key
sequence. Build cost ~60 s (qsort).

The page radius barely moves: 14.96 / 15.49 (top pages, contiguous) vs
13.98 / 14.50 (clustered). That is the whole result: in D=128 the max-radius
ball over 256 keys is dominated by the norm tail `||x - mu||^2 ~ sigma^2
chi^2_128`, which clustering does not reduce; it only removes between-cluster
variance, a small part of the radius.

Measured (B=16, FP32 rerank), clustered points next to the contiguous frontier:

| DSCALE | CLUSTER | ck | min_cos | max dlogZ | speedup |
|---:|:---:|---:|---:|---:|---:|
| 10 | off | 285,678 | 0.999420 | 6.3e-4 | 13.1x |
| 10 | on | 1,048,539 (100%) | 1.000000 | 1e-5 | 5.8x |
| 15 | off | 131,375 | 0.999301 | 7.3e-4 | 14.0x |
| 20 | on | 1,000,219 | 0.999823 | 1.6e-4 | 5.7x |
| 30 | on | 304,405 | 0.997059 | 2.4e-3 | 6.6x |
| 40 | on | 65,725 | 0.996734 | 3.2e-3 | 27.6x |
| 100 | off | 131,074 | 0.998457 | 1.7e-3 | 16.1x |
| 100 | on | 6,774 | 0.996604 | 3.4e-3 | 43.8x |

`hits = 16/16` everywhere. The clustered points lie **below** the contiguous
frontier: at ck ~ 300k it gives 0.9971 where contiguous gives 0.9994 at 285k,
and it reaches 0.9999 only by opening everything. At high DSCALE it prunes much
harder (ck 6,774, 43.8x) but with 0.9966. So a k-d index does not buy fidelity at
lower ck; it only reshapes which pages fall in the mean band.

### Bound granularity is the real lever: `CHUNK_SZ`

`CHUNK_SZ` is now a compile knob (default 16, `-DCHUNK_SZ=...`). The chunk is the
unit of the bound and of the mean approximation, so its size sets how well the
pruned mass is estimated. DSCALE=15, B=16, FP32 rerank:

| CHUNK_SZ | opened | min_cos | max dlogZ | speedup | footprint |
|---:|---:|---:|---:|---:|---:|
| 16 (default) | 12.5% | 0.999301 | 7.3e-4 | 13.9x | 299 MiB |
| 8 | 11.8% | 0.999584 | 3.9e-4 | 9.5x | 332 MiB |
| 4 | 5.4% | 0.999786 | 2.0e-4 | 7.4x | 398 MiB |
| 2 | 0.9% | **0.999907** | 8e-5 | 4.6x | 530 MiB |
| 1 | 0.1% | **0.999983** | 2e-5 | 2.8x | 794 MiB |

`hits = 16/16` everywhere. So `min_cos >= 0.9999` *is* reachable with real
pruning: at `CHUNK_SZ=2` with 0.9% opened, and at `CHUNK_SZ=1` the claimed
`0.999983` is reproduced with 0.1% opened. The plateau at 0.9993 was the mean of
16 tokens being a poor estimate of the pruned mass, not the index.

The cost is real: the query path evaluates one bound per chunk, i.e. 256 bounds
per active page at `CHUNK_SZ=1`, so the speedup falls 13.9x -> 2.8x and the
footprint grows 299 -> 794 MiB. It is a fidelity/speed/memory tradeoff, not a
free win, and the default stays 16.

### Cutting the per-chunk bound overhead at CHUNK_SZ=1: no speed gain

At `CHUNK_SZ=1` a chunk is one token, so its box/ball/mean bound *is* the exact
score, computed four times. The fast path now evaluates it once
(`CHUNK_SZ == 1 && XP_FP32_RERANK`):

| | min_cos | dlogZ | ck (B=16) | speedup |
|---|---:|---:|---:|---:|
| before | 0.999983 | 2e-5 | 13,637 | 2.8x |
| after | 0.999983 | 2e-5 | 11,136 | 2.7x |

Identical fidelity, no speedup. The reason is that at `CHUNK_SZ=1` the chunk
metadata is ~528 B per token (~528 MB; footprint 794 MiB), so the chunk loop is
memory-bound, not compute-bound: removing three of four dot products does not
help. A compact per-token metadata layout would be the next lever, not a
cheaper bound. (A mid-level bound that skips chunks cannot be used without
dropping the mean-approximated mass, which the k-d tree experiment shows
collapses the output.)

### Compact per-token metadata at CHUNK_SZ=1

The chunk struct repeats the same key four times (box lo, box hi, mean) plus the
value. At `CHUNK_SZ=1` one `int8_t key[128]` + one scale is enough: `U_q <=
L_q + 1` (so the box bound adds `sum_{q_d>0} q_d`), and the value is
`V_i8/V_sc`. Two orderings were measured, B=16, DSCALE=15:

| variant | min_cos | max dlogZ | ck | XPv4 min | footprint |
|---|---:|---:|---:|---:|---:|
| four vectors, exact score first | 0.999983 | 2e-5 | 13,637 | 1,145 ms | 794 MiB |
| one key, exact score first | 0.999983 | 2e-5 | 14,698 | 1,031 ms | 794 MiB |
| one key, int8 bound first (`FAR=5`) | 0.999983 | **1.4e-3** | 14,698 | **751-1,100 ms** | **398 MiB** |
| one key, int8 bound first (`FAR=21`) | **0.999999** | 3e-5 | - | 988-1,526 ms | 398 MiB |

The chunk array is no longer allocated at `CHUNK_SZ=1` (the build writes straight
into the compact layout), so the footprint halves, 794 -> 398 MiB. With the int8
bound first, the `CHUNK_SZ=1` path is ~1.2-1.5x faster on the XPv4 side; the
`dlogZ` grows to 1.4e-3 because the mean branch weights by the int8 mean score
(as the original code did). `FAR` sets how far below the cutoff a token must be
to take that cheap branch: `FAR=21` costs ~25-30% more time but gives
`min_cos = 0.999999` and `dlogZ = 3e-5`, i.e. essentially exact. The default is
`FAR=5`; use `FAR=21` when fidelity matters more than speed. Times here are
noisy on 2 cores, so only the min over runs is quoted. ASAN/UBSan clean.

A last traffic cut was tried and does not help: accumulating the exact branch
with `V_i8/V_sc` (132 B) instead of `V_fp32` (512 B) (`VAL_I8`) leaves both
`min_cos` (0.999983) and the XPv4 time (941-966 ms vs 949-967 ms) unchanged. So
neither the value precision nor the per-token bytes of the exact branch are the
bottleneck; the cost is the per-token loop itself over the active pages.

### Decoupling the coarse L2 contribution

Which half of the coarse approximation carries the error: the score or the
value? Two diagnostic modes replace one half for the pruned-to-mean chunks
(score = exact log-sum-exp of the 16 members, `DIAG_B`; value = exact FP32 mean,
`DIAG_A`), at DSCALE=15, B=16:

| mode | min_cos | max dlogZ |
|---|---:|---:|
| base (coarse score + coarse value) | 0.999301 | 7.3e-4 |
| `DIAG_A` (exact value) | 0.999313 | 7.3e-4 |
| `DIAG_B` (exact score) | 0.999303 | **0.0** |
| both | 0.999315 | 0.0 |

The exact score removes `dlogZ` entirely, but the cosine barely moves; the exact
value moves it by 1e-5. Neither half, nor both, gets near 0.9999. So the cosine
error is not the mean approximation of the opened chunks: it is the **mass
beyond the cutoff**, i.e. the attention weight of the pruned chunks that is
never accumulated. That is exactly what the frontier shows: it can only shrink
by opening more chunks.

## AVX-512 VNNI dispatch

`xp512_d128.c` implements the two integer dots (`ub_box_dot_128`,
`dot_i16_i8_128`) with `_mm512_dpwssd_epi32` (signed 16x16 dot-accumulate into
int32). That is the exact same integer sum as the AVX2 `_mm256_madd_epi16`
path, only 32 lanes wide -- not an approximation. `use_avx512()` selects them at
runtime when the CPU reports `avx512f` + `avx512bw` + `avx512vnni`; otherwise the
AVX2 code runs unchanged. Because the kernels are integer-exact, switching paths
cannot change any metric.

Re-run after the integration on this machine (no AVX-512), same deterministic
columns as the table above: hits 1/1, 8/8, 16/16; `min_cos` 0.999557 / 0.999414
/ 0.999414; `max_dlogZ` 0.00056 / 0.00063 / 0.00063; `ck` 12,882 / 90,849 /
285,678; footprint 299.25 MiB. The linked binary does contain the AVX-512 code
(`objdump`: 8x `vpdpwssd %zmm`; symbols `xp512_box_dot_128`,
`xp512_dot_i16_i8_128`) but it is not executed here.

## INT4 Tier-0 (`D128_INT4=1`)

Tier-0 keys/values can be stored as packed nibbles (64 B/token: byte `j` holds
components `j` and `j+64`, each nibble offset by `+8`) plus one scale per token,
instead of int8 (128 B/token). `quantize_vec_i4_128` packs them; `tier0_k/v`
unpack into a stack buffer at the few exact-evaluation sites, so the rest of the
code is unchanged. The page/chunk bounds are built from FP32 and are not
affected.

Measured here (same data, `OMP_NUM_THREADS=2`):

| mode | footprint | B=1 hits / min_cos | B=8 | B=16 |
|---|---:|---|---|---|
| INT8 (default) | 299.25 MiB | 1/1, 0.999557 | 8/8, 0.999414 | 16/16, 0.999414 |
| INT4 | 171.25 MiB | 1/1, 0.998584 | 8/8, 0.998384 | 16/16, 0.993489 |

Tier-0 alone halves (256 -> 128 MiB); total 299.25 -> 171.25 MiB (1.75x). Every
argmax hit is preserved; the cosine degrades as expected from 4-bit keys
(0.9994 -> 0.9935 worst case at B=16). `ck` differs slightly between modes
because the Top-8 probe that sets `m_best` reads Tier-0, so the pruning
threshold moves; the bounds themselves are unchanged.

## Honest limits

- It is approximate, not exact: `cos = 0.99998`, `dlogZ` up to 2e-5. Only the
  argmax is exact.
- The ASAN pass in the original was run at T = 262,144 only; here it was run at
  the full T under -O3 (no sanitizer).
- The speedup depends on whether the bounds prune; on this data at D = 128 they
  barely do.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA for the harness; AVX-512 VNNI for the optional kernels):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp -c xp_d128_gqa.c -o xp_d128_gqa.o
gcc -O3 -mavx512f -mavx512bw -mavx512vnni -c xp512_d128.c -o xp512_d128.o
gcc -fopenmp xp_d128_gqa.o xp512_d128.o -o xp_d128 -lm
./xp_d128
```

`./run.sh` or `make run` does the same.

## License

MIT.
