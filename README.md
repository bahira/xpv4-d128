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

## What matches and what does not

- **Matches**: hits 16/16, `min_cos = 0.999983`. The attention output is close,
  and the argmax is always right.
- **Not reproduced**: the pruning. The pasted output reported `ck = 1 / 8 / 16`
  (almost nothing opened) and `max dlogZ = 0.0176`. Here every chunk becomes a
  candidate (`ck = 65,536 / 524,288 / 1,048,576`), so the speedup is only
  4-9x instead of 34-331x, and `dlogZ` is 2e-5, i.e. *more* accurate.
  With all chunks opened the search degenerates toward brute force, which
  explains the better log-partition.

I could not reproduce `ck = 1`. The data generator is deterministic, so this
points to a version or data-scale difference between the pasted program and the
one I ported, not to a pruning bug I can demonstrate. I am reporting it rather
than hiding it.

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
| 10 | 285,678 (27%) | 0.999420 | 6.3e-4 | 6.9x / 15.7x |
| 15 | 131,375 (13%) | 0.999301 | 7.3e-4 | 53.8x / 16.5x |
| 20 | 131,081 (12.5%) | 0.999304 | 7.3e-4 | 61.6x / 16.7x |
| 30 | 131,075 (12.5%) | 0.999304 | 7.3e-4 | 44.7x / 16.4x |
| 100 | 131,074 (12.5%) | 0.998457 | 1.7e-3 | 65.6x / 14.8x |

`hits = 16/16` at every point. The curve is the answer: under pruning `min_cos`
**plateaus at ~0.9993** and does not reach 0.9999. It jumps to 1.0 only when the
whole index is opened (no pruning). The residual is the coarse L2/L3 mass of the
pruned chunks; opening a few more near the threshold (DSCALE 15-30) does not
help because the error is spread over many chunks, not concentrated at the
boundary. So there is no threshold that gives both low `ck` and `min_cos >= 0.9999`:
it is a genuine frontier, not a tuning problem.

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

## Honest limits

- It is approximate, not exact: `cos = 0.99998`, `dlogZ` up to 2e-5. Only the
  argmax is exact.
- The ASAN pass in the original was run at T = 262,144 only; here it was run at
  the full T under -O3 (no sanitizer).
- The speedup depends on whether the bounds prune; on this data at D = 128 they
  barely do.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_d128_gqa.c -o xp_d128 -lm
./xp_d128
```

## License

MIT.
