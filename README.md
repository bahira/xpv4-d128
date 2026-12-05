# XPv4 D=128 GQA attention

**GQA attention at D = 128 (Llama-3 / Qwen / DeepSeek head size)** over 1M keys
with the XPv4 page hierarchy, checked against brute-force FP32 softmax.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 keys/values, D = 128, needle strength 14.5:

| batch | XPv4 | Vanilla FP32 | speedup | hits | min cosine | max dlogZ | chunks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22.767 ms | 92.71 ms | 4.1x | 1/1 | 0.999984 | 0.00001 | 65,536 |
| 8 | 136.294 ms | 792.42 ms | 5.8x | 8/8 | 0.999983 | 0.00002 | 524,288 |
| 16 | 336.490 ms | 3,212.80 ms | 9.5x | 16/16 | 0.999983 | 0.00001 | 1,048,576 |

Build 1339.82 ms; XPv4 footprint 299.25 MiB vs 1024.0 MiB FP32 (3.42x smaller).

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

### Why pruning does not engage (measured)

Instrumenting the first page of the top-8 list for B=1:

```
m_best = 1.2816   thresh = m_best - DELTA_CUT = -3.7184
page 2871: ub_box = 1.806   ub_ball = 1.413   (radius = 14.96, qnorm2 = 1.000)
page  208: ub_box = 1.697   ub_ball = 1.370   (radius = 15.49)
```

The bounds are fine and close to the true maximum, but the threshold is far
below them. At D=128 the needle score is `14.5 / sqrt(128) = 1.28` because the
query is normalized (`||Q|| = 1`) and the score is divided by `sqrt(D)`; the
whole dynamic range is O(1). A fixed `DELTA_CUT = 5` therefore exceeds the entire
range, so `m_best - 5` is below every page bound and nothing is pruned. The page
radius is ~15 everywhere, so the ball bound is also nearly constant at ~1.3. To
prune at D=128 the cutoff must scale with the score (or the query must not be
unit-normalized). This explains `ck = all` here; a pasted `ck = 1` would need a
different score scale.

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
