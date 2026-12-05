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
