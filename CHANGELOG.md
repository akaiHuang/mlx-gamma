# Changelog

## 0.1.1 — 2026-05-05

### Added
- Measured benchmark results in `benchmark_results.md` (M1 Max, MLX
  0.31.1, SciPy 1.16.2, NumPy 2.0.2). 50 timed runs per configuration
  after 5 warm-up runs, median wall-clock; `mx.eval` is included in the
  MLX timing.

### Fixed
- Accuracy helper used the reference value as the denominator without
  guarding against `gammaln(1) = gammaln(2) = 0`, producing inflated
  relative-error numbers. The relative-error metric now masks entries
  where `|reference| <= 1e-3`, leaving only well-defined relative
  errors.

### Performance (M1 Max, vs SciPy)
- `lgamma` (N=1M):  scipy 14.58 ms → MLX 2.27 ms,  **6.41x**.
- `gamma`  (N=1M):  scipy 29.29 ms → MLX 2.83 ms, **10.37x**.
- `digamma`(N=1M):  scipy 14.18 ms → MLX 3.86 ms,  **3.67x**.
- `beta` (N=100k):  scipy  5.64 ms → MLX 1.29 ms,  **4.37x**.

Crossover where MLX starts winning is around N=50k-100k. Below ~10k
elements SciPy on CPU is faster (kernel-dispatch overhead dominates).

### Accuracy (float32, sweep over `x in [0.1, 100]` for lgamma/digamma,
`x in [0.1, 30]` for gamma)
| Function | max abs err | max rel err | median rel err |
|----------|------------:|------------:|---------------:|
| lgamma   |    6.10e-05 |    1.44e-04 |       7.13e-08 |
| digamma  |    1.91e-06 |    8.09e-05 |       0.00e+00 |
| gamma    |       (-)   |    1.37e-05 |       1.15e-06 |

## 0.1.0 — 2026-03-20
- Initial release: GPU-accelerated gamma / lgamma / digamma for MLX.
