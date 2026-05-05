#!/usr/bin/env python3
"""
Benchmark mlx_gamma.lgamma vs scipy.special.gammaln.

Usage:  python benchmark.py
"""

import time

import mlx.core as mx
import numpy as np
from scipy import special as sp

from mlx_gamma import lgamma, gamma, digamma, beta


def _bench(label: str, fn, *args, warmup: int = 5, repeats: int = 50):
    """Time *fn(*args)* and print results."""
    # Warmup
    for _ in range(warmup):
        out = fn(*args)
        if isinstance(out, mx.array):
            mx.eval(out)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args)
        if isinstance(out, mx.array):
            mx.eval(out)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    med = np.median(times) * 1000
    lo = np.min(times) * 1000
    hi = np.max(times) * 1000
    print(f"  {label:30s}  median {med:8.3f} ms  (min {lo:.3f}, max {hi:.3f})")
    return med


def _accuracy(name, ours_np, ref_np, ref_threshold=1e-3):
    """Report max abs / max rel (where |ref| > threshold) errors."""
    abserr = np.abs(ours_np - ref_np)
    mask = np.abs(ref_np) > ref_threshold
    if mask.any():
        relerr = np.abs((ours_np[mask] - ref_np[mask]) / ref_np[mask])
        max_rel = relerr.max()
        med_rel = np.median(relerr)
    else:
        max_rel = float("nan")
        med_rel = float("nan")
    print(
        f"  {name:30s}  max abs {abserr.max():.2e}  "
        f"max rel {max_rel:.2e}  median rel {med_rel:.2e}"
    )


def main():
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    np.random.seed(0)

    for n in sizes:
        print(f"\n{'='*60}")
        print(f"  N = {n:,}")
        print(f"{'='*60}")

        x_np = np.random.uniform(0.01, 50.0, size=n).astype(np.float32)
        x_mx = mx.array(x_np.tolist())

        # --- lgamma ---
        t_scipy = _bench("scipy  gammaln (CPU)", sp.gammaln, x_np)
        t_mlx = _bench("mlx    lgamma  (GPU)", lgamma, x_mx)
        print(f"  {'speedup lgamma':30s}  {t_scipy / t_mlx:.2f}x")

        # --- gamma ---
        t_scipy_g = _bench("scipy  gamma   (CPU)", sp.gamma, x_np)
        t_mlx_g = _bench("mlx    gamma   (GPU)", gamma, x_mx)
        print(f"  {'speedup gamma':30s}  {t_scipy_g / t_mlx_g:.2f}x")

        # --- digamma ---
        t_scipy_psi = _bench("scipy  digamma (CPU)", sp.digamma, x_np)
        t_mlx_psi = _bench("mlx    digamma (GPU)", digamma, x_mx)
        print(f"  {'speedup digamma':30s}  {t_scipy_psi / t_mlx_psi:.2f}x")

    # --- beta ---
    print(f"\n{'='*60}")
    print(f"  Beta function  (N = 100,000)")
    print(f"{'='*60}")
    a_np = np.random.uniform(0.1, 10.0, size=100_000).astype(np.float32)
    b_np = np.random.uniform(0.1, 10.0, size=100_000).astype(np.float32)
    a_mx = mx.array(a_np.tolist())
    b_mx = mx.array(b_np.tolist())
    t_scipy_b = _bench("scipy  beta     (CPU)", sp.beta, a_np, b_np)
    t_mlx_b = _bench("mlx    beta     (GPU)", beta, a_mx, b_mx)
    print(f"  {'speedup beta':30s}  {t_scipy_b / t_mlx_b:.2f}x")

    # --- accuracy (sweeps on x in [0.1, 100]) ---
    print(f"\n{'='*60}")
    print(f"  Accuracy on x in [0.1, 100], N = 10,000")
    print(f"{'='*60}")
    x_np = np.linspace(0.1, 100.0, 10_000).astype(np.float32)
    x_mx = mx.array(x_np.tolist())

    _accuracy("lgamma",  np.array(lgamma(x_mx).tolist()),  sp.gammaln(x_np))
    _accuracy("digamma", np.array(digamma(x_mx).tolist()), sp.digamma(x_np).astype(np.float32))

    # gamma overflows float32 above ~35; restrict range
    print(f"\n  Accuracy for gamma on x in [0.1, 30], N = 10,000")
    x_np_g = np.linspace(0.1, 30.0, 10_000).astype(np.float32)
    x_mx_g = mx.array(x_np_g.tolist())
    _accuracy("gamma",   np.array(gamma(x_mx_g).tolist()), sp.gamma(x_np_g).astype(np.float32))


if __name__ == "__main__":
    main()
