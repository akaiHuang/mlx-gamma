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


def main():
    sizes = [1_000, 10_000, 100_000, 1_000_000]

    for n in sizes:
        print(f"\n{'='*60}")
        print(f"  N = {n:,}")
        print(f"{'='*60}")

        x_np = np.random.uniform(0.01, 50.0, size=n).astype(np.float32)
        x_mx = mx.array(x_np.tolist())

        # --- lgamma ---
        t_scipy = _bench("scipy  gammaln (CPU)", sp.gammaln, x_np)
        t_mlx = _bench("mlx    lgamma  (GPU)", lgamma, x_mx)
        print(f"  {'speedup':30s}  {t_scipy / t_mlx:.1f}x")

        # --- digamma ---
        t_scipy_psi = _bench("scipy  digamma (CPU)", sp.digamma, x_np)
        t_mlx_psi = _bench("mlx    digamma (GPU)", digamma, x_mx)
        print(f"  {'speedup':30s}  {t_scipy_psi / t_mlx_psi:.1f}x")

        # --- accuracy check ---
        ref = sp.gammaln(x_np)
        ours = np.array(lgamma(x_mx).tolist())
        max_relerr = np.max(np.abs((ours - ref) / (np.abs(ref) + 1e-30)))
        print(f"  {'lgamma max |rel err|':30s}  {max_relerr:.2e}")

    # --- beta ---
    print(f"\n{'='*60}")
    print(f"  Beta function  (N = 100,000)")
    print(f"{'='*60}")
    a_np = np.random.uniform(0.1, 10.0, size=100_000).astype(np.float32)
    b_np = np.random.uniform(0.1, 10.0, size=100_000).astype(np.float32)
    a_mx = mx.array(a_np.tolist())
    b_mx = mx.array(b_np.tolist())
    _bench("scipy  beta     (CPU)", sp.beta, a_np, b_np)
    _bench("mlx    beta     (GPU)", beta, a_mx, b_mx)


if __name__ == "__main__":
    main()
