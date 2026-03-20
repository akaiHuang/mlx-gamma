"""
mlx-gamma: GPU-accelerated gamma functions for Apple MLX.

Provides lgamma, gamma, digamma, and beta -- the special functions
missing from MLX (see https://github.com/apple/mlx/issues/2030).
"""

from mlx_gamma.gamma import beta, digamma, gamma, lgamma

__all__ = ["lgamma", "gamma", "digamma", "beta"]
__version__ = "0.1.0"
