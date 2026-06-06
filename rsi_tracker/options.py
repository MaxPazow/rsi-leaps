from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_price(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")

    if T <= 0 or sigma <= 0:
        return max(0.0, S - K)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)


def bs_call_delta(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")

    if T <= 0 or sigma <= 0:
        return 1.0 if S > K else 0.0

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return math.exp(-q * T) * norm_cdf(d1)


def solve_strike_for_delta(
    S: float,
    target_delta: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> float:
    if not (0.0 < target_delta < 1.0):
        raise ValueError("target_delta must be between 0 and 1")

    low, high = 0.2 * S, 1.5 * S
    for _ in range(80):
        mid = 0.5 * (low + high)
        delta = bs_call_delta(S, mid, T, r, q, sigma)
        if delta > target_delta:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


def iv_scenarios(
    sigma_entry: float,
    sigma_longrun: float = 0.18,
    alpha: float = 0.6,
    shock: float = 0.10,
) -> dict[str, float]:
    return {
        "flat": sigma_entry,
        "mean_revert": max(0.05, sigma_entry * (1 - alpha) + sigma_longrun * alpha),
        "crush": max(0.05, sigma_entry - shock),
        "expand": sigma_entry + shock,
    }
