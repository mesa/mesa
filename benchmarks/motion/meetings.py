"""Can meeting times be calculated on a torus, and with acceleration?"""

import time

import numpy as np
from encounters import SIZE, time_to_meet


def meet_accelerating(d, v, a, r):
    """Return when |d + v t + a t^2 / 2| = r first, from the roots of a quartic."""
    roots = np.roots([a @ a / 4, a @ v, v @ v + a @ d, 2 * d @ v, d @ d - r * r])
    real = roots[abs(roots.imag) < 1e-9].real
    return min((t for t in real if t > 0), default=np.inf)


def first_close(d, v, a, r, horizon, wrap):
    """Return the first sampled time that a pair is close."""
    t = np.linspace(0, horizon, 48001)[:, None]
    p = d + v * t + a * t * t / 2
    if wrap:
        p -= SIZE * np.round(p / SIZE)
    close = (p * p).sum(1) <= r * r
    return t[close.argmax(), 0] if close.any() else np.inf


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for name in ("torus", "acceleration"):
        wrong = grazing = met = 0
        for _ in range(3000):
            v = rng.normal(size=2)
            if name == "torus":
                d, a = rng.uniform(-SIZE / 2, SIZE / 2, 2), np.zeros(2)
                horizon = min(24.0, (SIZE - 2) / np.hypot(*v))
                t = time_to_meet(d[None], v[None], 2, horizon)[0]
            else:
                d, a, horizon = rng.uniform(-9, 9, 2), rng.normal(size=2) * 0.3, 24.0
                if np.hypot(*d) <= 2:
                    continue
                t = meet_accelerating(d, v, a, 2)
                t = t if t <= horizon else np.inf
            s = first_close(d, v, a, 2, horizon, name == "torus")
            met += np.isfinite(s)
            if np.isfinite(t) != np.isfinite(s):
                # Between two samples, a pair can touch without being seen
                p = d + v * t + a * t * t / 2 if np.isfinite(t) else np.zeros(2)
                p -= SIZE * np.round(p / SIZE)
                touches = np.isfinite(t) and abs(np.hypot(*p) - 2) < 1e-6
                grazing += touches
                wrong += not touches
            elif np.isfinite(t):
                wrong += not -1e-9 <= s - t < 24 / 48000 + 1e-9
        print(f"{name}: {met} of 3000 pairs meet, {wrong} wrong, "
              f"{grazing} touch between two samples")  # fmt: skip
    d, v = rng.uniform(-25, 25, (1000, 2)), rng.normal(size=(1000, 2))
    start = time.perf_counter()
    for _ in range(50):
        time_to_meet(d, v, 1, 20)
    print(
        f"straight, torus: {(time.perf_counter() - start) / 5e4 * 1e6:.2f} µs per pair"
    )
    start = time.perf_counter()
    for x, y in zip(d, v):
        meet_accelerating(x, y, y / 9, 1)
    print(
        f"accelerating:    {(time.perf_counter() - start) / 1e3 * 1e6:.0f} µs per pair"
    )
