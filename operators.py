"""Numerical operators for the SPARE inference path."""

import hashlib
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.signal import find_peaks
from scipy.stats import rankdata

FS = 2000
NFFT = 256
FREQ = np.fft.rfftfreq(NFFT, 1 / FS)
BAND = np.searchsorted([150.0, 350.0], FREQ, side="right")
POWER_FLOOR = 1e-8
EPS = 1e-10
EDGE = 32
LAGS = np.array([-4, -2, 0, 2, 4])
LOCAL_HALF, MIN_OBS, MIN_PAIR = 32, 8, 4


def pos_solve(C, b):
    return cho_solve(cho_factor(C, check_finite=False), b, check_finite=False)


def maps(ac, L):
    tids = np.arange(L + 2 * EDGE)
    oo = np.r_[tids[:EDGE], tids[-EDGE:]]
    gg = tids[EDGE : EDGE + L]
    S = toeplitz(ac[: len(tids)]) + np.eye(len(tids)) * 1.0e-6
    w = pos_solve(S[np.ix_(oo, oo)], S[np.ix_(oo, gg)]).T
    c = S[np.ix_(gg, gg)] - w @ S[np.ix_(oo, gg)]
    return w, np.linalg.cholesky((c + c.T) * 0.5)


def make_parent(model):
    @lru_cache(None)
    def mapping(ch, L):
        return {a: maps(model[k][ch], L) for a, k in [("o", "ownacf"), ("r", "resacf")]}

    @lru_cache(None)
    def projected(ch, remaining):
        full = np.flatnonzero(np.arange(12) != ch)
        sel = np.flatnonzero(np.tile(np.isin(full, remaining), 5))
        pr = model["precision"][ch]
        if len(sel) == 55:
            return model["mean"][ch], pr
        cov = pos_solve(pr, np.eye(55))[np.ix_(sel, sel)]
        return model["mean"][ch, sel], pos_solve(cov, np.eye(len(sel)))

    def one(x, ch, L, ncov):
        others = tuple(np.flatnonzero(np.isfinite(x[516 : 516 + L]).all(0)))
        assert len(others) == ncov and ch not in others
        mp = mapping(ch, L)
        ref = np.r_[4:516, 516 + L : 1028 + L]
        edge = np.r_[484:516, 516 + L : 548 + L]
        gap = np.arange(516, 516 + L)
        yy = x[ref, ch]
        mu = yy.mean()
        sd = max(yy.std(), 1e-12)
        Y = (yy - mu) / sd
        aux = x[:, others]
        am = np.nanmean(aux[ref], axis=0)
        asc = np.maximum(np.nanstd(aux[ref], axis=0), 1e-12)
        cv = (aux - am) / asc

        def feat(t):
            return cv[t[:, None] + LAGS].reshape(len(t), -1)

        X = feat(ref)
        ok = np.isfinite(X).all(1)
        X = X[ok]
        Y = Y[ok]
        XE = feat(edge)
        XG = feat(gap)
        ev = (x[edge, ch] - mu) / sd
        if len(X) < 55 or not np.isfinite(XE).all() or not np.isfinite(XG).all():
            own = mu + sd * (mp["o"][0] @ ev)
            mean = global_mean = ranks = own
        else:
            w0, prec = projected(ch, others)
            v = model["sigma"][ch]
            w = pos_solve(prec + X.T @ X / v, prec @ w0 + X.T @ Y / v)
            shape = XG @ w + mp["r"][0] @ (ev - XE @ w)
            mean = mu + sd * shape
            global_mean = mu + sd * (XG @ w0 + mp["r"][0] @ (ev - XE @ w0))
            near = x[np.r_[468:516, 516 + L : 564 + L], ch]
            ranks = np.full(L, mu)
            if np.ptp(shape) >= 1e-12:
                ranks[np.argsort(shape, kind="stable")] = np.quantile(
                    near, (np.arange(L) + 0.5) / L
                )
        return global_mean, ranks, mean

    return one


def _runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in bounds.reshape(-1, 2)]


def _power(x):
    # Estimate AC power only. Every segment uses the same per-sample normalization.
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft((x - x.mean()) * w, n=NFFT)) ** 2
    p[1:-1] *= 2
    return p / (NFFT * (w @ w))


def band_energy(signal):
    x = np.asarray(signal, dtype=float)
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft(x * w, n=NFFT)) ** 2
    p[1:-1] *= 2
    return np.bincount(BAND, p / (NFFT * (w @ w)), minlength=3)


def features(left, right, base):
    return np.log(
        np.r_[
            band_energy(left),
            band_energy(right),
            np.sqrt(np.mean(left**2)),
            np.sqrt(np.mean(right**2)),
            left.std(),
            right.std(),
            abs(right[0] - left[-1]),
            band_energy(base),
        ]
        + EPS
    )


def template(y, m, ch, key, seed):
    # The spectral forecast requires a contiguous gap and observed flanks.
    ((a, b),) = _runs(m)
    n = b - a
    if a < 8 or len(y) - b < 8 or n <= 8 or max(a, len(y) - b) < 32:
        return None
    left = y[max(0, a - 30) : a].astype(float)
    right = y[b : min(len(y), b + 30)].astype(float)
    sigma = float(np.r_[left, right].std())
    if sigma < 1e-12:
        return None
    base = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    source = y[:a] if a >= len(y) - b else y[b:]
    f = np.fft.rfftfreq(n, d=1 / FS)
    bands = np.searchsorted([150.0, 350.0], f, side="right")
    amp = np.sqrt(np.interp(f, FREQ, _power(source.astype(float))))
    amp[0] = 0.0
    target = np.bincount(BAND, (_power(left) + _power(right)) / 2, minlength=3)
    weights = np.full(len(f), 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    proxy = np.bincount(bands, weights * amp**2, minlength=3)
    amp *= np.sqrt(target / (proxy + POWER_FLOOR))[bands]
    token = f"{seed}|fold1|{key}|{ch}|{a}"
    seed64 = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
    phase = np.random.default_rng(seed64).uniform(-np.pi, np.pi, size=len(f))
    phase[0] = 0.0
    if n % 2 == 0:
        phase[-1] = 0.0 if phase[-1] >= 0 else np.pi
    phase_id = hashlib.sha256(phase.tobytes()).hexdigest()[:16]
    return (a, b, left, right, sigma, base, bands, amp * np.exp(1j * phase), phase_id)


def tapered(z, n):
    k = 4
    r = np.fft.irfft(z, n=n)
    k = min(k, n // 2)
    t = np.ones(n)
    ramp = np.arange(k) / k
    ramp = (1 - np.cos(np.pi * ramp)) / 2
    t[:k] = ramp
    t[-k:] = ramp[::-1]
    return (r - np.average(r, weights=t)) * t


def events(y, prom):
    return (
        find_peaks(y, prominence=prom, distance=3)[0],
        find_peaks(-y, prominence=prom, distance=3)[0],
    )


def f1_to_template(y, ev, prom):
    pred = events(y, prom)
    hit = n = 0
    for a, b in zip(ev, pred):
        # Sorted equal-polarity events, maximal number of pairs within two samples.
        n += len(a) + len(b)
        i = j = 0
        while i < len(a) and j < len(b):
            if b[j] < a[i] - 2:
                j += 1
            elif a[i] < b[j] - 2:
                i += 1
            else:
                hit += 1
                i += 1
                j += 1
    return 2 * hit / n if n else 1.0


def order(loss):
    return (rankdata(np.round(loss, 12), method="average") - 1) / max(1, len(loss) - 1)


def select(c, g, r, w, prom):
    length = len(c)
    low = np.fft.rfftfreq(length, 1 / 2000) < 150
    split = np.fft.irfft(np.where(low, np.fft.rfft(c), np.fft.rfft(r)), n=length)
    ordinal = np.empty(length)
    ordinal[np.argsort(r, kind="stable")] = np.sort(c)
    raw = [c, g, r, split, ordinal]
    raw += [
        (1 - a) * c + a * x for x in (r, g, split, ordinal) for a in (0.25, 0.5, 0.75)
    ]
    target_wl = np.abs(np.diff(w)).sum()
    candidates = list(raw)
    for x in raw:
        multiplier = np.clip(target_wl / max(np.abs(np.diff(x)).sum(), 1e-12), 0.5, 2)
        candidates.append(x.mean() + multiplier * (x - x.mean()))
    v = np.asarray(candidates)
    assert v.shape == (34, length)
    err = v - c
    mse = (err**2).mean(1)
    point = 0.5 * (order(abs(err).mean(1)) + order(np.sqrt(mse)))
    gd = g - g.mean()
    vd = v - v.mean(1, keepdims=True)
    den = np.linalg.norm(gd) * np.linalg.norm(vd, axis=1)
    corr = np.divide(vd @ gd, den, out=np.zeros(len(v)), where=den > 1e-12)
    ref = events(r, prom)
    event_loss = 1 - np.array([f1_to_template(x, ref, prom) for x in v])
    total = point + order(1 - corr) + order(event_loss)
    choice = np.lexsort((np.arange(len(v)), mse, np.round(total, 12)))[0]
    return v[choice], choice


def apply_c1(q, obs, eps):
    b, l, r, a = obs.T
    left = l + np.clip(l - b, -eps, eps)
    right = r - np.clip(a - r, -eps, eps)
    p = q.copy()
    p[:, 0] = left
    p[:, -1] = right
    target = np.column_stack([2 * left - l, 2 * right - r])
    resid = p[:, [1, -2]] - target
    err = np.abs(resid).max(1)
    weight = np.maximum(
        1, np.divide(err, eps, out=np.where(err > 0, np.inf, 2.0), where=eps > 0) - 1
    )
    p[:, [1, -2]] = target + resid / (1 + weight[:, None])
    return p


def local_rho(series: np.ndarray, miss: np.ndarray, half: int = LOCAL_HALF):
    """缺口两侧各取至多 half 个观测点，估局部一阶自相关。估不了返回 None。"""
    obs = np.flatnonzero(~miss)
    if obs.size < MIN_OBS:
        return None
    gaps = np.flatnonzero(np.diff(obs) > 1)
    if gaps.size:
        first = obs[: gaps[0] + 1]
        last = obs[gaps[-1] + 1 :]
    else:
        first = obs
        last = obs
    seg = np.unique(np.concatenate([first[-half:], last[:half]]))
    if seg.size < MIN_OBS:
        return None
    adjacent = (seg[1:] - seg[:-1]) == 1
    if adjacent.sum() < MIN_PAIR:
        return None
    a = series[seg[1:]][adjacent]
    b = series[seg[:-1]][adjacent]
    den = float((b * b).sum())
    if den <= 1e-12:
        return None
    return float(min(max(float((a * b).sum()) / den, 0.01), 0.9999))


def ar1_bridge(series: np.ndarray, miss: np.ndarray, rho: float) -> np.ndarray:
    """一阶自回归的双侧马尔可夫桥接。缺口贴边时退化为单侧外推。"""
    out = series.copy()
    if not miss.any():
        return out
    obs = ~miss
    if not obs.any():
        out[miss] = 0.0
        return out
    rho = float(min(max(rho, 1e-6), 0.9999))
    idx = np.flatnonzero(miss)
    oidx = np.flatnonzero(obs)
    if oidx.size == 1:
        out[miss] = (rho ** np.abs(idx - oidx[0])) * series[oidx[0]]
        return out
    pos = np.searchsorted(oidx, idx)
    has_l = pos > 0
    has_r = pos < oidx.size
    lp = oidx[np.clip(pos - 1, 0, oidx.size - 1)]
    rp = oidx[np.clip(pos, 0, oidx.size - 1)]
    dL = (idx - lp).astype(np.float64)
    dR = (rp - idx).astype(np.float64)
    val = np.zeros(idx.size)

    both = has_l & has_r
    if both.any():
        b1, b2 = dL[both], dR[both]
        den = 1.0 - rho ** (2.0 * (b1 + b2))
        num = (rho**b1) * (1.0 - rho ** (2.0 * b2)) * series[lp[both]] + (rho**b2) * (
            1.0 - rho ** (2.0 * b1)
        ) * series[rp[both]]
        val[both] = num / np.maximum(den, 1e-12)

    left_only = has_l & ~has_r
    if left_only.any():
        val[left_only] = (rho ** dL[left_only]) * series[lp[left_only]]
    right_only = has_r & ~has_l
    if right_only.any():
        val[right_only] = (rho ** dR[right_only]) * series[rp[right_only]]

    out[miss] = val
    return out
