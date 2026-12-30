"""Correlation shifting and dynamic-programming correlation warping."""

import numpy as np
from scipy.signal import correlate, correlation_lags


def align_shifts(signals, reference=None, *, max_shift=20, intervals=None):
    """Align signals with bounded, FFT correlation shifts and edge padding."""
    signals = np.asarray(signals, dtype=float)
    if (
        signals.ndim != 2
        or not len(signals)
        or not np.isfinite(signals).all()
        or not isinstance(max_shift, (int, np.integer))
        or max_shift < 0
    ):
        raise ValueError("Invalid signals or maximum shift")
    reference = (
        signals.mean(axis=0)
        if reference is None
        else np.asarray(reference, dtype=float)
    )
    if reference.shape != (signals.shape[1],) or not np.isfinite(reference).all():
        raise ValueError("Reference must match signal length")
    intervals = [(0, signals.shape[1])] if intervals is None else list(intervals)
    output = signals.copy()
    shifts = np.zeros((len(signals), len(intervals)), dtype=int)
    last = 0
    for interval, (start, stop) in enumerate(intervals):
        if not 0 <= start < stop <= signals.shape[1] or start < last:
            raise ValueError(
                "Intervals must be ordered, disjoint and inside the signal"
            )
        last = stop
        segment = reference[start:stop]
        lags = correlation_lags(len(segment), len(segment))
        valid = np.abs(lags) <= max_shift
        for sample, signal in enumerate(signals[:, start:stop]):
            if np.std(segment) < 1e-14 or np.std(signal) < 1e-14:
                continue
            score = correlate(
                segment - segment.mean(),
                signal - signal.mean(),
                mode="full",
                method="fft",
            )
            selected = int(lags[valid][np.argmax(score[valid])])
            shifts[sample, interval] = selected
            indices = np.clip(np.arange(len(signal)) - selected, 0, len(signal) - 1)
            output[sample, start:stop] = signal[indices]
    return output, shifts


def _correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-14 else 0.0


def correlation_optimized_warping(signal, reference, *, segment_length=20, slack=4):
    """Continuous piecewise-linear warping maximizing segment correlations."""
    signal = np.asarray(signal, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if (
        signal.ndim != 1
        or signal.shape != reference.shape
        or len(signal) < 4
        or not np.isfinite(signal).all()
        or not np.isfinite(reference).all()
        or not isinstance(segment_length, (int, np.integer))
        or segment_length < 3
        or not isinstance(slack, (int, np.integer))
        or slack < 0
    ):
        raise ValueError("Invalid signal, reference, segment length or slack")
    n = len(signal)
    count = max(1, int(np.ceil((n - 1) / segment_length)))
    target = np.rint(np.linspace(0, n - 1, count + 1)).astype(int)
    candidates = [np.array([0])]
    for knot in target[1:-1]:
        candidates.append(np.arange(max(1, knot - slack), min(n - 2, knot + slack) + 1))
    candidates.append(np.array([n - 1]))
    score = np.array([0.0])
    parents = []
    for index in range(count):
        a, b = target[index : index + 2]
        left, right = candidates[index : index + 2]
        next_score = np.full(len(right), -np.inf)
        parent = np.full(len(right), -1, dtype=int)
        target_segment = reference[a : b + 1]
        for j, end in enumerate(right):
            for i, start in enumerate(left):
                if (
                    end <= start
                    or abs((end - start) - (b - a)) > slack
                    or not np.isfinite(score[i])
                ):
                    continue
                resampled = np.interp(
                    np.linspace(start, end, b - a + 1), np.arange(n), signal
                )
                value = (
                    score[i]
                    + (b - a) * _correlation(target_segment, resampled)
                    - 1e-8 * abs(end - b)
                )
                if value > next_score[j]:
                    next_score[j], parent[j] = value, i
        parents.append(parent)
        score = next_score
    if not np.isfinite(score).any():
        raise ValueError("No feasible continuous warping path")
    source = [n - 1]
    state = int(np.argmax(score))
    for index in range(count - 1, -1, -1):
        state = parents[index][state]
        source.append(int(candidates[index][state]))
    source = np.asarray(source[::-1])
    warp = np.interp(np.arange(n), target, source)
    return np.interp(warp, np.arange(n), signal), warp
