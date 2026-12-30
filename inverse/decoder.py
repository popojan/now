"""
Decode cell readings into the minute identifier k and the signature period P.

A reading is 7 signed confidences, one per cell in CELL_VALUES order: +1 filled,
-1 empty, 0 unknown. Anything not seen stays unknown; it is never guessed.

1. fit_timeline: place frames on a line of clock seconds, second = phase + rate * frame
2. per clock second, add up the evidence for each valid cell combination
3. solve: exact search over k (and P), digit by digit with carries, keeping the
   runner-up, so an undetermined answer shows as a zero margin
"""

import math
from dataclasses import dataclass, field

import numpy as np

from clock_inverse import CELL_VALUES, MASKS_FOR_SECOND, ORDERING, PERIOD, perm

# All valid combinations, flattened, as +1/-1 per cell
_OPTIONS = [(s, i, m) for s in range(60) for i, m in enumerate(MASKS_FOR_SECOND[s])]
_SIGNS = np.array([[1 if m >> b & 1 else -1 for b in range(7)] for _, _, m in _OPTIONS], dtype=float)
_FIRST = [next(j for j, o in enumerate(_OPTIONS) if o[0] == s) for s in range(60)]

# Digits of k, least significant first: (clock second, base)
DIGITS = [(s, base) for base in (4, 2, 3)
          for s in reversed(range(60)) if len(ORDERING[s]) == base]

MIN_MARGIN = 0.5      # misread cells separating the answer from the runner-up
MIN_HIT_RATE = 0.6    # share of usable frames that must agree with the timeline
MAX_JOINT_MINUTES = 5  # enough to find P; the rest then only refine k
BURST_WEIGHT = 0.3    # consecutive misread seconds: something covers the clock


@dataclass
class Timeline:
    phase: float      # clock seconds at frame 0, 0 <= phase < 60
    rate: float       # clock seconds per frame
    hit_rate: float   # share of usable frames showing the second they should
    cost: float       # mean misread cells per usable frame, clipped at 2


@dataclass
class Decoded:
    status: str       # ok | no_clock | incomplete | signature_unknown
    k: int = None     # minute on display at frame 0
    P: int = 1
    P_known: bool = False   # measured or given, not just assumed to be 1
    margin: float = 0.0
    matched: int = 0        # of the 60 seconds, how many were read exactly as decoded
    missing: list = field(default_factory=list)  # seconds that carry data, never read
    timeline: Timeline = None

    @property
    def start_second(self):
        return int(self.timeline.phase)


def mask_to_reading(mask):
    return [1.0 if mask >> b & 1 else -1.0 for b in range(7)]


def cells_to_reading(cells):
    """Set of visible cells -> reading; None -> all unknown."""
    if cells is None:
        return [0.0] * 7
    return [1.0 if c in cells else -1.0 for c in CELL_VALUES]


def option_costs(readings):
    """Weight of misread cells for each frame and each valid combination."""
    readings = np.asarray(readings, dtype=float).reshape(-1, 7)
    return (np.abs(readings).sum(1)[:, None] - readings @ _SIGNS.T) / 2


def second_costs(costs):
    return np.minimum.reduceat(costs, _FIRST, axis=1)


def _scan(clipped4, x, rates):
    """Total cost for each rate and each phase in quarter seconds."""
    shift = np.floor(4 * rates[:, None] * x[None, :]).astype(np.int64)
    out = np.zeros((len(rates), 240))
    j = np.arange(240)
    for n in range(len(x)):
        out += clipped4[n][(j[None, :] + shift[:, n][:, None]) % 240]
    return out


def fit_timeline(readings, rate_hints=(0.5, 1.0, 2.0, 4.0), wide=False):
    """
    Find phase and rate so that frame n shows second floor(phase + rate * n) mod 60.

    rate_hints: likely clock seconds per frame; searched to within 3%.
    wide: if no hint fits, scan all rates up to 3 s per frame.
    Returns Timeline or None when no frame is usable.
    """
    readings = np.asarray(readings, dtype=float).reshape(-1, 7)
    usable = np.flatnonzero(np.abs(readings).sum(1) >= 3)
    if len(usable) < 2:
        return None
    costs = np.minimum(second_costs(option_costs(readings[usable])), 2.0)
    first, last = usable[0], usable[-1]

    def best_of(rates, lo, hi):
        inside = np.flatnonzero((usable >= lo) & (usable <= hi))
        if len(inside) < 2:
            return 2.0, 0.0, 0.0, lo, hi
        pick = inside[np.unique(np.linspace(0, len(inside) - 1, 120).astype(int))]
        total = _scan(np.repeat(costs[pick], 4, axis=1), usable[pick].astype(float), rates)
        r, p = np.unravel_index(np.argmin(total), total.shape)
        return total[r, p] / len(pick), rates[r], p / 4, lo, hi

    def windows(size):
        """The start and the end of the clip, in case one of them is spoilt."""
        size = max(8, min(size, last - first))
        return {(first, first + size), (last - size, last)}

    found = min(best_of(np.arange(h * 0.97, h * 1.03, 0.25 / (hi - lo)), lo, hi)
                for h in rate_hints for lo, hi in windows(int(90 / h)))
    if wide and found[0] > 0.6:
        found = min([found] + [best_of(np.arange(0.01, 3.0, 0.25 / (hi - lo)), lo, hi)
                               for lo, hi in windows(120)])
    # The longer the window, the finer the rate: widen it until it holds the clip
    _, rate, phase, lo, hi = found
    step = 0.25 / (hi - lo)
    while lo > first or hi < last:
        size = hi - lo
        lo, hi = max(first, lo - size // 2), min(last, hi + size // 2)
        finer = 0.25 / (hi - lo)
        _, rate, phase, _, _ = best_of(rate + np.arange(-2 * step, 2 * step, finer), lo, hi)
        step = finer

    # Refine on every frame. All settings that fit equally well form one patch; at
    # one frame per second it is wide, so aim for its middle, away from the ticks
    x = usable.astype(float)
    middle = (x[0] + x[-1]) / 2
    row = np.arange(len(x))
    rates = rate + np.linspace(-1.5, 1.5, 21) / max(8, last - first)
    phases = phase + rate * middle + np.arange(-10, 11) * 0.1
    total = np.array([[costs[row, np.floor(p + r * (x - middle)).astype(int) % 60].sum()
                       for p in phases] for r in rates])
    ties = np.argwhere(total <= total.min() + 1e-6)
    r, p = ties[np.argmin(np.abs(ties - ties.mean(0)).sum(1))]
    rate = float(rates[r])
    phase = float(phases[p] - rate * middle)
    per_frame, _, _ = _frame_costs(costs, phase + rate * x)
    return Timeline(phase % 60, rate, float((per_frame < 0.5).mean()), float(per_frame.mean()))


def _frame_costs(costs, u, slack=0.3):
    """
    Cost, clock second and doubt per frame; near a tick it may show either side.
    """
    row = np.arange(len(u))
    early, late = np.floor(u - slack).astype(int), np.floor(u + slack).astype(int)
    a, b = costs[row, early % 60], costs[row, late % 60]
    second = np.where(a < b, early, np.where(b < a, late, np.floor(u).astype(int)))
    cost = np.minimum(a, b)
    # A perfect reading of the second next door is a late or early frame, not a misread
    # one. A misread cell 1 looks the same, so such a frame proves nothing.
    before, after = np.floor(u - 0.6).astype(int), np.floor(u + 0.6).astype(int)
    next_door = np.minimum(costs[row, before % 60], costs[row, after % 60])
    return cost, second, (cost >= 0.75) & (next_door < 0.25)


def collect_evidence(readings, timeline):
    """
    Returns {(minute, second): array of costs, one per combination}; the minute
    counts from the one on display at frame 0. Seconds not read are absent.
    """
    readings = np.asarray(readings, dtype=float).reshape(-1, 7)
    _, second, doubtful = _frame_costs(second_costs(option_costs(readings)),
                                       timeline.phase + timeline.rate * np.arange(len(readings)))
    sums, counts = {}, {}
    for n in np.flatnonzero((np.abs(readings).sum(1) >= 3) & ~doubtful):
        key = int(second[n])
        if key < 0:
            continue
        sums[key] = sums.get(key, 0) + readings[n]
        counts[key] = counts.get(key, 0) + 1

    per_second = {}
    for key, total in sums.items():
        all_costs = option_costs(total / counts[key])[0]
        s = key % 60
        per_second[key] = all_costs[_FIRST[s]:_FIRST[s] + len(ORDERING[s])]

    bad = {key for key, c in per_second.items() if c.min() >= 0.75}
    return {divmod(key, 60): c * (BURST_WEIGHT if key in bad and {key - 1, key + 1} & bad else 1.0)
            for key, c in per_second.items()}


def solve(evidence, P=None):
    """
    Cheapest (k, P) with k + m * P on display in minute m. P=None searches P too.

    Works up from the least significant digit. A state is the carry of each minute;
    each keeps its two cheapest candidates, so the runner-up is exact.
    Returns (k, P, cost, margin).
    """
    minutes = sorted({m for m, _ in evidence})
    states = {(0,) * len(minutes): [(0.0, 0, 0)]}
    place, rest = 1, P
    for second, base in DIGITS:
        rows = [(i, m, evidence.get((m, second))) for i, m in enumerate(minutes)]
        if P is None:
            p_digits = range(base)
        else:
            rest, digit = divmod(rest, base)
            p_digits = (digit,)
        following = {}
        for carries, found in states.items():
            for p in p_digits:
                for d in range(base):
                    carry, cost = [], 0.0
                    for i, m, options in rows:
                        c, shown = divmod(d + m * p + carries[i], base)
                        carry.append(c)
                        if options is not None:
                            cost += options[shown]
                    bucket = following.setdefault(tuple(carry), [])
                    bucket.extend((f[0] + cost, f[1] + d * place, f[2] + p * place) for f in found)
        states = {c: sorted(f)[:2] for c, f in following.items()}
        place *= base
    ranked = sorted(f for found in states.values() for f in found)[:2]
    cost, k, p = ranked[0]
    return k, (p if P is None else P), float(cost), float(ranked[1][0] - cost)


def decode(readings, P=None, timeline=None, rate_hints=(0.5, 1.0, 2.0, 4.0)):
    """Decode a sequence of readings, one per frame. P: signature period if known."""
    timeline = timeline or fit_timeline(readings, rate_hints, wide=True)
    if timeline is None or timeline.hit_rate < MIN_HIT_RATE:
        return Decoded('no_clock', timeline=timeline)

    evidence = collect_evidence(readings, timeline)
    minutes = sorted({m for m, _ in evidence})
    seen = {s for _, s in evidence}
    missing = sorted(s for s, _ in DIGITS if s not in seen)
    result = Decoded('ok', P=P or 1, P_known=P is not None, missing=missing, timeline=timeline)

    result.k, _, cost, result.margin = solve(evidence, result.P)
    if P is None and len(minutes) > 1:
        # The best-covered run of minutes says whether P is 1, something else, or open
        size = min(MAX_JOINT_MINUTES, len(minutes))
        start = max(range(len(minutes) - size + 1),
                    key=lambda i: sum(m in minutes[i:i + size] for m, _ in evidence))
        window = {key: c for key, c in evidence.items() if key[0] in minutes[start:start + size]}
        _, joint_P, joint_cost, joint_margin = solve(window)
        _, _, plain_cost, _ = solve(window, 1)
        if joint_margin >= MIN_MARGIN:
            result.P_known = True
            if joint_P != 1:
                result.P = joint_P
                result.k, _, cost, result.margin = solve(evidence, joint_P)
        elif plain_cost - joint_cost >= 1.0:
            result.status = 'signature_unknown'
            return result

    if result.margin < MIN_MARGIN:
        result.status = 'incomplete'

    exact = set()
    shown = {m: perm((result.k + m * result.P) % PERIOD) for m in minutes}
    for (m, s), c in evidence.items():
        if c[shown[m][s]] < 0.5 and c[shown[m][s]] <= c.min():
            exact.add(s)
    result.matched = len(exact)
    return result


def split_signature(k, P, N=None):
    """
    Undo k = minute * P + N (mod PERIOD). Returns (minute, N).

    Without N this assumes the product has not wrapped, i.e. minute < PERIOD / P.
    With N it is exact for any P coprime with 6.
    """
    if N is None:
        return divmod(k, P)
    if math.gcd(P, 6) == 1:
        return (k - N) * pow(P, -1, PERIOD) % PERIOD, N
    minute, remainder = divmod((k - N) % PERIOD, P)
    if remainder:
        raise ValueError(f"k={k} does not carry signature P={P}, N={N}")
    return minute, N
