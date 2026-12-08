"""0/1 Knapsack Blitz: exact solver, fastest variant.

Reads the batch from /input/<id>.in, writes one answer per case to
/output/<id>.out. Python 3.13, stdlib only, no network, deterministic.

Per case the cheapest exact method is chosen from the four bounds the
rules guarantee:
  * every usable item fits  -> sum of values
  * n <= 30 and both DPs expensive -> meet in the middle
  * n * W small   -> DP over capacity (C-level map/max slice trick)
  * n * sumV small -> DP over value (C-level map/min slice trick)
  * otherwise (unreachable under the stated bounds) -> Pareto frontier
"""
import os
from bisect import bisect_right
from itertools import accumulate


def dp_cap(ws, vs, W):
    """Max value with capacity W. dp[c] = best value using weight <= c.

    Two engines, picked by benchmark (crossover near W ~ 1000-2000):
    a tight reverse loop wins for small W (no slice-copy overhead per
    item); a list-comprehension slice update wins for large W.
    """
    dp = [0] * (W + 1)
    if W <= 1000:
        for w, v in zip(ws, vs):
            for c in range(W, w - 1, -1):
                nv = dp[c - w] + v
                if nv > dp[c]:
                    dp[c] = nv
    else:
        for w, v in zip(ws, vs):
            # dp[w:] = max(dp[w:], dp[:-w] + v); both slices are copies,
            # so the right-hand side is fully evaluated from the old dp.
            lim = W - w + 1
            dp[w:] = [a if a >= b else b
                      for a, b in zip(dp[w:], [x + v for x in dp[:lim]])]
    return dp[W]


def dp_val(ws, vs, W, total_v):
    """Min weight achieving each exact value; answer is the largest value
    whose min weight is <= W (via a suffix-min + binary search)."""
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in zip(ws, vs):
        dp[v:] = [a if a < b else b
                  for a, b in zip(dp[v:], [x + w for x in dp[:total_v + 1 - v]])]
    # suf[j] = min weight to reach value >= j; non-decreasing in j.
    suf = list(accumulate(dp[::-1], min))[::-1]
    return bisect_right(suf, W) - 1


def _subsets(ws, vs, W):
    res = [(0, 0)]
    for w, v in zip(ws, vs):
        res += [(a + w, b + v) for a, b in res if a + w <= W]
    return res


def _prune(pairs):
    """Keep only non-dominated (weight, value) pairs, sorted by weight,
    with strictly increasing values (prefix maxima)."""
    pairs.sort()
    bw = []
    bv = []
    best = -1
    for w, v in pairs:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    return bw, bv


def mitm(ws, vs, W):
    h = len(ws) // 2
    aw, av = _prune(_subsets(ws[:h], vs[:h], W))
    bw, bv = _prune(_subsets(ws[h:], vs[h:], W))
    if len(aw) > len(bw):
        aw, av, bw, bv = bw, bv, aw, av
    best = 0
    for w, v in zip(aw, av):
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            t = v + bv[i]
            if t > best:
                best = t
    return best


def pareto(ws, vs, W):
    """Pareto frontier fallback (only reachable if no bound holds)."""
    pts = [(0, 0)]
    for w, v in zip(ws, vs):
        pts = pts + [(a + w, b + v) for a, b in pts if a + w <= W]
        pts.sort()
        kept = []
        best = -1
        for a, b in pts:
            if b > best:
                best = b
                kept.append((a, b))
        pts = kept
    return pts[-1][1] if pts else 0


def solve_case(nums, i):
    n = nums[i]
    W = nums[i + 1]
    i += 2
    ws = []
    vs = []
    sum_w = 0
    sum_v = 0
    for _ in range(n):
        w = nums[i]
        v = nums[i + 1]
        i += 2
        if w <= W and v > 0:  # unusable or zero-value items never help
            ws.append(w)
            vs.append(v)
            sum_w += w
            sum_v += v
    m = len(ws)
    if m == 0:
        return i, 0
    if sum_w <= W:
        return i, sum_v
    cap_cost = m * W
    val_cost = m * sum_v
    if m <= 30 and cap_cost > 120000 and val_cost > 120000:
        ans = mitm(ws, vs, W)
    elif cap_cost <= val_cost:
        ans = dp_cap(ws, vs, W)
    elif val_cost <= 2000000:
        ans = dp_val(ws, vs, W, sum_v)
    else:
        ans = pareto(ws, vs, W)
    return i, ans


def main():
    # On the server the batch is mounted at /input and answers go to
    # /output; the local process driver instead passes stand-in
    # directories through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = sorted(os.listdir(in_dir))
    in_id = names[0][:-3] if names[0].endswith('.in') else names[0]
    with open(os.path.join(in_dir, names[0]), 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        i, ans = solve_case(nums, i)
        out.append(str(ans))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, in_id + '.out'), 'w') as f:
        f.write('\n'.join(out))
        f.write('\n')


if __name__ == '__main__':
    main()
