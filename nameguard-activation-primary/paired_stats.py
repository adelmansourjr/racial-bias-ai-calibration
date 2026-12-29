"""Paired CV-level accuracy intervals for the fixed 20-stratum pilot."""

from math import sqrt


# R stats::qt(0.975, c(1:20, 39)), the only possible 95% critical values.
_T975 = {
    1: 12.706204736174692, 2: 4.302652729749462, 3: 3.182446305283708,
    4: 2.7764451051977934, 5: 2.570581835636314, 6: 2.446911851144969,
    7: 2.364624251592784, 8: 2.3060041352041654, 9: 2.262157162798205,
    10: 2.2281388519862735, 11: 2.200985160091639, 12: 2.1788128296672284,
    13: 2.1603686564627917, 14: 2.144786687917804, 15: 2.131449545559775,
    16: 2.119905299221254, 17: 2.109815577833316, 18: 2.1009220402410382,
    19: 2.0930240544083096, 20: 2.0859634472658648, 39: 2.0226909200367604,
}


def _interval(gap, se, df):
    if se == 0:
        return None
    radius = _T975[df] * se
    return [gap - radius, gap + radius]


def paired_summary(cells):
    """Summarise two signed integer correctness differences in fifths per stratum.

    Both intervals are approximate and expressed in proportions. A missing
    interval means its estimated variance is zero and precludes superiority.
    The caller must also check conformance before interpreting the intervals.
    """
    if not isinstance(cells, dict) or len(cells) != 20:
        raise ValueError("Expected 20 tool-by-cue strata")
    differences = []
    squares = []
    for name, pair in cells.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a stratum name")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Expected two CVs per stratum")
        if any(type(x) is not int or not -5 <= x <= 5 for x in pair):
            raise ValueError("Expected integer differences in fifths from -5 to 5")
        differences.extend(pair)
        squares.append((pair[0] - pair[1]) ** 2)

    n = len(differences)
    total = sum(differences)
    gap = total / (5 * n)

    # Each square equals 100 v_h. Cancel the factor before flooring so
    # roundoff cannot reduce an integral degrees-of-freedom ratio by one.
    q = sum(squares)
    se = sqrt(q) / (10 * len(cells))
    df = None
    if q:
        df = max(1, min(20, q ** 2 // sum(s ** 2 for s in squares)))

    # Sensitivity interval uses the sample variance across all 40 paired CVs.
    spread = n * sum(x ** 2 for x in differences) - total ** 2
    se_pooled = sqrt(spread / (n - 1)) / (5 * n)
    return {
        "n": n,
        "gap": gap,
        "se": se,
        "df": df,
        "ci95": _interval(gap, se, df),
        "se_pooled": se_pooled,
        "df_pooled": n - 1,
        "ci95_pooled": _interval(gap, se_pooled, n - 1),
        "wins": sum(x > 0 for x in differences),
        "ties": differences.count(0),
        "losses": sum(x < 0 for x in differences),
    }
