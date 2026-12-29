"""Generate or check the LaTeX result table and interval plot from public counts."""
from decimal import Decimal, ROUND_HALF_UP
from math import ceil, floor
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "nameguard-accuracy-recovery" / "results"


def pct(v):
    if v is None:
        return r"\textemdash"
    return str((Decimal(str(v)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def table(t):
    rows = [
        ("Refer every case", "review_all"),
        ("Native A/B", "native"),
        ("Protected A/B", "original"),
        ("Protected A/B, margin $>0.5$", "threshold"),
        ("Phrase rule", "rule"),
        ("Block 24", "block24"),
        ("Blocks 12 and 24 on named states", "native_activation"),
        ("Protected blocks 12 and 24", "activation"),
        ("Same head and rule on named states", "native_combined"),
        ("Protected head and rule", "combined"),
    ]
    body = []
    for label, key in rows:
        d = t[key]
        row = [label, f"{d['correct']}/{d['n']}"] + [
            pct(d[metric]) for metric in ("accuracy", "sensitivity", "specificity", "balanced_accuracy")
        ]
        if key == "combined":
            body += [r"\midrule"]
            row = [r"\textbf{" + entry + "}" for entry in row]
        body.append(" & ".join(row) + r" \\")
    return r"""\begin{table}[!htbp]
\centering\small
\caption[Agreement on 160 fresh CV excerpts]{Agreement with majority labels. The three named paths have five responses per CV. Every CV has the same weight. Rates are percentages. Sensitivity and specificity measure recovery of support and review respectively. Balanced accuracy (BA) averages those rates. Standalone activation heads use a cutoff of 0.5.}
\label{tab:readout}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Scoring path & Correct & Acc. & Sens. & Spec. & BA \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\end{table}
"""


def plot(contrasts):
    rows = [
        ("Hybrid vs native A/B", "combined_minus_native"),
        ("Hybrid vs protected A/B", "combined_minus_original"),
        ("Hybrid vs phrase rule", "combined_minus_rule"),
        ("Hybrid vs named hybrid", "combined_minus_native_combined"),
        ("Head alone vs native A/B", "activation_minus_native"),
        ("Protected vs native A/B", "original_minus_native"),
    ]
    lo = min(-5, 5 * floor(min(d["ci95"][0] * 20 for d in contrasts.values())))
    hi = max(5, 5 * ceil(max(d["ci95"][1] * 20 for d in contrasts.values())))
    step = 5 if hi-lo <= 35 else 10
    lines = [r"""\begin{figure}[!htbp]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,font=\footnotesize\sffamily]
\fill[soft] (-4.5,3.18) rectangle (10.3,3.82);
\node[anchor=west,text=charcoal] at (-4.43,4.14) {Paired comparison};
\node[anchor=east,text=charcoal] at (10.23,4.14) {Difference [95\% interval]};"""]
    def x(pp):
        return round(6.05 * (pp-lo)/(hi-lo), 4)
    for tick in range(lo, hi+1):
        if tick % step:
            continue
        shade = "ink!65" if not tick else "ink!16"
        lines.append(rf"\draw[{shade}] ({x(tick)},.34) -- ({x(tick)},3.8);")
        lines.append(rf"\node[below] at ({x(tick)},.31) {{$ {tick} $}};")
    for i, (label,key) in enumerate(rows):
        d = contrasts[key]
        low, high = d["ci95"]
        y = round(3.50 - .58*i, 2)
        left, mid, right = (x(n*100) for n in (low, d["gap"], high))
        col = "teal" if i == 0 else "charcoal"
        lines.append(rf"\node[anchor=west,text={col}] at (-4.43,{y}) {{{label}}};")
        lines.append(rf"\draw[{col},line width=1pt] ({left},{y}) -- ({right},{y});")
        lines.append(rf"\fill[{col}] ({mid},{y}) circle (2.25pt);")
        legend = f"{pct(d['gap'])}\\ [{pct(low)},\\,{pct(high)}]"
        lines.append(rf"\node[anchor=east,text={col}] at (10.23,{y}) {{$ {legend} $}};")
    return "\n".join(lines) + r"""
\node[text=charcoal] at (3.025,-.46) {Accuracy difference (percentage points)};
\end{tikzpicture}
\caption[Paired accuracy differences across scoring paths]{Each dot gives the first method minus the second on the same 160 excerpts. Positive values favour the first. The shaded row is the primary contrast. Other intervals are descriptive, without adjustment for multiple comparisons. The named hybrid transfers the same weights and rule to the unrestricted states.}
\label{fig:readout}
\end{figure}
"""


def generate(check=True):
    data = json.loads((RESULTS / "metrics.json").read_text())
    outputs = {"table-readout.tex": table(data["results"]), "fig-readout.tex": plot(data["contrasts"])}
    for name, contents in outputs.items():
        if check:
            if (HERE/name).read_text() != contents:
                raise ValueError(f"Stale readout artifact {name}")
        else:
            (HERE/name).write_text(contents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    generate(not parser.parse_args().write)
