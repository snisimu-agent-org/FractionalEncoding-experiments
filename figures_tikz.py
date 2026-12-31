"""Publication renderer for the E1/E2 figures: standalone TikZ/pgfplots.

Why this exists alongside ``e1_plot.py`` / ``e2_plot.py``: those render PNG
previews with matplotlib and are the exploratory view. The submitted paper
needs figures that are (a) vector, (b) legible when printed in black and
white, and (c) typeset in the document's own font. This module emits
standalone LaTeX that satisfies all three and depends only on the standard
library, so the paper's figures can be rebuilt in any TeX environment even
where matplotlib is unavailable.

Black-and-white safety is structural, not a colour choice: every distinction
a reader must make is carried by *marker shape*, *marker fill* or *line
style*, and colour is only ever redundant reinforcement.

  E1  filled marker = complete, open marker = incomplete (sampled points are
      classified by certify_complete(), see there); solid step line =
      Pareto front; dashed vertical + open square = sequential-counter
      baseline; cross = published anchor.
  E2  each opening-order path gets its own (line style, marker) pair --
      solid/*, dashed/square, dash-dot/diamond, dotted/triangle -- so the
      four polylines remain separable with no colour at all.

Usage:
    python figures_tikz.py [--e1-csv ...] [--e2-csv ...] [--outdir figures]

Writes ``e1_pareto.tex`` and ``e2_paths.tex``; compile each with pdflatex to
get the ``.pdf`` figures of the paper.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import OrderedDict

# Panel geometry (real dimensions -- the figure is included at its natural
# size scaled to \linewidth, so these are close to what lands on paper).
# Geometry is chosen so the standalone's bounding box comes out at or just
# under the paper's \linewidth (398.34pt = 140mm for jsat.cls, since the
# 2026-09-11 class conversion; it was 345pt under the 10pt article class,
# which is why the panels grew from 3.0cm x 1.95cm to 3.75cm x 2.4cm). That makes
# \includegraphics[width=\linewidth] a ~1:1 placement, which is what lets the
# font sizes below be trusted: figure text lands on paper at the size it was
# set, and the lab convention is that the smallest glyph in a figure is at
# least 60% of body text -- 6pt for a 10pt paper. Scaling a figure down after
# the fact silently violates that, which is how the draft PNGs ended up with
# ~3pt tick labels.
# 2026-10-10 (review item D7): two columns of 5.9cm x 3.4cm panels instead of
# three columns of 3.75cm x 2.4cm, so that tick labels and beta labels land at
# 8pt rather than 6.2pt; each study's panels are split over two figures
# (render_split) so a figure never exceeds a page.
PANEL_W = "5.9cm"
PANEL_H = "3.4cm"
HSEP = "0.9cm"
VSEP = "1.25cm"
LEGEND_WIDTH = "13cm"
NCOLS = 2

# Smallest / next-smallest glyph inside the figures, in figure points. These
# are the single source of truth: the preamble sets \figsmall and \figmed from
# them, and paper/check-figure-fonts.py imports FONT_SMALL_PT to verify what
# actually lands on paper once the figure is scaled to \linewidth.
FONT_SMALL_PT = 8.0
FONT_MED_PT = 8.5

# Colours are redundant with shape/style; see module docstring.
INK = "231F20"      # near-black, lattice points and root-first
BLUE = "2A78D6"
OCHRE = "B8611A"
GREY = "6E6E6E"
ANCHOR = "C1272D"   # published anchors (also the only filled-pentagon marker)

CNAME = {INK: "ink", BLUE: "cblue", OCHRE: "cochre", GREY: "cgrey"}

# path -> (colour, mark, line style, legend label)
PATH_STYLE = OrderedDict([
    ("root-first", (INK,   "*",          "solid",           "root-first")),
    ("leaf-first", (BLUE,  "square",     "dashed",          "leaf-first")),
    ("uniform",    (OCHRE, "diamond",    "dashdotted",      "uniform")),
    ("greedy",     (GREY,  "triangle",   "densely dotted",  "greedy")),
])


def load_e4_exact(path: str) -> dict:
    """(shape, k, beta) -> complete flag from the exact E4 sweep, or {} if the
    file is absent (the harness must run without any one results file)."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("complete") in ("True", "False"):
                out[(r["shape"], r["k"], r["beta"])] = r["complete"] == "True"
    return out


def certify_complete(r: dict, e4: dict) -> "bool | None":
    """Completeness of one lattice point, for the filled/open marker.

    Exact rows carry their own flag. For SAMPLED rows (complete == ""):
      * a sampled coverage < 1 certifies incompleteness (a legal assignment
        failed to extend);
      * a sampled coverage of exactly 1 is marked complete only where the
        exact E4 sweep has the same (shape, k, beta), or at the full-range
        corner beta = l - 1 (Theorem: completeness at full range; beta is
        zero-based);
      * otherwise None (unclassified; drawn as a distinct half-filled mark).
    Session 22 (review finding X2): before this, every sampled point was
    drawn filled because the blank flag compared unequal to "True".
    """
    if r.get("complete") in ("True", "False"):
        return r["complete"] == "True"
    cov = float(r["coverage"])
    if cov < 1.0:
        return False
    shape = "[" + r["levels"].replace(";", ",") + ";" + r["m"] + "]"
    key = (shape, r["k"], r["beta"])
    if key in e4:
        return e4[key]
    full = "|".join(str(int(l) - 1) for l in r["l_vec"].split("|"))
    if r["beta"] == full:                # full-range corner: beta = l - 1
        return True
    return None


def load_by_instance(path: str) -> "OrderedDict[str, list[dict]]":
    out: OrderedDict[str, list[dict]] = OrderedDict()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["instance"], []).append(row)
    return out


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("#", r"\#").replace("%", r"\%")


def beta_label(raw: str) -> str:
    """'2|3' -> '$(2,3)$'; a single component stays scalar: '2' -> '$2$'."""
    parts = raw.split("|")
    if len(parts) == 1:
        return f"${parts[0]}$"
    return "$(" + ",".join(parts) + ")$"


def panel_title(r: dict, letter: str | None = None) -> str:
    """One-line title in the paper's own notation: '(a) [(2,2);4], AtMost-6/12'.

    ``levels`` is stored as 'axb' groups joined by ';' ('1x2;1x2'); the paper
    writes those as '(a,b)' joined by commas, with m after a semicolon. The
    optional panel letter is what the captions refer to ("panels (g)-(i)").
    """
    groups = ",".join("(" + g.replace("x", ",") + ")"
                      for g in r["levels"].split(";"))
    head = f"({letter})~" if letter else ""
    return (rf"{head}$[{groups};{r['m']}]$, "
            rf"$\AtMost{{{r['k']}}}/{r['n']}$")


def x_axis_opts(xs: list[float]) -> list[str]:
    """Explicit log range and decade ticks.

    Left to itself pgfplots labels a narrow log range with fractional
    exponents (``10^{-0.2}``), which reads as a typo. We pad the range by a
    fifth of a decade and place ticks on the whole powers of ten inside it;
    when fewer than two of those fit, we fall back to fixed-point labels.

    Rate 1 is forced into the range because every panel draws the
    sequential-counter baseline there: on instances whose cheapest lattice
    point already costs more than the counter, an autoscaled range put that
    baseline outside the axis and it silently vanished from the panel.
    """
    import math
    xs = list(xs) + [1.0]
    lo, hi = math.log10(min(xs)), math.log10(max(xs))
    lo, hi = lo - 0.22, hi + 0.22
    decades = [d for d in range(math.ceil(lo), math.floor(hi) + 1)]
    opts = [f"xmin={10 ** lo:.6g}", f"xmax={10 ** hi:.6g}"]
    if len(decades) >= 2:
        step = max(1, -(-len(decades) // 3))          # <= 3 labels per panel
        keep = decades[::step]
        opts.append("xtick={" + ",".join(f"{10.0 ** d:.6g}" for d in keep) + "}")
    else:
        opts.append("log ticks with fixed point")
    return opts


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated subset (minimise x, maximise y), sorted by x.

    Ties on x keep only the best y -- sorting by (x, -y) visits it first --
    so a point dominated at equal cost never reaches the front.
    """
    front: list[tuple[float, float]] = []
    best_y = -1.0
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


# --------------------------------------------------------------------------
# preamble shared by both figures
# --------------------------------------------------------------------------
PREAMBLE = r"""%% GENERATED by experiments/figures_tikz.py -- do not edit by hand.
%% Vector, black-and-white safe: every distinction is carried by marker
%% shape / fill / line style; colour is redundant reinforcement only.
\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\newcommand{\AtMost}[1]{\mathrm{AtMost}\text{-}#1}
%% Smallest figure glyph must stay >= 60%% of the paper's 10pt body text
%% AFTER the figure is scaled to \linewidth; check-figure-fonts.py gates it.
\newcommand{\figsmall}{\fontsize{%(FS).2f}{%(FSL).2f}\selectfont}
\newcommand{\figmed}{\fontsize{%(FM).2f}{%(FML).2f}\selectfont}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{shapes.geometric}
\definecolor{ink}{HTML}{%(INK)s}
\definecolor{cblue}{HTML}{%(BLUE)s}
\definecolor{cochre}{HTML}{%(OCHRE)s}
\definecolor{cgrey}{HTML}{%(GREY)s}
\definecolor{canchor}{HTML}{%(ANCHOR)s}
\pgfplotsset{
  panel/.style={
    width=%(W)s, height=%(H)s, scale only axis,
    xmode=log, ymin=-0.06, ymax=1.10,
    ytick={0,0.25,0.5,0.75,1}, yticklabels={0,.25,.5,.75,1},
    tick label style={font=\figsmall, /pgf/number format/assume math mode=true},
    label style={font=\figmed},
    title style={font=\figmed, align=center, yshift=2pt},
    grid=major, major grid style={line width=0.2pt, draw=black!18},
    xminorticks=false, yminorticks=false,
    axis line style={line width=0.4pt, draw=black!55},
    tick style={line width=0.4pt, draw=black!55},
    log basis x=10,
    every axis plot/.append style={line width=0.7pt},
  },
}
\tikzset{bnode/.style={font=\figsmall, inner sep=0.6pt, text=black!62}}
\begin{document}
""" % dict(INK=INK, BLUE=BLUE, OCHRE=OCHRE, GREY=GREY, ANCHOR=ANCHOR,
           W=PANEL_W, H=PANEL_H,
           FS=FONT_SMALL_PT, FSL=FONT_SMALL_PT + 1.0,
           FM=FONT_MED_PT, FML=FONT_MED_PT + 1.0)


def group_header(n_panels: int, ncols: int = NCOLS) -> str:
    nrows = -(-n_panels // ncols)
    return (r"\begin{tikzpicture}" "\n"
            r"\begin{groupplot}[group style={group size=" f"{ncols} by {nrows}"
            rf", horizontal sep={HSEP}, vertical sep={VSEP}}}, panel]" "\n")


# Legend marks are drawn as explicit TikZ paths rather than reusing pgfplots'
# mark machinery: it keeps the legend independent of any axis environment and
# guarantees the glyph in the key is the same shape as the glyph in the plot.
MARK_PATH = {
    "*":        r"\draw[%(o)s] (0,0) circle (1.3pt);",
    "square":   r"\draw[%(o)s] (-1.3pt,-1.3pt) rectangle (1.3pt,1.3pt);",
    "diamond":  r"\draw[%(o)s] (0,1.7pt) -- (1.7pt,0) -- (0,-1.7pt) -- (-1.7pt,0) -- cycle;",
    "triangle": r"\draw[%(o)s] (0,1.8pt) -- (1.6pt,-1.2pt) -- (-1.6pt,-1.2pt) -- cycle;",
}


def mark_tikz(mark: str, colour: str, fill: str = "white") -> str:
    """An inline picture of one plot mark, baseline-aligned for running text."""
    body = MARK_PATH[mark] % dict(o=f"draw={colour}, fill={fill}, line width=0.55pt")
    return r"\tikz[baseline=-0.55ex]{" + body + "}"


def key_line(colour: str, style: str, mark: str | None = None,
             fill: str = "white") -> str:
    """A short line sample with the mark centred on it, as used in a legend."""
    seg = (rf"\draw[{style}, draw={colour}, line width=0.65pt] "
           rf"(0,0) -- (0.42,0);")
    body = seg
    if mark is not None:
        body += (r"\begin{scope}[shift={(0.21,0)}]"
                 + MARK_PATH[mark] % dict(
                     o=f"draw={colour}, fill={fill}, line width=0.55pt")
                 + r"\end{scope}")
    return r"\tikz[baseline=-0.55ex]{" + body + "}"


def mark_tikz_anchor() -> str:
    """The filled pentagon used for published anchors."""
    return (r"\tikz[baseline=-0.55ex]{\node[regular polygon, regular polygon sides=5, "
            r"draw=canchor, fill=canchor, inner sep=0pt, minimum size=5.2pt] {};}")


def mark_tikz_cross() -> str:
    """The 'x' mark (kept for the preview; the paper's anchor is the pentagon)."""
    return (r"\tikz[baseline=-0.55ex]{\draw[draw=canchor, line width=0.9pt] "
            r"(-2pt,-2pt) -- (2pt,2pt) (-2pt,2pt) -- (2pt,-2pt);}")


def legend_node(items: list[str]) -> str:
    """Centre a legend under the group plot.

    The items are laid out as ordinary LaTeX text separated by \\quad, so the
    spacing follows the actual width of each label; earlier hand-placed
    coordinates collided as soon as a label changed length.
    """
    return (r"\node[anchor=north, yshift=-0.5cm, font=\figmed, align=center,"
            f"\n       text width={LEGEND_WIDTH}]"
            " at (current bounding box.south) {%\n  "
            + r" \quad ".join(items) + "\n};" "\n")


# --------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------
def e1_panel(rows: list[dict], is_left: bool, is_bottom: bool,
             e4: dict | None = None, letter: str | None = None) -> str:
    e4 = e4 or {}
    lattice = [r for r in rows if r["beta"] != "counter"]
    pts = [(float(r["literal_rate"]), float(r["coverage"])) for r in lattice]

    opts = [f"title={{{panel_title(rows[0], letter)}}}"]
    opts += x_axis_opts([x for x, _ in pts])
    opts.append("ylabel={coverage}" if is_left else "yticklabels={}")
    if is_bottom:
        opts.append("xlabel={literal rate}")
    out = [r"\nextgroupplot[" + ", ".join(opts) + "]"]

    # sequential-counter baseline: dashed vertical at rate 1 + its (1,1) point
    out.append(r"\draw[dashed, line width=0.5pt, black!45] "
               r"({axis cs:1,0}|-{rel axis cs:0,0}) -- "
               r"({axis cs:1,0}|-{rel axis cs:0,1});")
    out.append(r"\addplot[only marks, mark=square, mark size=1.5pt, "
               r"draw=black!55, line width=0.5pt] coordinates {(1,1)};")

    # lattice points: filled = complete, open = incomplete, half = unclassified
    cert = [certify_complete(r, e4) for r in lattice]
    for fill, want in (("ink", True), ("white", False), ("ink!50", None)):
        sel = [(x, y) for (x, y), c in zip(pts, cert) if c is want]
        if sel:
            out.append(rf"\addplot[only marks, mark=*, mark size=1.35pt, "
                       rf"draw=ink, line width=0.5pt, "
                       rf"mark options={{fill={fill}}}] coordinates {{"
                       + " ".join(f"({x:.6g},{y:.6g})" for x, y in sel) + "};")

    # error bars where coverage was sampled (2 sigma over the recorded trials)
    eb = [(x, y, 2 * float(r["std"]))
          for (x, y), r in zip(pts, lattice) if r.get("std")]
    if eb:
        out.append(r"\addplot[only marks, mark=none, draw=ink, "
                   r"line width=0.45pt, error bars/.cd, y dir=both, "
                   r"y explicit] coordinates {"
                   + " ".join(f"({x:.6g},{y:.6g}) +- (0,{e:.6g})"
                              for x, y, e in eb) + "};")

    # Pareto front as a staircase. `const plot mark left` runs right from
    # each point at ITS coverage and rises only at the next point's cost,
    # which is what an attained front means; `mark right` (used until
    # 2026-12-31) rose at the cheaper point and so drew the next point's
    # coverage above a cost that does not attain it.
    front = pareto_front(pts)
    if len(front) > 1:
        out.append(r"\addplot[const plot mark left, draw=ink, "
                   r"line width=0.75pt, opacity=0.75] coordinates {"
                   + " ".join(f"({x:.6g},{y:.6g})" for x, y in front) + "};")
        out += beta_labels(front, pts, lattice)

    # published anchors
    ctr = float(rows[0]["counter_literals"])
    anchors = []
    for (x, y), r in zip(pts, lattice):
        if r.get("published_literals") or r.get("published_coverage"):
            ax = float(r["published_literals"]) / ctr if r.get("published_literals") else x
            ay = float(r["published_coverage"]) if r.get("published_coverage") else y
            anchors.append((ax, ay))
    if anchors:
        out.append(r"\addplot[only marks, mark=pentagon*, mark size=2.6pt, "
                   r"draw=canchor, fill=canchor, line width=0.5pt] coordinates {"
                   + " ".join(f"({x:.6g},{y:.6g})" for x, y in anchors) + "};")
    return "\n".join(out) + "\n"


def beta_labels(front, pts, lattice) -> list[str]:
    """Label the Pareto points, dropping labels that would collide.

    Two placement rules keep the text inside its own panel: a point in the
    right fifth of the plotted range is labelled to its left, and a label is
    skipped when the previous one sits within a fifth of a decade in x and
    0.13 in coverage -- at these panel sizes that pair is unreadable anyway,
    and a smudge of overlapping glyphs is worse than one missing label.
    """
    import math
    lo = math.log10(min(x for x, _ in pts))
    hi = math.log10(max(x for x, _ in pts))
    span = max(hi - lo, 1e-9)
    out, last = [], None
    for x, y in front:
        lx = math.log10(x)
        if last is not None and abs(lx - last[0]) < 0.2 * span and abs(y - last[1]) < 0.13:
            continue
        last = (lx, y)
        lab = next(beta_label(r["beta"]) for (px, py), r in zip(pts, lattice)
                   if (px, py) == (x, y))
        anchor = "north east" if (lx - lo) > 0.8 * span else "north west"
        out.append(rf"\node[bnode, anchor={anchor}] at "
                   rf"(axis cs:{x:.6g},{y:.6g}) {{{lab}}};")
    return out


LETTERS = "abcdefghijklmnopqrstuvwxyz"


def render_e1(by_inst, out_path: str, e4: dict | None = None,
              letters_from: int = 0) -> None:
    n = len(by_inst)
    e4 = e4 or {}
    body = [PREAMBLE, group_header(n)]
    unclassified = 0
    for i, rows in enumerate(by_inst.values()):
        body.append(e1_panel(rows, is_left=(i % NCOLS == 0),
                             is_bottom=(i >= n - NCOLS), e4=e4,
                             letter=LETTERS[letters_from + i]))
        unclassified += sum(certify_complete(r, e4) is None
                            for r in rows if r["beta"] != "counter")
    if unclassified:
        # The legend does not carry a third mark: fail loudly rather than
        # print a half-filled mark the caption does not explain.
        raise SystemExit(f"e1: {unclassified} sampled point(s) could not be "
                         f"classified complete/incomplete (see certify_complete)")
    body.append(r"\end{groupplot}" "\n")
    body.append(E1_LEGEND)
    body.append(r"\end{tikzpicture}" "\n" r"\end{document}" "\n")
    with open(out_path, "w") as f:
        f.write("".join(body))


E1_LEGEND = legend_node([
    mark_tikz("*", "ink", fill="ink") + "~complete",
    mark_tikz("*", "ink") + "~incomplete",
    key_line("ink", "solid") + "~Pareto front",
    key_line("black!45", "dashed", "square") + "~counter baseline (rate 1)",
    mark_tikz_anchor() + "~published anchor",
])



# --------------------------------------------------------------------------
# E2
# --------------------------------------------------------------------------
def e2_panel(rows: list[dict], is_left: bool, is_bottom: bool,
             letter: str | None = None) -> str:
    by_path: "OrderedDict[str, list[dict]]" = OrderedDict()
    for r in rows:
        by_path.setdefault(r["path"], []).append(r)

    opts = [f"title={{{panel_title(rows[0], letter)}}}"]
    opts += x_axis_opts([float(r["literal_rate"]) for r in rows])
    opts.append("ylabel={coverage}" if is_left else "yticklabels={}")
    if is_bottom:
        opts.append("xlabel={literal rate}")
    out = [r"\nextgroupplot[" + ", ".join(opts) + "]"]
    out.append(r"\draw[dashed, line width=0.5pt, black!45] "
               r"({axis cs:1,0}|-{rel axis cs:0,0}) -- "
               r"({axis cs:1,0}|-{rel axis cs:0,1});")

    for pname, style in PATH_STYLE.items():
        prow = by_path.get(pname)
        if not prow:
            continue
        colour, mark, ls, _ = style
        prow.sort(key=lambda r: int(r["step"]))
        coords = " ".join(f"({float(r['literal_rate']):.6g},"
                          f"{float(r['coverage']):.6g})" for r in prow)
        cname = CNAME[colour]
        out.append(rf"\addplot[{ls}, draw={cname}, line width=0.65pt, "
                   rf"mark={mark}, mark size=1.25pt, "
                   rf"mark options={{solid, draw={cname}, fill=white}}] "
                   rf"coordinates {{{coords}}};")
    return "\n".join(out) + "\n"


def render_e2(by_inst, out_path: str, letters_from: int = 0) -> None:
    n = len(by_inst)
    body = [PREAMBLE, group_header(n)]
    for i, rows in enumerate(by_inst.values()):
        body.append(e2_panel(rows, is_left=(i % NCOLS == 0),
                             is_bottom=(i >= n - NCOLS),
                             letter=LETTERS[letters_from + i]))
    body.append(r"\end{groupplot}" "\n")
    body.append(e2_legend())
    body.append(r"\end{tikzpicture}" "\n" r"\end{document}" "\n")
    with open(out_path, "w") as f:
        f.write("".join(body))


def e2_legend() -> str:
    items = [key_line(CNAME[colour], ls, mark) + "~" + label
             for _, (colour, mark, ls, label) in PATH_STYLE.items()]
    items.append(key_line("black!45", "dashed") + "~counter baseline (rate 1)")
    return legend_node(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--e1-csv", default="results/e1/e1_sweep.csv")
    ap.add_argument("--e2-csv", default="results/e2/e2_paths.csv")
    ap.add_argument("--e4-csv", default="results/e4/e4_systematic.csv",
                    help="exact lattice sweep used to classify sampled E1 points")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    e1_a, e1_b, e2_a, e2_b = render_split(load_by_instance(args.e1_csv),
                                          load_by_instance(args.e2_csv),
                                          load_e4_exact(args.e4_csv),
                                          args.outdir)
    print(f"-> {e1_a}\n-> {e1_b}\n-> {e2_a}\n-> {e2_b}")


def is_sampled(rows: list[dict]) -> bool:
    """An instance whose lattice coverages were sampled (carry a std)."""
    return any(r.get("std") for r in rows if r["beta"] != "counter")


def split_e1(by_inst):
    """Exact instances first (figure a), sampled instances last (figure b).

    The caption of figure b says that every panel in it is sampled, so the
    split is by measurement method, not by CSV order.
    """
    exact = OrderedDict((k, v) for k, v in by_inst.items() if not is_sampled(v))
    sampled = OrderedDict((k, v) for k, v in by_inst.items() if is_sampled(v))
    return exact, sampled


def split_e2(by_inst):
    """First half / second half, in CSV order (depth-2 mixed-ratio instances
    first, the two n=24 instances last)."""
    items = list(by_inst.items())
    h = (len(items) + 1) // 2
    return OrderedDict(items[:h]), OrderedDict(items[h:])


def render_split(e1_by_inst, e2_by_inst, e4: dict, outdir: str):
    """Write the four figure sources the paper includes (review item D7:
    two figures per study so that panel text lands at 8pt)."""
    e1_exact, e1_sampled = split_e1(e1_by_inst)
    e2_first, e2_second = split_e2(e2_by_inst)
    paths = [os.path.join(outdir, n) for n in
             ("e1_pareto_a.tex", "e1_pareto_b.tex", "e2_paths_a.tex", "e2_paths_b.tex")]
    render_e1(e1_exact, paths[0], e4, letters_from=0)
    render_e1(e1_sampled, paths[1], e4, letters_from=len(e1_exact))
    render_e2(e2_first, paths[2], letters_from=0)
    render_e2(e2_second, paths[3], letters_from=len(e2_first))
    return paths


if __name__ == "__main__":
    main()
