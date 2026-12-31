"""Render the "undervalued today" list to shareable static artifacts.

The Streamlit page ``app/views/undervalued.py`` is the interactive view; this
module is its headless twin. ``lti undervalued --out DIR`` calls
:func:`write_artifacts` to drop a static ``index.html`` plus ``.json`` /
``.csv`` siblings — the daily public snapshot served from domalouf.com — and
``record.html``, the forward track record kept like a scoreboard.

Nothing here touches the network or SEC data: the input is a finished
:func:`lti.valuation.rank_undervalued` result.

The list draws each name as a line from its price to its blended fair value on
a log scale, with every model the blend averaged as a tick along it, so the
spread between the models is visible rather than buried in the caveats. The page
carries the six equations as well — rendered from :data:`lti.valuation.MODEL_DOCS`,
so the published explanation and the code that does the arithmetic can't drift
apart. Each row opens in place to show how that name's fair value was decided: a
``<details>`` whose summary is the row itself, so the page stays script-free.
Fonts come from ``assets/fonts`` (SIL OFL): published beside the pages, so nothing is
fetched from anywhere else.
"""

from __future__ import annotations

import base64
import datetime as dt
import functools
import html
import json
import math
import shutil
from pathlib import Path

import pandas as pd

from lti.valuation import (
    MODEL_DOCS,
    MODELS,
    ValuationAssumptions,
    explain,
    explain_blend,
    explain_inputs,
)

# Columns lifted from a rank_undervalued() result into the published table, in
# display order. Mirrors cmd_undervalued's console view; missing ones are skipped.
VIEW_COLUMNS: list[str] = [
    "rank",
    "ticker",
    "company",
    "price",
    "fair_value_est",
    "fair_value_est_upside",
    "pe_norm",
    "dividend_yield",
    "profit_years",
    # the two per-company signals that held up out of sample in the factor study,
    # beside the ranking that didn't: is it issuing shares, and Piotroski's F-score
    "share_growth",
    "f_score",
    "revenue_cagr",
    "fcf_conversion",
    "debt_to_equity",
]

_COLUMN_LABELS: dict[str, str] = {
    "rank": "#",
    "ticker": "Ticker",
    "company": "Company",
    "price": "Price",
    "fair_value_est": "Fair value",
    "fair_value_est_upside": "Upside",
    "pe_norm": "P/E (5y)",
    "dividend_yield": "Dividend yield",
    "profit_years": "Profitable yrs",
    "share_growth": "Share count, 1y",
    "f_score": "F-score",
    "revenue_cagr": "Revenue growth",
    "fcf_conversion": "Cash conversion",
    "debt_to_equity": "D/E",
}

# Not in the table but in the JSON and CSV: each model's value and the inputs it
# ran on, so a fair value can be checked against the numbers that produced it.
DETAIL_COLUMNS: list[str] = [
    *MODELS,
    "n_models",
    "eps_used",
    "bvps_used",
    "fcf_ps_used",
    "dps_used",
    "est_growth",
    "ddm_growth_used",
]

# Where a signal reads as plainly good or bad, the cell says so in colour. Share
# count: buying back at all, or issuing more than 3% a year. F-score: Piotroski's
# own bands, 7-9 strong and 0-3 weak.
SHARE_ISSUANCE_WARN = 0.03


def _signal_class(col: str, val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if col == "share_growth":
        return "good" if val < 0 else "bad" if val > SHARE_ISSUANCE_WARN else ""
    if col == "f_score":
        return "good" if val >= 7 else "bad" if val <= 3 else ""
    return ""

# --- shared shaping -------------------------------------------------------


def build_view(ranked: pd.DataFrame, *, detail: bool = False) -> pd.DataFrame:
    """The published columns of ``ranked``, index reset, values left raw —
    with :data:`DETAIL_COLUMNS` after them when ``detail``.

    Formatting happens at render time so the JSON payload stays numeric.
    """
    wanted = VIEW_COLUMNS + DETAIL_COLUMNS if detail else VIEW_COLUMNS
    cols = [c for c in wanted if c in ranked.columns]
    return ranked.loc[:, cols].reset_index(drop=True).copy()


def _now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def build_payload(
    ranked: pd.DataFrame,
    *,
    asof: str,
    params: dict | None = None,
    generated: str | None = None,
    filings_through: str | None = None,
    scoreboard: pd.DataFrame | None = None,
) -> dict:
    """A JSON-serializable dict: metadata + one record per row (NaN -> null).

    ``filings_through`` is the latest filing date in the fundamentals the list was
    ranked on (:func:`lti.fundamentals.filings_through`).
    """
    view = build_view(ranked, detail=True)
    rows = json.loads(view.to_json(orient="records")) if not view.empty else []
    return {
        "generated_utc": generated or _now_utc_iso(),
        "asof": str(asof),
        "filings_through": filings_through,
        "scoreboard": (
            json.loads(scoreboard.to_json(orient="records")) if scoreboard is not None and not scoreboard.empty else []
        ),
        "params": params or {},
        "count": len(rows),
        "columns": list(view.columns),
        "rows": rows,
    }


def render_csv(ranked: pd.DataFrame) -> str:
    return build_view(ranked, detail=True).to_csv(index=False)


# --- HTML: shared ---------------------------------------------------------

_FONT_DIR = Path(__file__).parent / "assets" / "fonts"


@functools.lru_cache(maxsize=None)
def _font_face(family: str, filename: str, weight: str = "100 900", href: str | None = None) -> str:
    """An ``@font-face`` rule. By default the font is inlined as a data URI, so a
    page printed on its own keeps its type; with ``href`` it is loaded from that
    directory beside the page instead, which is what gets published — the site's
    Content-Security-Policy allows fonts from the site itself but not ``data:``.
    Empty if the file is missing: the page then falls back to the system stack
    it names after the family."""
    try:
        data = (_FONT_DIR / filename).read_bytes()
    except OSError:
        return ""
    src = f"{href}/{filename}" if href else f"data:font/woff2;base64,{base64.b64encode(data).decode('ascii')}"
    return (
        f'@font-face {{ font-family: "{family}"; font-style: normal; font-weight: {weight}; font-display: swap; '
        f'src: url({src}) format("woff2"); }}'
    )


def _date(value) -> str:
    """``2026-11-13`` as ``<time datetime="2026-11-13">13 Nov 2026</time>``."""
    raw = html.escape(str(value))
    try:
        d = pd.Timestamp(str(value))
    except (ValueError, TypeError):
        return raw
    return f'<time datetime="{raw}">{d.day} {d.strftime("%b %Y")}</time>'


def _isnan(val) -> bool:
    return val is None or (isinstance(val, float) and math.isnan(val))


def _fmt_cell(col: str, val) -> str:
    if _isnan(val):
        return "&mdash;"
    if col in ("rank", "n_models", "profit_years", "f_score"):
        return f"{int(val)}"
    if col == "share_growth":
        return f"{val:+.1%}"
    if col in ("price", "fair_value_est"):
        return f"${val:,.2f}"
    if col in ("fair_value_est_upside", "revenue_cagr"):
        return f"{val:+.0%}"
    if col in ("roe", "fcf_conversion"):
        return f"{val:.0%}"
    if col == "dividend_yield":
        return f"{val:.1%}" if val else "&mdash;"  # a non-payer yields 0, which is a dash here
    if col in ("pe", "pe_norm", "debt_to_equity"):
        return f"{val:.1f}"
    return html.escape(str(val))


def _params_summary(params: dict) -> str:
    if not params:
        return ""
    bits: list[str] = []
    if params.get("market_cap_min"):
        bits.append(f"market cap &ge; ${params['market_cap_min'] / 1e6:,.0f}M")
    if params.get("min_profit_years"):
        bits.append(f"profitable in &ge; {params['min_profit_years']} of the last 5 years")
    if params.get("require_positive_eps"):
        bits.append("profitable now")
    if params.get("min_roe"):
        bits.append(f"ROE &ge; {params['min_roe']:.0%}")
    if params.get("discount_rate"):
        rate = f"discount rate {params['discount_rate']:.1%}"
        if params.get("treasury_10y") is not None:
            rate += f" (the 10-year Treasury&rsquo;s {params['treasury_10y']:.1%} plus a risk premium)"
        bits.append(rate)
    return "; ".join(bits)


# --- HTML: the list, drawn as price-to-fair-value gaps ---------------------
#
# Each row is a line on a log scale from the price (a dot) to the blended fair
# value (a ring), with every model the blend averaged as a tick along it — so the
# spread between the models, which says how much the mean can be trusted, is on
# the page and not only in the caveats. The two signals that held up out of
# sample come before the gap that didn't, under their own heading.

_INDEX_CSS = """
:root {
  color-scheme: light dark;
  --paper: #f3f5f8; --ink: #14243d; --slate: #5f6d83; --rule: #d6dde6;
  --gap: #efc14e; --tick: #8e9aab; --good: #1c7a4c; --bad: #b5382a; --focus: #3d72d6;
  --open: rgba(239, 193, 78, 0.16); --hover: rgba(20, 36, 61, 0.04);
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #0f1826; --ink: #e3e9f2; --slate: #97a3b6; --rule: #263347;
    --gap: #d9aa36; --tick: #6f7d92; --good: #55c08a; --bad: #ec8573; --focus: #7aa5f0;
    --open: rgba(217, 170, 54, 0.14); --hover: rgba(227, 233, 242, 0.04);
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
  font: 400 16px/1.5 "Public Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  font-variant-numeric: tabular-nums; }
.wrap { max-width: 1320px; margin: 0 auto; padding: 0 32px 96px; }
a { color: var(--ink); text-underline-offset: 3px; }
a:focus-visible, summary:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; border-radius: 2px; }
.top { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; padding: 20px 0;
  font-size: 14px; color: var(--slate); }
.top a { color: var(--slate); }
.intro { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 30rem); gap: 24px 64px; align-items: end;
  padding: 40px 0 44px; }
h1 { font-weight: 800; font-size: clamp(44px, 6.4vw, 84px); line-height: 0.95; letter-spacing: -0.035em; margin: 0; }
.lede { margin: 0 0 12px; font-size: 17px; line-height: 1.55; }
.meta { margin: 0; font-size: 14px; color: var(--slate); }
.legend { display: flex; flex-wrap: wrap; gap: 8px 28px; font-size: 14px; color: var(--slate); margin: 0 0 18px; }
.legend span { display: inline-flex; align-items: center; gap: 8px; }
.k-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--ink); }
.k-ring { width: 12px; height: 12px; border-radius: 50%; border: 2.5px solid var(--ink); background: var(--paper); }
.k-gap { width: 28px; height: 8px; border-radius: 4px; background: var(--gap); }
.k-tick { width: 2px; height: 14px; background: var(--tick); }

.list { --cols: 2.2rem minmax(12rem, 1.25fr) 5.2rem 4.2rem minmax(16rem, 3fr) 5.8rem 6.4rem 4.8rem; }
.group, .head, .row > summary { display: grid; grid-template-columns: var(--cols); column-gap: 16px; align-items: center; }
.group { font-size: 13px; font-weight: 600; align-items: end; }
.group .held { grid-column: 3 / 5; border-bottom: 2px solid var(--good); padding-bottom: 6px; color: var(--good); }
.group .gapg { grid-column: 5 / 9; border-bottom: 2px solid var(--gap); padding-bottom: 6px; }
.group .gapg small { font-weight: 400; color: var(--slate); font-size: 13px; }
.head { font-size: 13px; color: var(--slate); padding: 10px 0 8px; border-bottom: 1px solid var(--ink); }
.r { text-align: right; }
.axis { position: relative; height: 1.2em; }
.axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
details.row { border-bottom: 1px solid var(--rule); scroll-margin-top: 12px; }
details.row > summary { list-style: none; cursor: pointer; padding: 9px 0; }
details.row > summary::-webkit-details-marker { display: none; }
details.row > summary:hover { background: var(--hover); }
details.row[open] > summary { background: var(--open); }
.rank { color: var(--slate); font-size: 14px; }
.co { line-height: 1.25; min-width: 0; }
.co b { font-weight: 600; margin-right: 6px; }
.co span { color: var(--slate); font-size: 14px; }
.good { color: var(--good); font-weight: 600; }
.bad { color: var(--bad); font-weight: 600; }
.up { font-weight: 800; }
.plot { position: relative; height: 26px; }
.plot i { position: absolute; display: block; }
.plot .grid { top: -9px; bottom: -9px; width: 1px; background: var(--rule); }
.plot .band { top: 9px; height: 8px; border-radius: 4px; background: var(--gap); }
.plot .tk { top: 6px; width: 2px; height: 14px; margin-left: -1px; background: var(--tick); }
.plot .dot { top: 8px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%; background: var(--ink); }
.plot .ring { top: 7px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%;
  border: 2.5px solid var(--ink); background: var(--paper); }

/* an opened row: how the ring got where it is */
.why { padding: 14px 0 28px calc(2.2rem + 16px); display: grid; grid-template-columns: minmax(0, 19rem) minmax(0, 1fr);
  gap: 18px 48px; }
.why .sum { font-size: 15px; }
.why .sum p { margin: 0 0 10px; }
.facts { display: grid; grid-template-columns: auto auto; gap: 2px 16px; margin: 14px 0 0; font-size: 14px; }
.facts dt { color: var(--slate); }
.facts dd { margin: 0; text-align: right; }
.calcs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px 28px; align-content: start; }
.calc h4 { margin: 0; font-size: 14px; font-weight: 600; display: flex; justify-content: space-between; gap: 12px;
  border-top: 1px solid var(--rule); padding-top: 8px; }
.calc p { margin: 4px 0 0; font-size: 13.5px; color: var(--slate); overflow-wrap: anywhere; }
.calc.silent h4 { color: var(--slate); font-weight: 400; }
details.inputs { grid-column: 2; font-size: 14px; }
details.inputs > summary { cursor: pointer; color: var(--slate); }
table.vars { width: 100%; border-collapse: collapse; margin: 10px 0 0; font-size: 13.5px; }
table.vars th { text-align: left; font-weight: 400; color: var(--slate); font-size: 13px; border-bottom: 1px solid var(--ink); }
table.vars td { border-bottom: 1px solid var(--rule); vertical-align: top; }
table.vars th, table.vars td { padding: 6px 12px 6px 0; }
table.vars td.sym { font-weight: 600; white-space: nowrap; }
table.vars td.num { white-space: nowrap; }
table.vars td.src { color: var(--slate); }
.after { margin-top: 18px; display: flex; flex-wrap: wrap; gap: 8px 28px; font-size: 14px; color: var(--slate); }
.empty { padding: 48px 0; color: var(--slate); border-bottom: 1px solid var(--rule); }

section { margin-top: 88px; }
h2 { font-size: 30px; line-height: 1.15; letter-spacing: -0.02em; font-weight: 800; margin: 0 0 14px; max-width: 26ch; }
.sub { max-width: 68ch; margin: 0 0 24px; }
.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 32px 64px; max-width: 1100px; }
.two h3 { font-size: 18px; margin: 0 0 8px; padding-top: 12px; }
.two .h-gap { border-top: 4px solid var(--gap); }
.two .h-held { border-top: 4px solid var(--good); }
.two p { margin: 0; max-width: 62ch; }
table.board { border-collapse: collapse; width: 100%; font-size: 15px; }
.board-wrap { overflow-x: auto; max-width: 980px; }
table.board th { font-weight: 400; color: var(--slate); font-size: 13px; text-align: right; padding: 8px 12px;
  border-bottom: 1px solid var(--ink); white-space: nowrap; }
table.board th:first-child, table.board td:first-child { text-align: left; padding-left: 0; }
table.board td { padding: 10px 12px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
table.board td:first-child { white-space: normal; }
table.board td small { display: block; font-size: 12.5px; color: var(--slate); }
table.board tr.this td { font-weight: 700; }
table.board tr.yard td { color: var(--slate); }
table.board .pos { color: var(--good); } table.board .neg { color: var(--bad); }
.dv { display: inline-block; position: relative; width: 112px; height: 10px; margin-right: 10px; vertical-align: -1px; }
.dv::before { content: ""; position: absolute; left: 56px; top: -4px; bottom: -4px; width: 1px; background: var(--ink); }
.dv i { position: absolute; top: 0; height: 10px; display: block; }
.dv .neg { right: 56px; background: var(--bad); border-radius: 3px 0 0 3px; }
.dv .pos { left: 57px; background: var(--good); border-radius: 0 3px 3px 0; }
.more { margin: 16px 0 0; font-size: 15px; }
.models { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 36px 40px; }
.model h3 { font-size: 17px; margin: 0 0 6px; }
.model code { font-family: inherit; font-weight: 500; font-size: 14px; line-height: 1.45; display: block; margin-bottom: 8px; overflow-wrap: anywhere; }
.model p { margin: 0 0 8px; font-size: 14.5px; }
.model dl { margin: 0; font-size: 13.5px; color: var(--slate); }
.model dt { font-weight: 600; color: var(--ink); }
.model dd { margin: 0 0 6px; }
footer { margin-top: 88px; padding-top: 20px; border-top: 1px solid var(--rule); color: var(--slate); font-size: 14px; }
footer p, footer ul { max-width: 84ch; }
footer ul { padding-left: 18px; }
footer strong { color: var(--ink); }
@media (max-width: 1000px) {
  .intro { grid-template-columns: 1fr; }
  .models, .calcs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .why { grid-template-columns: 1fr; }
  details.inputs { grid-column: 1; }
}
@media (max-width: 760px) {
  .wrap { padding: 0 16px 80px; }
  .group, .head .hide { display: none; }
  .head { grid-template-columns: 1fr; }
  details.row > summary { grid-template-columns: 1.6rem minmax(0, 1fr) auto auto;
    grid-template-areas: "rank co co up" "plot plot plot plot" ". sh fs pr"; row-gap: 6px; column-gap: 10px; }
  .rank { grid-area: rank; } .co { grid-area: co; } .up { grid-area: up; } .plot { grid-area: plot; }
  .c-sh { grid-area: sh; } .c-fs { grid-area: fs; } .c-pr { grid-area: pr; }
  .c-fv { display: none; }
  .c-sh::before { content: "Shares "; color: var(--slate); font-weight: 400; }
  .c-fs::before { content: "F-score "; color: var(--slate); font-weight: 400; }
  .c-sh, .c-fs, .c-pr { font-size: 13.5px; text-align: left; }
  .why { padding-left: 0; }
  .calcs, .two, .models { grid-template-columns: 1fr; }
  table.vars thead { display: none; }
}
"""


def _log_axis(values) -> tuple[float, float, list[float]]:
    """A log-scale domain a little wider than every positive value, and the 1-2-5
    ticks that fall inside it (none so close to an end that its label would hang off)."""
    pos = [float(v) for v in values if _on_scale(v)]
    if not pos:
        return 1.0, 100.0, [1.0, 10.0, 100.0]
    lo, hi = min(pos) / 1.15, max(pos) * 1.15
    span = math.log(hi) - math.log(lo)
    nice = [m * 10.0**k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 2) for m in (1, 2, 5)]
    margin = 0.03 * span
    ticks = [t for t in nice if math.log(lo) + margin <= math.log(t) <= math.log(hi) - margin]
    if len(ticks) > 8:  # wide ranges: label the decades only
        ticks = [t for t in ticks if math.log10(t).is_integer()]
    return lo, hi, ticks


def _on_scale(val) -> bool:
    """Whether a value has a place on the log scale: a finite number above zero."""
    return not _isnan(val) and math.isfinite(float(val)) and float(val) > 0


def _tick_label(t: float) -> str:
    return f"${t:,.0f}" if t >= 1 else f"${t:g}"


def _signed_bar(val, scale: float) -> str:
    """A small bar either side of zero, for a "vs all companies" cell."""
    if _isnan(val) or scale <= 0:
        return ""
    w = max(1.0, min(55.0, 55.0 * abs(float(val)) / scale))
    side = "pos" if val > 0 else "neg"
    return f'<span class="dv" aria-hidden="true"><i class="{side}" style="width:{w:.1f}px"></i></span>'


def render_models_html() -> str:
    """The six equations, explained — rendered from :data:`lti.valuation.MODEL_DOCS`."""
    esc = html.escape
    blocks: list[str] = []
    for m in MODELS:
        d = MODEL_DOCS[m]
        blocks.append(
            f"""    <div class="model">
      <h3>{esc(d.label)}</h3>
      <code>{esc(d.formula)}</code>
      <p>{esc(d.idea)} It takes {esc(d.inputs)}</p>
      <dl>
        <dt>At the default assumptions</dt><dd>{esc(d.at_defaults)}</dd>
        <dt>No value when</dt><dd>{esc(d.silent)}</dd>
        <dt>Where it misleads</dt><dd>{esc(d.misleads)}</dd>
      </dl>
    </div>"""
        )
    return f"""<section class="models-sec">
  <h2>The {len(MODELS)} models behind each ring</h2>
  <p class="sub">Each ring is the mean of these, run on the company&rsquo;s own filings. Each tick on a row is one of them.</p>
  <div class="models">
{chr(10).join(blocks)}
  </div>
</section>"""


def _anchor(ticker) -> str:
    return "why-" + "".join(ch if ch.isalnum() else "-" for ch in str(ticker))


# the list's columns that live in an opened row rather than across it
_FACT_COLUMNS = ["pe_norm", "dividend_yield", "profit_years", "revenue_cagr", "fcf_conversion", "debt_to_equity"]


def render_breakdown_html(
    row: pd.Series,
    assumptions: ValuationAssumptions | None = None,
    *,
    treasury_10y: float | None = None,
) -> str:
    """How one name's fair value was decided — what its row opens to.

    The mean that made the fair value and how far apart its models landed; the
    row's other figures; each equation with the company's own numbers in place of
    the symbols (:func:`lti.valuation.explain`); and, a click further, every
    variable those equations used with where it came from
    (:func:`lti.valuation.explain_inputs`). Script-free, like the rest.
    """
    a = assumptions or ValuationAssumptions()
    esc = html.escape
    calcs, values = [], []
    for m in MODELS:
        if m not in row.index:
            continue
        d = MODEL_DOCS[m]
        silent = pd.isna(row[m])
        if not silent:
            values.append((float(row[m]), d.label))
        value = "No value" if silent else f"${float(row[m]):,.2f}"
        calcs.append(
            f'<div class="calc{" silent" if silent else ""}"><h4><span>{esc(d.label)}</span><span>{value}</span></h4>'
            f"<p>{esc(explain(m, row, a))}</p></div>"
        )
    spread = ""
    pos = [(v, lbl) for v, lbl in values if v > 0]
    if len(pos) >= 2:
        (lo, lo_l), (hi, hi_l) = min(pos), max(pos)
        spread = (f"<p>They run from ${lo:,.2f} ({esc(lo_l)}) to ${hi:,.2f} ({esc(hi_l)}): the highest is "
                  f"{hi / lo:.1f}&times; the lowest.</p>")
    facts = "".join(
        f"<dt>{esc(_COLUMN_LABELS.get(c, c))}</dt><dd>{_fmt_cell(c, row[c])}</dd>" for c in _FACT_COLUMNS if c in row.index
    )
    variables = "".join(
        f'<tr><td class="sym">{esc(sym)}</td><td>{esc(name)}</td>'
        f'<td class="num">{esc(val)}</td><td class="src">{esc(src)}</td></tr>'
        for sym, name, val, src in explain_inputs(row, a, treasury_10y=treasury_10y)
    )
    return f"""<div class="why">
      <div class="sum"><p><strong>Fair value:</strong> {esc(explain_blend(row))}</p>{spread}
        <dl class="facts">{facts}</dl></div>
      <div class="calcs">{"".join(calcs)}</div>
      <details class="inputs"><summary>Every input, and where it comes from</summary>
        <table class="vars"><thead><tr><th>Symbol</th><th>Variable</th><th>Value</th><th>Where it comes from</th></tr></thead>
        <tbody>{variables}</tbody></table></details>
    </div>"""


# The full disclaimer, in the footer; the header carries a short tag saying the
# same thing, so a public page of "+180% upside" still says it up front.
_NOTICE = """<p class="notice"><strong>Not investment advice.</strong> This is a
screener's output, for research and learning: the numbers come straight from
SEC filings and simple valuation models, and can be wrong or out of date. Do
your own research before buying or selling anything.</p>"""


_GAP_EVIDENCE = (
    "Tested on this project&rsquo;s own data back to 2012, a wider gap between fair value and price did not go "
    "with a better return over the following year, and the thirty widest gaps did no better than the average "
    "company they were chosen from. Usually the market knows why a stock is cheap."
)
_HELD_EVIDENCE = (
    "In a test whose rules were fixed before its results were seen, two things did hold up: companies that are "
    "not issuing new shares, and companies with a high Piotroski F-score (nine yes-or-no checks of whether the "
    "business is getting financially stronger). Both sit beside every gap above. A cheap company that is diluting "
    "its owners, or weakening, is the usual way a gap stays wide."
)

# What this project's own tests say about the ranking it publishes. Right under the
# list: a page of "+150% upside" reads as a tip sheet unless it says this.
_EVIDENCE = f"""<section class="evidence">
  <h2>Read the green columns before the yellow ones</h2>
  <p class="sub">This is a research list, not a ranking of what to buy. It is scored in public from the day it
    started: see <a href="#scoreboard">the scoreboard</a>.</p>
  <div class="two">
    <div><h3 class="h-gap">The size of the gap has not predicted returns</h3><p>{_GAP_EVIDENCE}</p></div>
    <div><h3 class="h-held">Share count and F-score held up</h3><p>{_HELD_EVIDENCE}</p></div>
  </div>
</section>"""


def _pct_cell(val, *, signed: bool = True, colour: bool = False, bar: float = 0.0) -> str:
    if _isnan(val):
        return "<td>&mdash;</td>"
    cls = f' class="{"pos" if val > 0 else "neg"}"' if colour and val else ""
    lead = _signed_bar(val, bar) if bar else ""
    return f"<td{cls}>{lead}{val:+.1%}</td>" if signed else f"<td{cls}>{lead}{val:.1%}</td>"


def _fewer(r, yard) -> str:
    """"10 of 51 nights" where a list joined the record later than the yardstick: its
    return is then an average over other dates than the rows around it."""
    if yard is None or not r.records < yard.records:
        return ""
    return f"{int(r.records)} of {int(yard.records)} nights"


def _board_lede(top, longest: int, since: str | None) -> str:
    started = f" since {_date(since)}" if since else ""
    months = int(top.months) if top is not None else 0
    records = int(top.records) if top is not None else 0
    young = (
        " <strong>That is far too little to tell skill from luck</strong>: a year of records is the "
        "least worth reading, and several years the least worth believing."
        if months < 12 else ""
    )
    return (
        f"Every night{started}, each list below is written down before the next day&rsquo;s prices exist, then "
        "scored on what its holdings returned from the next close: dividends included, companies that are later "
        f"delisted kept in. Averages over {records} daily record{'s' if records != 1 else ''} in {months} "
        f"month{'s' if months != 1 else ''} at the {longest}-month horizon.{young}"
    )


def render_scoreboard_html(
    scoreboard: pd.DataFrame | None,
    *,
    labels: dict[str, str] | None = None,
    since: str | None = None,
    this: str = "undervalued_list",
    yardstick: str = "universe",
    record_page: str | None = None,
    shown: int | None = None,
) -> str:
    """How every tracked list has done since it was written down, the published one among them.

    ``scoreboard`` is :func:`lti.track.summary`: a row per strategy and horizon
    that has come due. Returns run from the close after each record, so nothing
    here was known when the list was made. An empty or missing scoreboard still
    renders the section — saying that nothing has come due yet is the honest state
    of a young record. ``record_page`` links to the full record (:func:`render_record_html`).
    ``shown`` is how many names the page lists: the record holds its own fixed number.
    """
    labels = labels or {}
    head = '<section class="score" id="scoreboard">\n  <h2>Scoreboard</h2>\n'
    more = f'  <p class="more"><a href="{html.escape(record_page)}">See the full record, night by night</a></p>\n' if record_page else ""
    if scoreboard is None or scoreboard.empty:
        started = f" since {_date(since)}" if since else ""
        return (
            head + f'  <p class="sub">Every night{started}, this list and several others are written down '
            "before the next day&rsquo;s prices exist. Nothing has been on record long enough to score yet.</p>\n"
            + more + "</section>"
        )
    horizons = sorted(int(h) for h in scoreboard["horizon"].unique())
    by = {(r.strategy, int(r.horizon)): r for r in scoreboard.itertuples(index=False)}
    order = list(dict.fromkeys([*labels, *scoreboard["strategy"]]))
    order = [s for s in order if any((s, h) in by for h in horizons)]
    scale = float(scoreboard.loc[scoreboard["strategy"] != yardstick, "vs_universe"].abs().max() or 0.0)

    cols = "".join(f"<th>{h}-month return</th><th>Against all companies</th>" for h in horizons)
    rows = []
    for s in order:
        cells = ""
        for h in horizons:
            r = by.get((s, h))
            if r is None:
                cells += "<td>&mdash;</td><td>&mdash;</td>"
            elif s == yardstick:
                cells += _pct_cell(r.ret) + "<td>&mdash;</td>"
            else:
                cells += _pct_cell(r.ret) + _pct_cell(r.vs_universe, colour=True, bar=scale)
        cls = ' class="this"' if s == this else ' class="yard"' if s == yardstick else ""
        name = html.escape(labels.get(s, s)) + ((f", this page shows the top {shown}" if shown else ", this page") if s == this else "")
        late = [f"{few} at {h}-month" for h in horizons
                if (r := by.get((s, h))) is not None and (few := _fewer(r, by.get((yardstick, h))))]
        if late:
            name += f'<small>on record for {", ".join(late)}</small>'
        rows.append(f"<tr{cls}><td>{name}</td>{cells}</tr>")
    spy = ""
    for h in horizons:
        r = by.get((yardstick, h))
        spy += (_pct_cell(r.ret - r.vs_spy) if r is not None else "<td>&mdash;</td>") + "<td>&mdash;</td>"
    rows.append(f'<tr class="yard"><td>S&amp;P 500 (SPY)</td>{spy}</tr>')

    longest = max(horizons)
    top = by.get((this, longest)) or by.get((yardstick, longest))
    return (
        head
        + f'  <p class="sub">{_board_lede(top, longest, since)}</p>\n'
        + f'  <div class="board-wrap"><table class="board">\n  <thead><tr><th>List</th>{cols}</tr></thead>\n'
        "  <tbody>" + "\n  ".join(rows) + "</tbody></table></div>\n" + more + "</section>"
    )


_CAVEATS = """
<ul>
  <li><strong>Universe:</strong> companies whose latest 10-K was filed on or before
      the as-of date, one row each, with a ticker, positive revenue and above the
      market-cap floor; commodity and crypto trusts are left out. Each filing&rsquo;s
      per-share figures are restated for any stock split since it was filed.</li>
  <li><strong>Fair value</strong> (the ring) is the mean of the DCF, Lynch, Graham (&times;2),
      DDM and EPV models that produced a number (the ticks; each equation is spelled out
      above), run on <em>normalized</em> earnings: the median of the last five years&rsquo; EPS
      and free cash flow, not the latest year alone, with growth from the five-year revenue
      trend. <em>Upside</em> is fair value &divide; price &minus; 1. Ranked by upside,
      descending; upsides above +500% are dropped as likely data errors. A model that values a
      company at $0 counts in the mean but has no tick, since a log scale has no zero.</li>
  <li><strong>Only steady earners:</strong> profitable now and in most of the last
      five years (a year counts only if EPS, net income and operating income were
      all positive); financials and business development companies are left out.
      <em>Cash conversion</em> is five years&rsquo; free cash flow over net income.</li>
  <li><strong>Shares, 1y</strong> is the change in shares outstanding between the last
      two annual reports, adjusted for splits: negative is a buyback, green; more than +3%
      is dilution, red. <strong>F-score</strong> is Piotroski&rsquo;s, 0 to 9: 7 and up is
      green, 3 and under red.</li>
  <li><strong>Candidates, not a buy list.</strong> Watch for businesses in lasting
      decline: normalized earnings assume the last five years are a fair guide. The
      universe is also survivorship-biased.</li>
  <li><strong>Six models, fewer opinions.</strong> Lynch, both Grahams and earnings power
      all multiply the same EPS, so they mostly restate that one number at different
      multiples. The DCF runs on cash flow and the dividend discount on cash actually
      paid out: those two are the ones that can disagree for a reason. The spread
      between the ticks is as much the output as the ring is.</li>
</ul>
"""


def _list_html(ranked: pd.DataFrame, view: pd.DataFrame, assumptions: ValuationAssumptions,
               treasury_10y: float | None) -> str:
    esc = html.escape
    model_cols = [m for m in MODELS if m in ranked.columns]
    axis_values = list(view.get("price", [])) + list(view.get("fair_value_est", []))
    for m in model_cols:
        axis_values += list(ranked[m])
    lo, hi, ticks = _log_axis(axis_values)
    span = math.log(hi) - math.log(lo)

    def x(v) -> float:
        return max(0.0, min(100.0, 100.0 * (math.log(float(v)) - math.log(lo)) / span))

    grid = "".join(f'<i class="grid" style="left:{x(t):.2f}%"></i>' for t in ticks)
    axis = "".join(f'<span style="left:{x(t):.2f}%">{_tick_label(t)}</span>' for t in ticks)

    def cell(col: str, rec: dict, extra: str = "") -> str:
        if col not in rec:
            return f'<span class="{extra}"></span>'
        classes = " ".join(c for c in (col.replace("_", "-"), extra, _signal_class(col, rec[col])) if c)
        return f'<span class="{classes}">{_fmt_cell(col, rec[col])}</span>'

    rows: list[str] = []
    for i, rec in enumerate(view.to_dict("records")):
        src = ranked.iloc[i]
        price, fv = rec.get("price"), rec.get("fair_value_est")
        marks = ""
        if not _isnan(price) and not _isnan(fv) and price > 0 and fv > 0:
            a, b = sorted((x(price), x(fv)))
            marks += f'<i class="band" style="left:{a:.2f}%;width:{b - a:.2f}%"></i>'
        for m in model_cols:
            v = src[m]
            if _on_scale(v):
                marks += f'<i class="tk" style="left:{x(v):.2f}%"></i>'
        if not _isnan(price) and price > 0:
            marks += f'<i class="dot" style="left:{x(price):.2f}%"></i>'
        if not _isnan(fv) and fv > 0:
            marks += f'<i class="ring" style="left:{x(fv):.2f}%"></i>'
        company = esc(str(rec.get("company", "")))
        ticker = esc(str(rec.get("ticker", "")))
        summary = (
            f'<span class="rank">{_fmt_cell("rank", rec.get("rank", i + 1))}</span>'
            f'<span class="co"><b class="ticker">{ticker}</b><span class="company">{company}</span></span>'
            + cell("share_growth", rec, "r c-sh")
            + cell("f_score", rec, "r c-fs")
            + f'<span class="plot" aria-hidden="true">{grid}{marks}</span>'
            + cell("price", rec, "r c-pr")
            + cell("fair_value_est", rec, "r c-fv")
            + cell("fair_value_est_upside", rec, "r up")
        )
        why = render_breakdown_html(src, assumptions, treasury_10y=treasury_10y)
        anchor = f' id="{_anchor(rec["ticker"])}"' if "ticker" in rec else ""
        rows.append(f'<details class="row"{anchor}><summary>{summary}</summary>\n    {why}\n  </details>')

    return (
        '<div class="legend" aria-hidden="true"><span><i class="k-dot"></i>Price</span>'
        '<span><i class="k-ring"></i>Fair value, the mean of the models</span>'
        '<span><i class="k-tick"></i>One model&rsquo;s value</span><span><i class="k-gap"></i>The gap</span></div>\n'
        '<div class="list">\n'
        '  <div class="group" aria-hidden="true"><span></span><span></span><span class="held">Held up in testing</span>'
        '<span class="gapg">The gap <small>has not predicted returns</small></span></div>\n'
        '  <div class="head" aria-hidden="true"><span class="hide">#</span><span class="hide">Company</span>'
        '<span class="hide r">Shares, 1y</span><span class="hide r">F-score</span>'
        f'<span class="axis">{axis}</span><span class="hide r">Price</span><span class="hide r">Fair value</span>'
        '<span class="hide r">Upside</span></div>\n  '
        + "\n  ".join(rows)
        + "\n</div>\n"
        '<div class="after"><span>Log scale, so equal lengths are equal percentage gaps. Select a row to see '
        'how its fair value was reached.</span><a class="dl" href="undervalued.csv">Download CSV</a>'
        '<a href="undervalued.json">Download JSON</a></div>'
    )


def render_html(
    ranked: pd.DataFrame,
    *,
    asof: str,
    params: dict | None = None,
    generated: str | None = None,
    assumptions: ValuationAssumptions | None = None,
    filings_through: str | None = None,
    scoreboard: pd.DataFrame | None = None,
    strategy_labels: dict[str, str] | None = None,
    record_since: str | None = None,
    record_page: str | None = None,
    price_date: str | None = None,
    fonts: str | None = None,
) -> str:
    """The list's HTML page: no scripts, no external resources. Its fonts are
    inlined, or loaded from the directory ``fonts`` beside it (:func:`_font_face`).

    The list draws each name as a line from price to fair value on a shared log
    scale, every model the blend averaged a tick on it, with the share count and
    F-score — the signals that held up — before the gap that didn't. Every row
    opens in place to its breakdown (:func:`render_breakdown_html`).

    ``scoreboard`` (:func:`lti.track.summary`) is rendered under the list by
    :func:`render_scoreboard_html`, with ``strategy_labels`` naming its rows,
    ``record_since`` the first record's date and ``record_page`` a link to the
    full record. ``filings_through`` — the latest filing date in the fundamentals —
    goes beside the price date: prices are a day old, the filings can be months old.
    ``price_date`` is the last close the list was priced at, which is before ``asof``
    on a night run (the new day hasn't traded yet), a weekend or a holiday.
    ``assumptions`` are the ones ``ranked`` was valued at, for the breakdowns;
    without them, the defaults at ``params``' discount rate.
    """
    view = build_view(ranked)
    generated = generated or _now_utc_iso()
    params = params or {}
    asof_disp = html.escape(str(asof))
    gen_disp = html.escape(generated.replace("T", " ").replace("+00:00", " UTC"))

    if view.empty:
        body = f'<p class="empty">No names pass the filters for {asof_disp}.</p>'
    else:
        if assumptions is None:
            known = {k: params[k] for k in ("discount_rate", "growth_cap", "bond_yield") if params.get(k)}
            assumptions = ValuationAssumptions(**known)
        body = _list_html(ranked, view, assumptions, params.get("treasury_10y"))

    if price_date:
        when = f"Prices at the close on <strong>{_date(price_date)}</strong>."
    else:
        when = f"Prices as of <strong>{_date(asof)}</strong>."
    if filings_through:
        when += f" SEC filings through <strong>{_date(filings_through)}</strong>."
    meta_line = f"Prices as of {html.escape(str(price_date or asof))}"
    if filings_through:
        meta_line += f"; SEC filings through {html.escape(str(filings_through))}"
    meta_line += f"; generated {gen_disp}"
    summary = _params_summary(params)
    if summary:
        meta_line += f"; {summary}"
    board = render_scoreboard_html(scoreboard, labels=strategy_labels, since=record_since, record_page=record_page,
                                   shown=params.get("top_n"))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="index, follow">
<title>Undervalued today &mdash; {asof_disp}</title>
<style>{_font_face("Public Sans", "public-sans.woff2", href=fonts)}
{_INDEX_CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top"><span><a href="/">domalouf.com</a> / Investments</span><span class="tag">Not investment advice</span></header>
  <div class="intro">
    <h1>Undervalued today</h1>
    <div>
      <p class="lede">Each line runs from a company&rsquo;s price to its blended fair value. The grey ticks are
        the models that blend averages: where they scatter, the fair value is closer to a guess.</p>
      <p class="meta">{when}</p>
    </div>
  </div>
  {body}
  {_EVIDENCE}
  {board}
  {render_models_html()}
  <footer>
    {_NOTICE}
    <p class="meta-line">{meta_line}</p>
    <strong>How this works</strong>
    {_CAVEATS}
  </footer>
</div>
</body>
</html>
"""


# --- HTML: the record, kept like a scoreboard -------------------------------
#
# The published list's honest headline isn't what to buy but how long it has been
# scored: a board of lights, one per night a record was written, over the three
# years it takes to be worth believing, then every tracked list's results as
# painted plates at each horizon, filled in as they come due.

_RECORD_CSS = """
:root {
  color-scheme: dark;
  --field: #1f4a38; --plate: #163628; --bulb-off: #2c5a46; --bulb-gap: #234c3b; --bulb: #f4d35e;
  --chalk: #f3f4ec; --chalk-2: #b9cbbf;
  --concrete: #e3e6e1; --ink: #18231d; --muted: #56645b; --rule: #c3cac2;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--concrete); color: var(--ink);
  font: 400 16px/1.55 "Atkinson Hyperlegible Next", system-ui, -apple-system, "Segoe UI", sans-serif;
  font-variant-numeric: tabular-nums; }
.wrap { max-width: 1320px; margin: 0 auto; padding: 0 32px; }
a { color: inherit; text-underline-offset: 3px; }
a:focus-visible { outline: 3px solid var(--bulb); outline-offset: 2px; }
main a:focus-visible { outline-color: #2b63c9; }
.disp { font-family: "Big Shoulders Display", "Arial Narrow", sans-serif; }
.field { background: var(--field); color: var(--chalk); padding-bottom: 64px; }
.top { display: flex; justify-content: space-between; gap: 16px; padding: 18px 0; font-size: 14px; color: var(--chalk-2); }
.hero { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 25rem); gap: 24px 72px; align-items: end;
  padding: 40px 0 36px; }
.page { color: var(--bulb); font-weight: 700; margin: 0 0 10px; font-size: 17px; }
h1 { font: 900 clamp(52px, 8.4vw, 116px)/0.9 "Big Shoulders Display", "Arial Narrow", sans-serif; margin: 0; }
.say { margin: 0; color: var(--chalk-2); font-size: 17px; }
.say b { color: var(--chalk); }
.year { display: grid; grid-template-columns: 4.5rem repeat(12, minmax(0, 1fr)) 10rem; gap: 0 12px;
  align-items: start; padding: 10px 0; }
.year + .year { border-top: 1px solid rgba(243, 244, 236, 0.12); }
.ylab { font: 800 20px/1 "Big Shoulders Display", "Arial Narrow", sans-serif; color: var(--chalk-2); padding-top: 2px; }
.month { display: grid; grid-template-columns: repeat(7, 1fr); gap: 3px; }
.month i { display: block; aspect-ratio: 1; border-radius: 50%; background: var(--bulb-off); }
.month i.pre { background: transparent; }
.month i.x { background: var(--bulb-gap); }
.month i.on { animation: light 0.18s ease-out forwards; }
@keyframes light { to { background: var(--bulb); box-shadow: 0 0 6px rgba(244, 211, 94, 0.55); } }
.mlab { grid-column: 1 / -1; font-size: 12px; color: var(--chalk-2); margin-top: 4px; }
.mark { font-size: 14px; line-height: 1.3; color: var(--chalk); border-left: 3px solid var(--bulb); padding-left: 10px;
  align-self: center; }
.mark.dim { border-left-color: var(--bulb-off); color: var(--chalk-2); }
.cap { color: var(--chalk-2); font-size: 14px; margin: 14px 0 0; }
.plates { margin-top: 56px; }
.plates h2 { font: 900 44px/1 "Big Shoulders Display", "Arial Narrow", sans-serif; margin: 0 0 6px; }
.plates .lede { color: var(--chalk-2); margin: 0 0 22px; max-width: 74ch; }
.pscroll { overflow-x: auto; }
.ptable { min-width: 820px; }
.prow { display: grid; grid-template-columns: minmax(12rem, 1fr) repeat(var(--h), 8.5rem); gap: 8px 12px;
  align-items: start; padding: 5px 0; }
.phead { font-size: 14px; color: var(--chalk-2); align-items: end; }
.phead span:not(:first-child) { text-align: center; line-height: 1.3; }
.phead small { display: block; font-size: 12px; }
.pname { font-size: 17px; padding-top: 10px; }
.prow.this .pname { color: var(--bulb); font-weight: 700; }
.prow.yard .pname { color: var(--chalk-2); }
.pc { text-align: center; }
.pl { display: block; background: var(--plate); border-radius: 3px;
  font: 800 32px/1 "Big Shoulders Display", "Arial Narrow", sans-serif; padding: 9px 0 8px;
  box-shadow: inset 0 -2px 0 rgba(0, 0, 0, 0.25); }
.prow.this .pl { color: var(--bulb); }
.pl.blank { color: var(--bulb-off); }
.pc small { display: block; font-size: 12.5px; color: var(--chalk-2); margin-top: 3px; min-height: 1.3em; }
main { padding: 72px 0 96px; }
h2.sec { font: 900 44px/1 "Big Shoulders Display", "Arial Narrow", sans-serif; margin: 0 0 12px; }
.sec-lede { margin: 0 0 26px; max-width: 70ch; font-size: 17px; }
dl.lists { display: grid; grid-template-columns: minmax(0, 18rem) minmax(0, 1fr); gap: 0 32px; margin: 0; max-width: 1000px; }
dl.lists dt { font-weight: 700; padding: 12px 0; border-top: 1px solid var(--rule); }
dl.lists dd { margin: 0; padding: 12px 0; border-top: 1px solid var(--rule); max-width: 66ch; }
.how { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px 64px; margin-top: 72px; max-width: 1100px; }
.how h3 { font: 900 28px/1.05 "Big Shoulders Display", "Arial Narrow", sans-serif; margin: 0 0 8px; }
.how p { margin: 0; }
footer { margin-top: 72px; padding-top: 16px; border-top: 3px solid var(--ink); font-size: 14px; color: var(--muted); }
footer p { max-width: 84ch; }
footer strong { color: var(--ink); }
@media (prefers-reduced-motion: reduce) {
  .month i.on { animation: none; background: var(--bulb); }
}
@media (max-width: 960px) {
  .hero, .how { grid-template-columns: 1fr; }
  .year { grid-template-columns: repeat(6, minmax(0, 1fr)); row-gap: 10px; }
  .ylab, .mark { grid-column: 1 / -1; }
  dl.lists { grid-template-columns: 1fr; }
  dl.lists dd { border-top: 0; padding-top: 0; }
}
@media (max-width: 640px) {
  .wrap { padding: 0 16px; }
  .year { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .pl { font-size: 26px; }
}
"""

TRADING_DAYS_A_YEAR = 252


def _verdict(years: float) -> str:
    if years < 1:
        return "Too early to tell."
    if years < 3:
        return "Worth reading, not yet believing."
    return "Long enough to believe, if it still holds."


def _record_board(since: pd.Timestamp, record_days: set, last: pd.Timestamp) -> tuple[str, int]:
    """Three years (or more, once the record is longer) of mini-calendars, a light per day."""
    # whole calendar months from the first record's: a record starting mid-month ends mid-month too
    years = max(3, ((last.year - since.year) * 12 + last.month - since.month) // 12 + 1)
    n_lit = len(record_days)
    step = min(11.0, 1200.0 / max(n_lit, 1))  # the board lights up in about a second, however long the record
    lit = 0
    out: list[str] = []
    first = pd.Timestamp(year=since.year, month=since.month, day=1)
    for y in range(years):
        cells = [f'<div class="year"><span class="ylab">Year {y + 1}</span>']
        for k in range(12):
            month = first + pd.DateOffset(months=12 * y + k)
            days = month.days_in_month
            offset = month.dayofweek  # Monday first
            bulbs = ['<i class="pre"></i>'] * offset
            for d in range(1, days + 1):
                day = month + pd.Timedelta(days=d - 1)
                if day < since:
                    bulbs.append('<i class="pre"></i>')
                elif day.date() in record_days:
                    bulbs.append(f'<i class="on" style="animation-delay:{200 + lit * step:.0f}ms"></i>')
                    lit += 1
                elif day <= last:
                    bulbs.append('<i class="x"></i>')  # a weekend, a holiday, or a missed night
                else:
                    bulbs.append("<i></i>")
            bulbs += ['<i class="pre"></i>'] * (42 - offset - days)  # every month six weeks tall, so labels line up
            label = month.strftime("%b") + (f" {month.year}" if month.month == 1 or (y == 0 and k == 0) else "")
            cells.append(f'<div class="month">{"".join(bulbs)}<span class="mlab">{label}</span></div>')
        if y == 0:
            cells.append('<span class="mark">A year: the least worth reading</span>')
        elif y == 2:
            cells.append('<span class="mark">Three years: the least worth believing</span>')
        else:
            cells.append(f'<span class="mark dim">{y + 1} years</span>')
        out.append("".join(cells) + "</div>")
    return "\n".join(out), n_lit


def render_record_html(
    scoreboard: pd.DataFrame | None,
    *,
    record_dates: list[str] | None = None,
    labels: dict[str, str] | None = None,
    notes: dict[str, str] | None = None,
    asof: str | None = None,
    generated: str | None = None,
    horizons: tuple[int, ...] = (1, 3, 6, 12),
    this: str = "undervalued_list",
    yardstick: str = "universe",
    fonts: str | None = None,
) -> str:
    """The forward track record as a page of its own: script-free, with ``fonts`` as in :func:`render_html`.

    ``record_dates`` are the days a record was written (:func:`lti.track.load_records`),
    one light each; ``scoreboard`` is :func:`lti.track.summary`, shown as a plate per
    list and horizon, with a horizon not yet due saying when it first will be.
    ``labels`` and ``notes`` name each list and say why it is tracked.
    """
    esc = html.escape
    labels, notes = labels or {}, notes or {}
    generated = generated or _now_utc_iso()
    gen_disp = esc(generated.replace("T", " ").replace("+00:00", " UTC"))
    days = sorted({pd.Timestamp(d).normalize() for d in (record_dates or [])})
    n = len(days)

    if days:
        since, last = days[0], days[-1]
        years = ((last - since).days + 1) / 365.25
        h1 = f"{n} night{'s' if n != 1 else ''} on the record. {_verdict(years)}"
        board, lit = _record_board(since, {d.date() for d in days}, max(last, pd.Timestamp(asof or last).normalize()))
        say = (
            f"Every night since {_date(since.date())}, the published list and the others below are written down "
            "before the next day&rsquo;s prices exist, then scored on what happened. <b>A year of records is the "
            "least worth reading. Three years is the least worth believing.</b>"
        )
        cap = (f"Each light is a night the lists were written down, one per trading day: {lit} lit. "
               f"Three years hold about {3 * TRADING_DAYS_A_YEAR:,}.")
        board_html = (f'<div class="board" role="img" aria-label="A light for each day of the record\'s first '
                      f'years; {lit} are lit.">{board}</div>\n    <p class="cap">{cap}</p>')
    else:
        since = None
        h1 = "The record starts tonight."
        say = ("Each night the published list and several others will be written down before the next day&rsquo;s "
               "prices exist, then scored on what happened.")
        board_html = ""

    # plates: a row per list, a column per horizon, filled in as each comes due
    by = {}
    if scoreboard is not None and not scoreboard.empty:
        by = {(r.strategy, int(r.horizon)): r for r in scoreboard.itertuples(index=False)}
        horizons = tuple(sorted(set(horizons) | {int(h) for h in scoreboard["horizon"].unique()}))
    order = list(dict.fromkeys([*labels, *(s for s, _ in by)]))
    head = ['<span>List</span>']
    for h in horizons:
        due = ""
        if not any((s, h) in by for s in order) and since is not None:
            # bought at the next close, sold at the first one h months on (weekends skipped; holidays aren't known)
            end = pd.offsets.BDay().rollforward(since + pd.offsets.BDay() + pd.DateOffset(months=h))
            due = f"<small>first due {_date(end.date())}</small>"
        head.append(f"<span>{h}-month return{due}</span>")
    rows = [f'<div class="prow phead">{"".join(head)}</div>']

    def plate(val, small: str = "") -> str:
        text = "&mdash;" if _isnan(val) else f"{val:+.1%}"
        blank = " blank" if _isnan(val) else ""
        return f'<span class="pc"><span class="pl{blank}">{text}</span><small>{small}</small></span>'

    for s in order:
        cls = " this" if s == this else " yard" if s == yardstick else ""
        cells = []
        for h in horizons:
            r = by.get((s, h))
            if r is None:
                cells.append(plate(None))
            elif s == yardstick:
                cells.append(plate(r.ret, "the yardstick"))
            else:
                small = f"vs all {r.vs_universe:+.1%}" if not _isnan(r.vs_universe) else ""
                few = _fewer(r, by.get((yardstick, h)))
                cells.append(plate(r.ret, "<br>".join(filter(None, (small, few)))))
        name = esc(labels.get(s, s)) + (", ranked as published" if s == this else "")
        rows.append(f'<div class="prow{cls}"><span class="pname">{name}</span>{"".join(cells)}</div>')
    spy_cells = []
    for h in horizons:
        r = by.get((yardstick, h))
        spy_cells.append(plate(r.ret - r.vs_spy if r is not None else None))
    rows.append(f'<div class="prow yard"><span class="pname">S&amp;P 500 (SPY)</span>{"".join(spy_cells)}</div>')

    scored = [h for h in horizons if any((s, h) in by for s in order)]
    if scored:
        longest = max(scored)
        top = by.get((this, longest)) or by.get((yardstick, longest))
        plede = _board_lede(top, longest, None).replace("each list below", "each list")
    else:
        plede = "Nothing has been on record long enough to score yet. The plates fill in as each horizon comes due."

    lists = "".join(
        f"<dt>{esc(labels.get(s, s))}</dt><dd>{esc(notes.get(s, ''))}</dd>" for s in order if s in labels or s in notes
    )
    lists_html = (
        f'<h2 class="sec">The lists on the record</h2>\n'
        f'<p class="sec-lede">Each is a rule fixed before its results could be seen, written down every night and '
        f'never rewritten.</p>\n<dl class="lists">{lists}</dl>'
    ) if lists else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="index, follow">
<title>The record &mdash; Undervalued today</title>
<style>{_font_face("Big Shoulders Display", "big-shoulders-display.woff2", "800 900", href=fonts)}
{_font_face("Atkinson Hyperlegible Next", "atkinson-hyperlegible-next.woff2", "200 800", href=fonts)}
{_RECORD_CSS}</style>
</head>
<body>
<header class="field">
  <div class="wrap">
    <div class="top"><span><a href="/">domalouf.com</a> / <a href="./">Undervalued today</a> / The record</span><span class="tag">Not investment advice</span></div>
    <div class="hero">
      <div><p class="page">The record</p><h1>{h1}</h1></div>
      <p class="say">{say}</p>
    </div>
    {board_html}
    <div class="plates" id="scoreboard">
      <h2>Scoreboard</h2>
      <p class="lede">{plede}</p>
      <div class="pscroll"><div class="ptable" style="--h:{len(horizons)}">
      {chr(10).join(rows)}
      </div></div>
    </div>
  </div>
</header>
<main>
  <div class="wrap">
    {lists_html}
    <div class="how">
      <div><h3>Why it can be believed, eventually</h3><p>Every backtest in this project runs on companies that
        survived to today, and every idea in it was chosen after looking at the same fifteen years. The future is the
        one test free of both. A record is written once, after the close and before the next day&rsquo;s prices exist,
        and returns run from the next close: the first price anyone following it could get.</p></div>
      <div><h3>What it counts</h3><p>Total returns, dividends included, measured from today&rsquo;s prices rather
        than any stored at the time. A company acquired or delisted after a record stays in it at its last price, so
        unlike the backtests the record has no survivorship bias. Each list is compared with every company in the
        universe recorded the same day, and with the S&amp;P 500.</p></div>
    </div>
    <footer>
      {_NOTICE}
      <p>Generated {gen_disp}. <a href="./">Back to tonight&rsquo;s list</a></p>
    </footer>
  </div>
</main>
</body>
</html>
"""


# --- write them all -----------------------------------------------------


def write_artifacts(
    ranked: pd.DataFrame,
    out_dir: str | Path,
    *,
    asof: str,
    params: dict | None = None,
    generated: str | None = None,
    assumptions: ValuationAssumptions | None = None,
    filings_through: str | None = None,
    scoreboard: pd.DataFrame | None = None,
    strategy_labels: dict[str, str] | None = None,
    strategy_notes: dict[str, str] | None = None,
    record_since: str | None = None,
    record_dates: list[str] | None = None,
    price_date: str | None = None,
) -> list[Path]:
    """Write ``index.html``, ``record.html``, ``undervalued.json`` and
    ``undervalued.csv`` into ``out_dir`` (created if needed), and the pages' fonts
    into ``fonts/`` under it. Returns the written paths, fonts aside.

    An empty ``ranked`` still writes them all, so a stale snapshot never lingers.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated = generated or _now_utc_iso()

    html_path = out / "index.html"
    record_path = out / "record.html"
    json_path = out / "undervalued.json"
    csv_path = out / "undervalued.csv"

    shutil.copytree(_FONT_DIR, out / "fonts", dirs_exist_ok=True)
    html_path.write_text(
        render_html(ranked, asof=asof, params=params, generated=generated, assumptions=assumptions,
                    filings_through=filings_through, scoreboard=scoreboard,
                    strategy_labels=strategy_labels, record_since=record_since, record_page="record.html",
                    price_date=price_date, fonts="fonts"),
        encoding="utf-8",
    )
    record_path.write_text(
        render_record_html(scoreboard, record_dates=record_dates, labels=strategy_labels, notes=strategy_notes,
                           asof=price_date or asof, generated=generated, fonts="fonts"),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(
            build_payload(
                ranked, asof=asof, params=params, generated=generated, filings_through=filings_through,
                scoreboard=scoreboard,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    csv_path.write_text(render_csv(ranked), encoding="utf-8")

    return [html_path, record_path, json_path, csv_path]
