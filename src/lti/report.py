"""Render the "undervalued today" list to shareable static artifacts.

The Streamlit page ``app/views/undervalued.py`` is the interactive view; this
module is its headless twin. ``lti undervalued --out DIR`` calls
:func:`write_artifacts` to drop a self-contained ``index.html`` plus ``.json`` /
``.csv`` siblings — the daily public snapshot served from domalouf.com.

Nothing here touches the network or SEC data: the input is a finished
:func:`lti.valuation.rank_undervalued` result.

The page carries the six equations as well as the ranked names — rendered from
:data:`lti.valuation.MODEL_DOCS`, so the published explanation and the code that
does the arithmetic can't drift apart. Each row of the list opens in place to
show how that name's fair value was decided: a ``<details>`` whose summary is
the row itself, so the page stays script-free.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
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

# Each column's track in the list's grid, shared by the header and every row so
# they line up like a table. The company takes what's left.
_COLUMN_TRACKS: dict[str, str] = {
    "rank": "3.2em",
    "ticker": "5.6em",
    "company": "minmax(10.5em, 1fr)",
    "price": "6.2em",
    "fair_value_est": "6.4em",
    "fair_value_est_upside": "6.8em",
    "pe_norm": "5.4em",
    "dividend_yield": "5.6em",
    "profit_years": "5.6em",
    "share_growth": "5.6em",
    "f_score": "4.4em",
    "revenue_cagr": "5.8em",
    "fcf_conversion": "6.2em",
    "debt_to_equity": "4.6em",
}


def _tracks_width(tracks: list[str]) -> float:
    """The narrowest the grid can be, in em: every track at its minimum. The
    list is held at least this wide, so where the view is narrower the rows
    scroll sideways whole rather than overflowing their own backgrounds."""
    return sum(float(t.removeprefix("minmax(").split(",")[0].removesuffix("em")) for t in tracks)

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

# Right-aligned, monospaced numeric columns in the HTML table.
_NUMERIC_COLUMNS = {
    "rank",
    "price",
    "fair_value_est",
    "fair_value_est_upside",
    "pe_norm",
    "dividend_yield",
    "profit_years",
    "share_growth",
    "f_score",
    "revenue_cagr",
    "fcf_conversion",
    "debt_to_equity",
}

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


# --- HTML ---------------------------------------------------------------


def _fmt_cell(col: str, val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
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


def _upside_bar_pct(val, ceiling: float) -> float:
    if val is None or ceiling <= 0 or (isinstance(val, float) and math.isnan(val)):
        return 0.0
    return max(0.0, min(100.0, 100.0 * float(val) / ceiling))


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
    return " &middot; ".join(bits)


_CSS = """
:root {
  color-scheme: light dark;
  --bg: #fbfbfa; --panel: #ffffff; --ink: #1c1c1a; --muted: #6b6b66;
  --line: #e6e6e1; --accent: #1f6f5c; --bar: #cdeae0; --pos: #1f6f5c; --neg: #b23b3b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #16171a; --panel: #1e1f23; --ink: #e9e9e6; --muted: #9a9a94;
    --line: #2c2e33; --accent: #66c9ac; --bar: #244b41; --pos: #66c9ac; --neg: #e08585;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
/* Wide enough for every column on a 1280px laptop: at 1040px the table scrolled sideways there. */
.wrap { max-width: 1280px; margin: 0 auto; padding: 20px 20px 72px; }
/* One skinny line above the list: title, date, and the advice disclaimer as a tag. */
.top { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 14px; margin: 0 0 14px; }
h1 { font-size: 1.15rem; margin: 0; letter-spacing: -0.01em; }
.top .asof { color: var(--muted); font-size: 0.85rem; }
.top .tag { margin-left: auto; font-size: 0.75rem; color: var(--muted); padding: 2px 8px;
  border: 1px solid var(--line); border-radius: 999px; white-space: nowrap; }
.notice { margin: 0 0 10px; }
.meta { margin: 0 0 10px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
/* A container, so an opened row's breakdown can be exactly as wide as what's in view (100cqw)
   while the columns scroll sideways beneath it on a phone. */
.scroll { overflow-x: auto; container-type: inline-size; }
/* The list: a header and one <details> per name, each laid on the same grid tracks so the
   columns line up like a table's. The <summary> is the row, so the whole row opens it. */
.list { font-size: 0.9rem; }
.cells { display: grid; grid-template-columns: var(--tracks); align-items: center; }
.cells > span { padding: 10px 12px; white-space: nowrap; min-width: 0; }
.head { border-bottom: 1px solid var(--line); align-items: end; }
.head > span { font-weight: 600; color: var(--muted); text-transform: uppercase; font-size: 0.72rem;
  letter-spacing: 0.04em; white-space: normal; line-height: 1.3; }
.head > span.num { text-align: right; }
details.row { border-bottom: 1px solid var(--line); scroll-margin-top: 12px; }
details.row:last-child { border-bottom: 0; }
details.row > summary { list-style: none; cursor: pointer; }
details.row > summary::-webkit-details-marker { display: none; }
details.row > summary:hover { background: color-mix(in srgb, var(--accent) 6%, transparent); }
details.row > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
details.row[open] > summary { background: color-mix(in srgb, var(--accent) 10%, transparent); }
.cells > .num { text-align: right; font-variant-numeric: tabular-nums;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
/* the disclosure arrow rides in the rank cell, turning down when the row is open */
summary.cells > .rank { display: flex; justify-content: space-between; gap: 4px; }
summary.cells > .rank::before { content: "\\25B8"; color: var(--muted); font-family: -apple-system, BlinkMacSystemFont,
  "Segoe UI", Roboto, Helvetica, Arial, sans-serif; transition: transform 0.15s; }
details.row[open] .cells > .rank::before { transform: rotate(90deg); color: var(--accent); }
.cells > .company { white-space: normal; line-height: 1.35; }
.cells > .ticker { font-weight: 600; }
.cells > .good { color: var(--pos); }
.cells > .bad { color: var(--neg); }
.evidence { margin: 26px 0 0; padding: 14px 16px; border: 1px solid var(--line); border-radius: 12px;
  background: var(--panel); font-size: 0.9rem; }
.evidence h2 { font-size: 1rem; margin: 0 0 6px; }
.evidence p { margin: 0 0 8px; }
.evidence p:last-child { margin-bottom: 0; }
.score { margin-top: 26px; }
.score h2 { font-size: 1.05rem; margin: 0 0 4px; }
.score .lede { color: var(--muted); font-size: 0.85rem; margin: 0 0 12px; }
table.board { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
table.board th { text-align: right; font-weight: 600; color: var(--muted); text-transform: uppercase;
  font-size: 0.7rem; letter-spacing: 0.04em; padding: 8px 12px; border-bottom: 1px solid var(--line); }
table.board th:first-child, table.board td:first-child { text-align: left; }
table.board td { padding: 8px 12px; border-bottom: 1px solid var(--line); text-align: right;
  font-variant-numeric: tabular-nums; white-space: nowrap; }
table.board td:first-child { white-space: normal; }
table.board tr:last-child td { border-bottom: 0; }
table.board tr.this td { font-weight: 600; background: color-mix(in srgb, var(--accent) 8%, transparent); }
table.board tr.yard td { color: var(--muted); }
table.board .pos { color: var(--pos); } table.board .neg { color: var(--neg); }
.cells > .upside { position: relative; align-self: stretch; display: flex; align-items: center;
  justify-content: flex-end; }
.cells > .upside .val { position: relative; z-index: 1; color: var(--pos); font-weight: 600; }
.cells > .upside::before { content: ""; position: absolute; inset: 6px auto 6px 0;
  width: var(--w, 0%); background: var(--bar); border-radius: 3px; }
/* An opened row's arithmetic. Sticky at the left, as wide as the view, so on a phone it stays
   put and readable however far the columns above it are scrolled. */
.why { position: sticky; left: 0; width: 100cqw; padding: 2px 16px 16px; }
/* The equations: one card each, showing only the name and formula. Hovering a card (or tapping
   it, which focuses it) drops its explanation down over the page beneath it. Pure CSS. */
.models { margin-top: 26px; }
.models h2 { font-size: 0.95rem; margin: 0 0 10px; }
.models h2 span { color: var(--muted); font-weight: 400; font-size: 0.82rem; }
.eqs { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.model { position: relative; background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  padding: 10px 12px; cursor: help; outline: none; }
.model:hover, .model:focus, .model:focus-within { z-index: 5; border-color: var(--accent);
  border-bottom-left-radius: 0; border-bottom-right-radius: 0; }
.model h3 { font-size: 0.9rem; margin: 0 0 6px; }
.model code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.78rem; background: color-mix(in srgb, var(--accent) 8%, transparent);
  padding: 2px 6px; border-radius: 4px; display: inline-block; overflow-wrap: anywhere; }
.model .pop { display: none; position: absolute; top: 100%; left: -1px; right: -1px;
  background: var(--panel); border: 1px solid var(--accent); border-top: 0;
  border-radius: 0 0 10px 10px; padding: 4px 12px 12px; box-shadow: 0 10px 24px rgba(0, 0, 0, 0.14); }
.model:hover .pop, .model:focus .pop, .model:focus-within .pop { display: block; }
.model p { margin: 0 0 8px; font-size: 0.85rem; }
.model dl { margin: 0; font-size: 0.8rem; color: var(--muted); }
.model dt { font-weight: 600; color: var(--ink); }
.model dd { margin: 0 0 6px; }
.blend { font-size: 0.88rem; margin: 12px 0; padding: 8px 12px; border-radius: 6px;
  background: color-mix(in srgb, var(--accent) 8%, transparent); }
.calcs { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px; }
.calc { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; min-width: 0; }
.calc h4 { margin: 0 0 6px; font-size: 0.88rem; }
.calc code { display: block; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.76rem; color: var(--muted); margin-bottom: 6px; overflow-wrap: anywhere; }
.calc .arith { margin: 0; font-size: 0.84rem; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.calc.silent { opacity: 0.55; }
table.vars { width: 100%; border-collapse: collapse; margin: 14px 0 0; font-size: 0.83rem; }
table.vars th { text-align: left; font-weight: 600; color: var(--muted); text-transform: uppercase;
  font-size: 0.7rem; letter-spacing: 0.04em; border-bottom: 1px solid var(--line); }
table.vars td { border-bottom: 1px solid var(--line); }
table.vars tr:last-child td { border-bottom: 0; }
table.vars th, table.vars td { padding: 6px 10px 6px 0; white-space: normal; }
table.vars td.sym { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; }
table.vars td.num { white-space: nowrap; }
table.vars td.src { color: var(--muted); }
.foot { color: var(--muted); font-size: 0.82rem; margin-top: 26px; }
.foot ul { padding-left: 18px; margin: 8px 0; }
.foot p { margin: 0 0 10px; }
@media (max-width: 1000px) { .eqs { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.foot a, a { color: var(--accent); }
.dl { display: inline-block; margin-top: 18px; font-size: 0.88rem; }
.empty { padding: 40px 16px; text-align: center; color: var(--muted); }
/* On a phone the numbers still scroll sideways, but the ticker stays put beside them, and company names wrap
   to two short lines rather than three. */
@media (max-width: 700px) {
  .wrap { padding: 28px 14px 56px; }
  .cells > span { padding: 9px 9px; }
  .cells > .ticker { position: sticky; left: 0; z-index: 2; background: var(--panel);
    box-shadow: 1px 0 0 var(--line); align-self: stretch; display: flex; align-items: center; }
  .head > .ticker { align-items: flex-end; }
  details.row[open] .cells > .ticker { background: color-mix(in srgb, var(--accent) 10%, var(--panel)); }
  .cells > .company { font-size: 0.82rem; }
  .why { padding: 2px 12px 14px; }
  .calcs { grid-template-columns: 1fr; }
  .eqs { grid-template-columns: 1fr; }
  .top .tag { margin-left: 0; }
  table.vars thead { display: none; }
  table.vars td.src { font-size: 0.78rem; }
}
"""


def render_models_html() -> str:
    """The six equations, explained — rendered from :data:`lti.valuation.MODEL_DOCS`.

    Each equation is a card showing only its name and formula; its explanation
    appears on hover (or on tap, which focuses the card) through CSS alone,
    keeping the artifact script-free and self-contained.
    """
    blocks: list[str] = []
    for m in MODELS:
        d = MODEL_DOCS[m]
        blocks.append(
            f"""    <div class="model" tabindex="0">
      <h3>{html.escape(d.label)}</h3>
      <code>{html.escape(d.formula)}</code>
      <div class="pop">
        <p>{html.escape(d.idea)} It takes {html.escape(d.inputs)}</p>
        <dl>
          <dt>At the default assumptions</dt><dd>{html.escape(d.at_defaults)}</dd>
          <dt>No value when</dt><dd>{html.escape(d.silent)}</dd>
          <dt>Where it misleads</dt><dd>{html.escape(d.misleads)}</dd>
        </dl>
      </div>
    </div>"""
        )
    return f"""<section class="models">
  <h2>The {len(MODELS)} valuation equations <span>&middot; hover one for what it does and assumes</span></h2>
  <div class="eqs">
{chr(10).join(blocks)}
  </div>
</section>"""


def _anchor(ticker) -> str:
    return "why-" + "".join(ch if ch.isalnum() else "-" for ch in str(ticker))


def render_breakdown_html(
    row: pd.Series,
    assumptions: ValuationAssumptions | None = None,
    *,
    treasury_10y: float | None = None,
) -> str:
    """How one name's fair value was decided — what its row opens to.

    The mean that made the fair value, each equation with the company's own
    numbers in place of the symbols (:func:`lti.valuation.explain`), and every
    variable those equations used with where it came from
    (:func:`lti.valuation.explain_inputs`). Script-free, like the rest.
    """
    a = assumptions or ValuationAssumptions()
    esc = html.escape
    models = []
    for m in MODELS:
        if m not in row.index:
            continue
        d = MODEL_DOCS[m]
        silent = pd.isna(row[m])
        models.append(
            f'<div class="calc{" silent" if silent else ""}"><h4>{esc(d.label)}</h4>'
            f"<code>{esc(d.formula)}</code>"
            f'<p class="arith">{esc(explain(m, row, a))}</p></div>'
        )
    variables = "".join(
        f'<tr><td class="sym">{esc(sym)}</td><td>{esc(name)}</td>'
        f'<td class="num">{esc(val)}</td><td class="src">{esc(src)}</td></tr>'
        for sym, name, val, src in explain_inputs(row, a, treasury_10y=treasury_10y)
    )
    return f"""<div class="why">
      <p class="blend"><strong>Fair value:</strong> {esc(explain_blend(row))}</p>
      <div class="calcs">{"".join(models)}</div>
      <table class="vars"><thead><tr><th>Symbol</th><th>Variable</th><th>Value</th><th>Where it comes from</th></tr></thead>
        <tbody>{variables}</tbody></table>
    </div>"""


# The full disclaimer, in the footer; the header carries a short tag saying the
# same thing, so a public page of "+180% upside" still says it up front.
_NOTICE = """<p class="notice"><strong>Not investment advice.</strong> This is a
screener's output, for research and learning: the numbers come straight from
SEC filings and simple valuation models, and can be wrong or out of date. Do
your own research before buying or selling anything.</p>"""


# What this project's own tests say about the ranking it publishes. Up front, not
# in the footer: a page of "+150% upside" reads as a tip sheet unless it says this.
_EVIDENCE = """<div class="evidence">
  <h2>Read this as a research list, not a ranking of what to buy</h2>
  <p><strong>The size of the gap has not predicted returns.</strong> Tested on this
  project&rsquo;s own data back to 2012, a wider gap between fair value and price did not go
  with a better return over the following year, and the thirty widest gaps did no better
  than the average company they were chosen from. Usually the market knows why a stock is
  cheap.</p>
  <p><strong>What did hold up</strong>, in a test whose rules were fixed before its results
  were seen: companies that are not issuing new shares, and companies with a high
  Piotroski F-score (nine yes-or-no checks of whether the business is getting financially
  stronger). Both are shown for every name
  above &mdash; <em>Share count, 1y</em> and <em>F-score</em> &mdash; so a wide gap can be
  read against them: a cheap company that is diluting its owners, or weakening, is the
  usual way a gap stays wide.</p>
  <p>The list is scored in public from the day it started: see
  <a href="#scoreboard">the scoreboard</a> below.</p>
</div>"""


def _pct_cell(val, *, signed: bool = True, colour: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "<td>&mdash;</td>"
    cls = f' class="{"pos" if val > 0 else "neg"}"' if colour and val else ""
    return f"<td{cls}>{val:+.1%}</td>" if signed else f"<td{cls}>{val:.1%}</td>"


def render_scoreboard_html(
    scoreboard: pd.DataFrame | None,
    *,
    labels: dict[str, str] | None = None,
    since: str | None = None,
    this: str = "undervalued_list",
    yardstick: str = "universe",
) -> str:
    """How every tracked list has done since it was written down, the published one among them.

    ``scoreboard`` is :func:`lti.track.summary`: a row per strategy and horizon
    that has come due. Returns run from the close after each record, so nothing
    here was known when the list was made. An empty or missing scoreboard still
    renders the section — saying that nothing has come due yet is the honest state
    of a young record.
    """
    labels = labels or {}
    head = '<div class="score" id="scoreboard">\n  <h2>Scoreboard: how the lists have done</h2>\n'
    started = f" since {html.escape(str(since))}" if since else ""
    if scoreboard is None or scoreboard.empty:
        return (
            head + f'  <p class="lede">Every night{started}, this list and several others are written down '
            "before the next day&rsquo;s prices exist. Nothing has been on record long enough to score yet.</p>\n</div>"
        )
    horizons = sorted(int(h) for h in scoreboard["horizon"].unique())
    by = {(r.strategy, int(r.horizon)): r for r in scoreboard.itertuples(index=False)}
    order = list(dict.fromkeys([*labels, *scoreboard["strategy"]]))
    order = [s for s in order if any((s, h) in by for h in horizons)]

    cols = "".join(
        f"<th>{h}-month return</th><th>vs all companies</th>" for h in horizons
    )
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
                cells += _pct_cell(r.ret) + _pct_cell(r.vs_universe, colour=True)
        cls = ' class="this"' if s == this else ' class="yard"' if s == yardstick else ""
        name = html.escape(labels.get(s, s)) + (" &mdash; this page" if s == this else "")
        rows.append(f"<tr{cls}><td>{name}</td>{cells}</tr>")
    spy = ""
    for h in horizons:
        r = by.get((yardstick, h))
        spy += (_pct_cell(r.ret - r.vs_spy) if r is not None else "<td>&mdash;</td>") + "<td>&mdash;</td>"
    rows.append(f'<tr class="yard"><td>S&amp;P 500 (SPY)</td>{spy}</tr>')

    longest = max(horizons)
    top = by.get((this, longest)) or by.get((yardstick, longest))
    months = int(top.months) if top is not None else 0
    records = int(top.records) if top is not None else 0
    young = (
        " <strong>That is far too little to tell skill from luck</strong> &mdash; a year of monthly records is the "
        "least worth reading, and several years the least worth believing."
        if months < 12 else ""
    )
    return (
        head
        + f'  <p class="lede">Every night{started}, each list below is written down before the next day&rsquo;s '
        "prices exist, then scored on what its holdings returned from the next close &mdash; dividends included, "
        "companies that are later delisted kept in. Averages over "
        f"{records} daily record{'s' if records != 1 else ''} in {months} month{'s' if months != 1 else ''} "
        f"at the {longest}-month horizon.{young}</p>\n"
        f'  <div class="card"><div class="scroll"><table class="board">\n  <thead><tr><th>List</th>{cols}</tr></thead>\n'
        "  <tbody>" + "\n  ".join(rows) + "</tbody></table></div></div>\n</div>"
    )


_CAVEATS = """
<ul>
  <li><strong>Universe:</strong> companies whose latest 10-K was filed on or before
      the as-of date, one row each, with a ticker, positive revenue and above the
      market-cap floor; commodity and crypto trusts are left out. Each filing&rsquo;s
      per-share figures are restated for any stock split since it was filed.</li>
  <li><strong>Fair value</strong> is the mean of the DCF, Lynch, Graham (&times;2),
      DDM and EPV models that produced a number (each equation is spelled out
      above), run on <em>normalized</em>
      earnings &mdash; the median of the last five years&rsquo; EPS and free cash
      flow, not the latest year alone &mdash; with growth from the five-year revenue
      trend. <em>Upside</em> is fair value &divide; price &minus; 1. Ranked by upside,
      descending; upsides above +500% are dropped as likely data errors.</li>
  <li><strong>Only steady earners:</strong> profitable now and in most of the last
      five years (a year counts only if EPS, net income and operating income were
      all positive); financials and business development companies are left out.
      <em>Cash conversion</em> is five years&rsquo; free cash flow over net income.</li>
  <li><strong>Share count, 1y</strong> is the change in shares outstanding between the last
      two annual reports, adjusted for splits: negative is a buyback, green; more than +3%
      is dilution, red. <strong>F-score</strong> is Piotroski&rsquo;s, 0 to 9: 7 and up is
      green, 3 and under red.</li>
  <li><strong>Candidates, not a buy list.</strong> Backtested, the widest gaps have
      done no better than the average company they were picked from: usually the market
      knows why a stock is cheap. Watch for businesses in lasting decline &mdash; normalized earnings
      assume the last five years are a fair guide. The universe is also
      survivorship-biased.</li>
  <li><strong>Six models, fewer opinions.</strong> Lynch, both Grahams and earnings power
      all multiply the same EPS, so they mostly restate that one number at different
      multiples. The DCF runs on cash flow and the dividend discount on cash actually
      paid out &mdash; those two are the ones that can disagree for a reason. The spread
      between the models is as much the output as the average is.</li>
</ul>
"""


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
) -> str:
    """A self-contained HTML page: no scripts, no external resources.

    ``scoreboard`` (:func:`lti.track.summary`) is rendered under the list by
    :func:`render_scoreboard_html`, with ``strategy_labels`` naming its rows and
    ``record_since`` the first record's date.

    ``filings_through`` — the latest filing date in the fundamentals — goes in the
    header beside the price date: prices are a day old, the filings can be months old.

    Every row opens in place to its breakdown (:func:`render_breakdown_html`).
    ``assumptions`` are the ones ``ranked`` was valued at, for those
    breakdowns; without them, the defaults at ``params``' discount rate.
    """
    view = build_view(ranked)
    generated = generated or _now_utc_iso()
    params = params or {}

    asof_disp = html.escape(str(asof))
    gen_disp = html.escape(generated.replace("T", " ").replace("+00:00", " UTC"))
    summary = _params_summary(params)

    if view.empty:
        body = f'<div class="card"><div class="empty">No names pass the filters for {asof_disp}.</div></div>'
    else:
        ceiling = 0.0
        if "fair_value_est_upside" in view.columns:
            ups = view["fair_value_est_upside"].dropna()
            ceiling = float(ups.max()) if not ups.empty else 0.0

        if assumptions is None:
            known = {k: params[k] for k in ("discount_rate", "growth_cap", "bond_yield") if params.get(k)}
            assumptions = ValuationAssumptions(**known)
        treasury_10y = params.get("treasury_10y")

        def cls(c: str) -> str:
            return " ".join(x for x in (c.replace("_", "-"), "num" if c in _NUMERIC_COLUMNS else "") if x)

        tracks = [_COLUMN_TRACKS.get(c, "6em") for c in view.columns]
        head = "".join(
            f'<span class="{cls(c)}">{html.escape(_COLUMN_LABELS.get(c, c))}</span>' for c in view.columns
        )
        rows: list[str] = []
        for i, rec in enumerate(view.to_dict("records")):
            cells: list[str] = []
            for c in view.columns:
                val = rec[c]
                text = _fmt_cell(c, val)
                if c == "fair_value_est_upside":
                    w = _upside_bar_pct(val, ceiling)
                    cells.append(f'<span class="num upside" style="--w:{w:.1f}%"><span class="val">{text}</span></span>')
                else:
                    cells.append(f'<span class="{" ".join(x for x in (cls(c), _signal_class(c, val)) if x)}">{text}</span>')
            why = render_breakdown_html(ranked.iloc[i], assumptions, treasury_10y=treasury_10y)
            anchor = f' id="{_anchor(rec["ticker"])}"' if "ticker" in rec else ""
            rows.append(
                f'<details class="row"{anchor}><summary class="cells">{"".join(cells)}</summary>\n'
                f"    {why}\n  </details>"
            )
        body = (
            f"<style>.list {{ --tracks: {' '.join(tracks)}; min-width: {_tracks_width(tracks):g}em; }}</style>\n"
            '  <div class="card"><div class="scroll"><div class="list">\n'
            f'  <div class="cells head" aria-hidden="true">{head}</div>\n  '
            + "\n  ".join(rows)
            + "\n  </div></div></div>\n"
            '  <a class="dl" href="undervalued.csv">Download CSV</a>'
        )

    asof_line = f"prices as of {asof_disp}"
    if filings_through:
        asof_line += f" &middot; filings through {html.escape(str(filings_through))}"
    meta_line = f"Prices as of <strong>{asof_disp}</strong>"
    if filings_through:
        meta_line += f" &middot; SEC filings through <strong>{html.escape(str(filings_through))}</strong>"
    meta_line += f" &middot; generated {gen_disp}"
    if summary:
        meta_line += f" &middot; {summary}"
    models = render_models_html()
    board = render_scoreboard_html(scoreboard, labels=strategy_labels, since=record_since)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="index, follow">
<title>Undervalued today &mdash; {asof_disp}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <h1>Undervalued today</h1>
    <span class="asof">{asof_line}</span>
    <span class="tag">Not investment advice</span>
  </header>
  {body}
  {_EVIDENCE}
  {board}
  {models}
  <div class="foot">
    {_NOTICE}
    <p class="meta">{meta_line}</p>
    <strong>How this works</strong>
    {_CAVEATS}
  </div>
</div>
</body>
</html>
"""


# --- write all three ---------------------------------------------------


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
    record_since: str | None = None,
) -> list[Path]:
    """Write ``index.html``, ``undervalued.json`` and ``undervalued.csv`` into
    ``out_dir`` (created if needed). Returns the written paths.

    An empty ``ranked`` still writes all three, so a stale snapshot never lingers.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated = generated or _now_utc_iso()

    html_path = out / "index.html"
    json_path = out / "undervalued.json"
    csv_path = out / "undervalued.csv"

    html_path.write_text(
        render_html(ranked, asof=asof, params=params, generated=generated, assumptions=assumptions,
                    filings_through=filings_through, scoreboard=scoreboard,
                    strategy_labels=strategy_labels, record_since=record_since),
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

    return [html_path, json_path, csv_path]
