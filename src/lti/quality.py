"""One company's quality check: is it a good business, can it pay its debts, does
the profit reach the owners, and what does the price already assume?

A checklist for ruling companies out, not a score. Nothing here joins
:data:`lti.metrics.ALL_METRICS`: the screens built on several of these signals
haven't beaten their own universe (``lti factor-study``), so they are laid out to
be read, one by one, against the company's own record and its sector.

Four measures are defined here, by :func:`add_quality_check`; the rest come from
:mod:`lti.metrics` and :mod:`lti.history`:

``op_margin``
    operating income / revenue, on operating income as the filer tagged it
    (:func:`lti.metrics.ebit`). Safer than gross margin in this data.
``net_debt_ebitda``
    (interest-bearing debt − cash) / (EBIT + D&A): years of cash earnings to
    clear the debt. Negative means net cash; NaN when EBITDA isn't positive or
    the filing's debt couldn't be identified.
``interest_coverage``
    EBIT / interest expense: how many times over operating profit pays the
    interest. Negative when there is an operating loss; NaN without a figure for
    the interest (:func:`lti.rawtags.resolve_interest`).
``implied_growth``
    a reverse DCF (:func:`lti.valuation.implied_growth`): the growth in free
    cash flow per share at which the price is exactly fair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lti import history, metrics, pit, prices as prices_mod, sectors, valuation

TREND_YEARS = 5
# The sector median is of companies this size and up (the factor study's floor),
# and isn't quoted from fewer than this many of them.
PEER_MIN_MARKET_CAP = 500e6
MIN_PEERS = 10

GROUPS = ["Business quality", "Financial strength", "Cash and dilution", "What the price assumes"]


@dataclass(frozen=True)
class Check:
    key: str        # column in the snapshot and in annual_trend()
    label: str
    group: str
    fmt: str        # "pct", "multiple" or "score"
    question: str
    financials: bool = False  # does it mean anything for a bank, insurer, REIT or BDC?


CHECKS: list[Check] = [
    Check("roic", "Return on capital", "Business quality", "pct",
          "How much does each dollar tied up in the business earn?"),
    Check("roic_median", "Return on capital, 5-year median", "Business quality", "pct",
          "Is that return typical, or one good year?"),
    Check("op_margin", "Operating margin", "Business quality", "pct",
          "Is there pricing power, and is it steady?"),
    Check("net_debt_ebitda", "Net debt / EBITDA", "Financial strength", "multiple",
          "Years of cash earnings to clear the debt? Negative: net cash."),
    Check("interest_coverage", "Interest coverage", "Financial strength", "multiple",
          "How many times over does operating profit pay the interest?"),
    Check("f_score", "Piotroski F-score (of 9)", "Financial strength", "score",
          "Are the fundamentals improving? 7+ is strong, 0–3 weak."),
    Check("fcf_conversion", "Cash conversion, 5 years", "Cash and dilution", "pct",
          "How much of the reported profit became free cash flow?"),
    Check("share_growth", "Share count, 1-year change", "Cash and dilution", "pct",
          "Are you being diluted? Negative means shares are being retired.", financials=True),
    Check("shareholder_yield", "Shareholder yield", "Cash and dilution", "pct",
          "How much comes back as dividends and buybacks?", financials=True),
    Check("implied_growth", "Growth the price implies", "What the price assumes", "pct",
          "How fast must free cash flow grow to justify the price?"),
    Check("revenue_cagr", "Revenue growth, 5 years", "What the price assumes", "pct",
          "What has it managed so far?", financials=True),
    Check("eps_vs_norm", "Latest EPS / 5-year median", "What the price assumes", "multiple",
          "Is this a peak (well above 1) or a trough (well below)?", financials=True),
]


def add_quality_check(df: pd.DataFrame) -> pd.DataFrame:
    """``op_margin``, ``net_debt_ebitda`` and ``interest_coverage``, for a frame that has been through
    :func:`lti.metrics.add_fundamental_metrics`."""
    df = df.copy()
    ebit, revenues = metrics._col(df, "ebit"), metrics._col(df, "revenues")
    df["op_margin"] = metrics._safe_div(ebit, revenues.where(revenues > 0))
    ebitda = ebit + metrics._col(df, "dep_amort").abs()
    net_debt = metrics._col(df, "total_debt") - metrics._col(df, "cash").fillna(0.0)
    df["net_debt_ebitda"] = metrics._safe_div(net_debt, ebitda.where(ebitda > 0))
    interest = metrics._col(df, "interest_expense")
    df["interest_coverage"] = metrics._safe_div(ebit, interest.where(interest > 0))
    return df


def quality_snapshot(
    fund: pd.DataFrame,
    px: prices_mod.PriceData,
    asof,
    assumptions: valuation.ValuationAssumptions | None = None,
) -> pd.DataFrame:
    """Every operating company at ``asof`` with each of :data:`CHECKS`, its
    ``industry`` and ``is_financial``, indexed by cik.

    Values come from the latest filing, 10-K or 10-Q, except the multi-year ones
    and the F-score and share count, which compare fiscal years.
    """
    snap = pit.priced_snapshot(fund, asof, px, with_history=True)
    if snap.empty:
        return snap
    a = assumptions or valuation.market_assumptions(asof, px.rates)
    snap = add_quality_check(snap)
    snap["implied_growth"] = valuation.implied_growth(snap["price"], metrics._col(snap, "fcf_ps_norm"), a)
    sic = snap["sic"] if "sic" in snap.columns else pd.Series(np.nan, index=snap.index)
    snap["industry"] = sectors.industry(sic)
    snap["is_financial"] = sectors.is_financial(sic) | sectors.is_investment_company(sic)
    for c in CHECKS:
        if c.key not in snap.columns:
            snap[c.key] = np.nan
        if not c.financials:  # a lender's balance sheet is its product
            snap[c.key] = snap[c.key].where(~snap["is_financial"])
    return snap


def peer_medians(snap: pd.DataFrame, cik: int) -> tuple[pd.Series, int]:
    """The median of each check across the company's industry, and how many
    companies that is. NaN where fewer than :data:`MIN_PEERS` have a value."""
    keys = [c.key for c in CHECKS]
    industry = snap.at[cik, "industry"]
    if pd.isna(industry):
        return pd.Series(np.nan, index=keys), 0
    peers = snap[(snap["industry"] == industry).fillna(False) & (snap["market_cap"] >= PEER_MIN_MARKET_CAP)]
    values = peers[keys].astype("float64")
    return values.median().where(values.notna().sum() >= MIN_PEERS), len(peers)


def annual_trend(annual: pd.DataFrame, px: prices_mod.PriceData, symbol: str | None, years: int = TREND_YEARS) -> pd.DataFrame:
    """Each check at each of the last ``years`` fiscal years, indexed by period end.

    ``annual`` is :func:`lti.stock.annual_fundamentals`. The multi-year checks are
    recomputed over the window ending in that year, so a point means the same as
    the headline figure. Shareholder yield is on the market value at the filing.
    ``implied_growth`` is left out: it would need each past date's rates.
    """
    if annual.empty:
        return pd.DataFrame()
    a = add_quality_check(annual.sort_values("period_end").reset_index(drop=True))
    if symbol:  # the splits and prices of the security on the page
        a["ticker"] = symbol
    rows = []
    for end in range(max(0, len(a) - years), len(a)):
        window = a.iloc[max(0, end + 1 - history.HISTORY_YEARS): end + 1]
        rows.append(history.summarize_history(window, px.splits).iloc[0])
    last = a.tail(years)
    out = pd.DataFrame(rows).reset_index(drop=True)
    for col in ("roic", "op_margin", "net_debt_ebitda", "interest_coverage"):
        out[col] = metrics._col(last, col).to_numpy()

    out["shareholder_yield"] = np.nan
    if symbol and symbol in px.close.columns and "cfo" in last.columns:
        price = [prices_mod.price_on_or_before(px.close, symbol, d) for d in last["filed"]]
        shares = metrics._col(last, "shares_outstanding") * pit.split_factor_after(last["ticker"], last["filed"], px.splits)
        mcap = pd.Series(price, index=last.index, dtype="float64") * shares
        out["shareholder_yield"] = metrics.add_yield_metrics(last.assign(market_cap=mcap))["shareholder_yield"].to_numpy()
    out.index = pd.Index(last["period_end"], name="period_end")
    return out[[c.key for c in CHECKS if c.key in out.columns]].astype("float64")


def fmt(value, kind: str) -> str:
    """A check's value as text; an em dash where there isn't one."""
    if value is None or pd.isna(value):
        return "—"
    if kind == "pct":
        return f"{value:.1%}"
    return f"{value:.1f}×" if kind == "multiple" else f"{value:.0f}"


def _debt_free(row: pd.Series) -> bool:
    """Whether a missing interest figure means there is nothing to pay interest on.

    Zero debt alone doesn't: with ``total_debt_partial`` only one half of it was
    tagged (Wolfspeed's current half, at 0), and a filing that shows interest owes
    something, whatever its tags say.
    """
    partial = row.get("total_debt_partial")
    return (
        row.get("total_debt") == 0
        and not (pd.notna(partial) and bool(partial))
        and pd.isna(row.get("interest_expense"))
    )


def check_table(row: pd.Series, medians: pd.Series, trend: pd.DataFrame, group: str) -> pd.DataFrame:
    """One group's checks, ready to show: the latest value, the sector median, the
    annual values behind the trend line, and the range they covered."""
    out = []
    for c in (c for c in CHECKS if c.group == group):
        # rounded, or a flat line autoscales to its floating-point noise
        past = trend[c.key].dropna().round(6).tolist() if c.key in trend.columns else []
        # Withheld from the snapshot for a financial, so from its trend too
        if row["is_financial"] and not c.financials:
            past = []
        latest = fmt(row[c.key], c.fmt)
        if c.key == "interest_coverage" and pd.isna(row[c.key]) and _debt_free(row) and not row["is_financial"]:
            latest = "no debt"
        out.append(
            {
                "metric": c.label,
                "latest": latest,
                "sector_median": fmt(medians[c.key], c.fmt),
                "trend": past if len(past) > 1 else None,
                "range": f"{fmt(min(past), c.fmt)} to {fmt(max(past), c.fmt)}" if len(past) > 1 else "—",
                "question": c.question,
            }
        )
    return pd.DataFrame(out)


def cautions(row: pd.Series) -> list[str]:
    """What's wrong with this company's figures that the table can't show."""
    out = []
    fin = bool(row["is_financial"])
    if fin:
        out.append(
            "A bank, insurer, REIT or investment company: return on capital, operating margin, EBITDA, "
            "the F-score and free cash flow don't describe it, so they're left blank."
        )
    if not fin and pd.isna(row.get("ebit")):
        out.append(
            "The latest filing has no usable operating income tag, so return on capital, "
            "operating margin, net debt / EBITDA and interest coverage have no latest value."
        )
    elif not fin and pd.isna(row["net_debt_ebitda"]):
        if pd.isna(row.get("total_debt")):
            out.append("The latest filing's debt couldn't be identified, so net debt / EBITDA is blank: that isn't a clean bill.")
        elif pd.isna(row.get("dep_amort")):
            out.append("The latest filing has no depreciation figure, so net debt / EBITDA is blank.")
        else:
            out.append("EBITDA isn't positive, so there are no cash earnings to measure the debt against.")
    partial = row.get("total_debt_partial")
    if not fin and pd.notna(row["net_debt_ebitda"]) and pd.notna(partial) and bool(partial):
        out.append("Only part of the debt was tagged in the latest filing, so net debt / EBITDA is probably too low.")
    if not fin and pd.notna(row["net_debt_ebitda"]) and row.get("total_debt") != 0 and pd.isna(row.get("cash")):
        out.append("The latest filing's cash couldn't be identified, so net debt / EBITDA counts none and is probably too high.")
    if not fin and pd.notna(row.get("ebit")):
        if "interest_expense" not in row.index:
            out.append("Interest coverage needs a fundamentals table built since it was added: run `lti build-fundamentals`.")
        elif pd.isna(row["interest_coverage"]) and not _debt_free(row):
            out.append("The latest filing has no usable interest expense of its own, so interest coverage is blank: that isn't a clean bill.")
        elif pd.notna(row["interest_coverage"]) and row.get("interest_source") == "paid":
            out.append("Interest coverage uses the cash interest paid, because the income statement gives no usable expense.")
    # The yield counts an untagged dividend as none, so hold the tag against the payments
    dy, mcap, tagged = row.get("dividend_yield"), row.get("market_cap"), row.get("dividends_paid")
    if pd.notna(dy) and dy > 0 and pd.notna(mcap) and mcap > 0 and pd.notna(row["shareholder_yield"]):
        counted = abs(tagged) / mcap if pd.notna(tagged) else 0.0
        if counted < dy / 2:
            out.append(
                f"Shareholder yield is understated: dividends actually paid yield {dy:.1%}, but the "
                f"filing's cash-flow tag accounts for {counted:.1%}."
            )
    return out
