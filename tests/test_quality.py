"""The Stock page's quality check, and the reverse DCF behind it.

Pure logic — no SEC data or network needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import lti  # noqa: F401  (configures secfsdstools)
from lti import metrics, quality, stock
from lti.prices import PriceData
from lti.valuation import ValuationAssumptions, implied_growth, two_stage_dcf

ASOF = "2025-06-02"


def _row(cik, fy, *, sic=2000, op=130.0, debt=300.0, shares=100.0, **extra):
    return dict(
        cik=cik, ticker=f"T{cik}", company=f"T{cik} Inc", sic=sic, form="10-K", fiscal_year=fy,
        period_end=pd.Timestamp(fy, 12, 31), filed=pd.Timestamp(fy + 1, 3, 3),
        revenues=1000.0 * 1.05 ** (fy - 2015), net_income=100.0, eps=100.0 / shares,
        operating_income=op, operating_income_reported=op, dep_amort=20.0, assets=1500.0,
        equity=1000.0, liabilities=500.0, liabilities_noncurrent=300.0, assets_current=400.0,
        liabilities_current=200.0, cash=50.0, debt_current=0.0, total_debt=debt, ppe_net=600.0,
        interest_expense=13.0, interest_source="expense",
        shares_outstanding=shares, cfo=140.0, capex=50.0, free_cash_flow=90.0,
        dividends_paid=-40.0, buybacks=20.0, **extra,
    )


def _world(rows, splits=None, price=20.0):
    fund = pd.DataFrame(rows)
    days = pd.bdate_range("2015-01-01", ASOF)
    close = pd.DataFrame(price, index=days, columns=sorted(fund["ticker"].unique()))
    splits = splits if splits is not None else pd.DataFrame(columns=["ticker", "date", "ratio"])
    return fund, PriceData(adj=close, close=close, splits=splits)


# --- reverse DCF -------------------------------------------------------------


@pytest.mark.parametrize("g", [0.0, 0.04, 0.12])
def test_implied_growth_inverts_the_dcf(g):
    a, fcf = ValuationAssumptions(), pd.Series([2.0, 7.5])
    price = two_stage_dcf(fcf, pd.Series(g, index=fcf.index), a)
    assert implied_growth(price, fcf, a).tolist() == pytest.approx([g, g], abs=1e-6)


def test_implied_growth_is_not_clipped_like_the_forward_model():
    a = ValuationAssumptions()
    out = implied_growth(pd.Series([5.0, 200.0]), pd.Series([1.0, 1.0]), a)
    assert out[0] < 0 and out[1] > a.growth_cap


def test_implied_growth_abstains():
    price, fcf = pd.Series([10.0, 10.0, np.nan, 1e9]), pd.Series([-1.0, np.nan, 1.0, 1.0])
    assert implied_growth(price, fcf, ValuationAssumptions()).isna().all()


# --- the new ratios ----------------------------------------------------------


def test_margin_and_net_debt():
    df = quality.add_quality_check(metrics.add_fundamental_metrics(pd.DataFrame(
        [_row(1, 2015), _row(2, 2015, debt=0.0), _row(3, 2015, op=-30.0), _row(4, 2015, debt=np.nan)]
    )))
    assert df["op_margin"].tolist() == pytest.approx([0.13, 0.13, -0.03, 0.13])
    # (300 - 50) / (130 + 20); net cash is negative; no EBITDA or unknown debt is no number
    assert df["net_debt_ebitda"].tolist() == pytest.approx([250 / 150, -50 / 150, np.nan, np.nan], nan_ok=True)


def test_interest_coverage():
    rows = [_row(c, 2015, op=op) for c, op in ((1, 130.0), (2, -26.0), (3, 130.0))]
    rows[2]["interest_expense"] = 0.0
    df = quality.add_quality_check(metrics.add_fundamental_metrics(pd.DataFrame(rows)))
    assert df["interest_coverage"].tolist() == pytest.approx([10.0, -2.0, np.nan], nan_ok=True)


def test_a_debt_free_company_reads_as_that_rather_than_as_a_gap():
    rows = [_row(1, fy, debt=0.0) for fy in range(2020, 2025)]
    for r in rows:
        r.update(interest_expense=np.nan, interest_source="missing")
    fund, px = _world(rows)
    row = quality.quality_snapshot(fund, px, ASOF).loc[1]
    table = quality.check_table(row, row, pd.DataFrame(), "Financial strength").set_index("metric")
    assert table.loc["Interest coverage", "latest"] == "no debt"
    assert not any("nterest" in c for c in quality.cautions(row))


@pytest.mark.parametrize("extra", [
    dict(total_debt_partial=True, interest_expense=np.nan),  # only the current half tagged, at 0
    dict(operating_income_reported=np.nan, interest_expense=499.0),  # it pays interest
])
def test_zero_tagged_debt_is_not_always_no_debt(extra):
    fund, px = _world([{**_row(1, fy, debt=0.0), **extra} for fy in range(2020, 2025)])
    row = quality.quality_snapshot(fund, px, ASOF).loc[1]
    table = quality.check_table(row, row, pd.DataFrame(), "Financial strength").set_index("metric")
    assert table.loc["Interest coverage", "latest"] == "—"
    assert "nterest coverage" in " ".join(quality.cautions(row))


def test_the_new_measures_are_not_rankable():
    assert not {"op_margin", "net_debt_ebitda", "interest_coverage", "implied_growth"} & set(metrics.ALL_METRICS)


# --- against the sector ------------------------------------------------------


def test_medians_come_from_big_enough_companies_in_the_same_industry():
    rows = [_row(c, fy, op=100.0 + c) for c in range(1, 12) for fy in range(2020, 2025)]
    rows += [_row(50, fy, op=900.0, shares=1.0) for fy in range(2020, 2025)]  # $20 of market cap
    rows += [_row(60, fy, sic=1311) for fy in range(2020, 2025)]  # alone in energy
    for r in rows:
        if r["cik"] != 50:
            r["shares_outstanding"] = 100e6
    fund, px = _world(rows)
    snap = quality.quality_snapshot(fund, px, ASOF)
    med, n = quality.peer_medians(snap, 1)
    assert n == 11
    assert med["op_margin"] == pytest.approx(106.0 / (1000 * 1.05**9))
    med, n = quality.peer_medians(snap, 60)
    assert n == 1 and med.isna().all()


def test_financials_are_blanked_where_a_measure_does_not_apply():
    fund, px = _world([_row(1, fy, sic=6022) for fy in range(2020, 2025)])
    row = quality.quality_snapshot(fund, px, ASOF).loc[1]
    assert np.isnan(row["roic"]) and np.isnan(row["net_debt_ebitda"]) and np.isnan(row["implied_growth"])
    assert row["share_growth"] == pytest.approx(0.0)
    trend = quality.annual_trend(stock.annual_fundamentals(fund, 1), px, "T1")
    table = quality.check_table(row, quality.peer_medians(quality.quality_snapshot(fund, px, ASOF), 1)[0],
                                trend, "Business quality")
    assert (table["latest"] == "—").all() and table["trend"].isna().all()
    assert len(quality.cautions(row)) == 1


# --- the trend ---------------------------------------------------------------


def test_trend_ends_on_the_headline_and_sees_through_a_split():
    rows = [_row(1, fy, shares=100.0 if fy < 2023 else 200.0) for fy in range(2016, 2025)]
    splits = pd.DataFrame({"ticker": ["T1"], "date": [pd.Timestamp("2023-06-01")], "ratio": [2.0]})
    fund, px = _world(rows, splits)
    row = quality.quality_snapshot(fund, px, ASOF).loc[1]
    trend = quality.annual_trend(stock.annual_fundamentals(fund, 1), px, "T1")
    assert len(trend) == quality.TREND_YEARS
    assert trend["share_growth"].tolist() == pytest.approx([0.0] * 5)
    assert trend["shareholder_yield"].tolist() == pytest.approx([60 / 4000] * 5)
    flat = quality.check_table(row, trend.median(), trend, "Cash and dilution").set_index("metric")
    assert set(flat.loc["Share count, 1-year change", "trend"]) == {0.0}
    for key in trend.columns:
        assert trend[key].iloc[-1] == pytest.approx(row[key]), key


def test_trend_without_prices_or_enough_history():
    fund, px = _world([_row(1, 2024)])
    trend = quality.annual_trend(stock.annual_fundamentals(fund, 1), px, None)
    assert len(trend) == 1 and np.isnan(trend["shareholder_yield"].iloc[0])
    assert quality.annual_trend(fund.iloc[:0], px, "T1").empty


# --- cautions ----------------------------------------------------------------


def test_cautions_explain_blanks_and_understatement():
    base = dict(is_financial=False, ebit=1.0, dep_amort=1.0, total_debt=1.0, cash=0.5, net_debt_ebitda=0.5,
                total_debt_partial=False, dividend_yield=0.02, shareholder_yield=0.03,
                market_cap=100.0, dividends_paid=-2.0,
                interest_expense=1.0, interest_coverage=1.0, interest_source="expense")

    def says(**kw):
        return " ".join(quality.cautions(pd.Series({**base, **kw}, dtype=object)))

    assert says() == ""
    assert "understated" in says(dividends_paid=np.nan)  # even though buybacks alone yield more
    assert "couldn't be identified" in says(net_debt_ebitda=np.nan, total_debt=np.nan)
    assert "isn't positive" in says(net_debt_ebitda=np.nan)
    assert "clean bill" in says(interest_coverage=np.nan, interest_expense=np.nan, interest_source="missing")
    assert "cash interest paid" in says(interest_source="paid")
    old = pd.Series({k: v for k, v in base.items() if k != "interest_expense"}, dtype=object)
    assert "build-fundamentals" in " ".join(quality.cautions(old))
    assert "too low" in says(total_debt_partial=True)
    assert "too high" in says(cash=np.nan)
    assert "no usable operating income" in says(ebit=np.nan, net_debt_ebitda=np.nan)
