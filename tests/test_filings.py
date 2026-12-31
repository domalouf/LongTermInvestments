"""Rebuilding a filing's statements from sub/pre/num (lti.filings)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lti import filings

ADSH = "0000000001-26-000001"
PERIOD = 20260331  # a Q3 10-Q: three and nine months, this year and last


def _pre(rows):
    """rows: (report, line, stmt, tag, plabel, negating[, inpth])"""
    out = []
    for r in rows:
        report, line, stmt, tag, plabel, neg, *rest = r
        out.append(dict(adsh=ADSH, report=report, line=line, stmt=stmt, inpth=rest[0] if rest else 0,
                        tag=tag, plabel=plabel, negating=neg))
    return pd.DataFrame(out)


def _num(rows):
    """rows: (tag, ddate, qtrs, value[, uom[, segments]])"""
    out = []
    for r in rows:
        tag, ddate, qtrs, value, *rest = r
        out.append(dict(adsh=ADSH, tag=tag, ddate=ddate, qtrs=qtrs, value=value,
                        uom=rest[0] if rest else "USD", segments=rest[1] if len(rest) > 1 else None,
                        coreg=None))
    return pd.DataFrame(out)


def _by_title(stmts):
    return {s.title: s for s in stmts}


def test_income_statement_as_filed():
    pre = _pre([
        (2, 1, "IS", "Revenues", "Revenue", 0),
        (2, 2, "IS", "CostOfRevenue", "Cost of revenue", 0),
        (2, 3, "IS", "GainLoss", "Losses (gains)", 1),
        (2, 4, "IS", "NetIncomeLoss", "Net income", 0),
        (2, 6, "IS", "EarningsPerShareDiluted", "Diluted", 0),  # line 5 was a heading
    ])
    num = []
    for ddate, scale in ((20260331, 1.0), (20250331, 0.8)):
        for qtrs, mult in ((1, 1), (3, 3)):
            k = scale * mult
            num += [("Revenues", ddate, qtrs, 100e6 * k), ("CostOfRevenue", ddate, qtrs, 40e6 * k),
                    ("GainLoss", ddate, qtrs, 5e6 * k), ("NetIncomeLoss", ddate, qtrs, 30e6 * k),
                    ("EarningsPerShareDiluted", ddate, qtrs, 1.5 * k, "USD/shares")]
    # a dimensional figure and a co-registrant's must not leak into the totals
    num += [("Revenues", 20260331, 1, 1.0, "USD", "Segment=Cloud;")]
    df = _num(num)
    df.loc[len(df)] = dict(adsh=ADSH, tag="Revenues", ddate=20260331, qtrs=1, value=2.0, uom="USD",
                           segments=None, coreg="Sub Inc")

    (s,) = filings.build_statements(pre, df, period=PERIOD)
    assert s.title == "Income statement"
    assert s.columns == [
        "3 months ended Mar 31, 2026", "3 months ended Mar 31, 2025",
        "9 months ended Mar 31, 2026", "9 months ended Mar 31, 2025",
    ]
    lines = s.lines.set_index("label")
    assert lines.loc["Revenue", "3 months ended Mar 31, 2026"] == 100e6
    assert lines.loc["Revenue", "9 months ended Mar 31, 2025"] == pytest.approx(100e6 * 0.8 * 3)
    # a negating label shows the value with its sign flipped
    assert lines.loc["Losses (gains)", "3 months ended Mar 31, 2026"] == -5e6
    assert lines.loc["Diluted", "per_share"] and not lines.loc["Revenue", "per_share"]
    assert lines["gap_before"].tolist() == [False, False, False, False, True]


def test_cash_flow_opening_and_closing_cash():
    cash = "CashAndEquivalents"
    pre = _pre([
        (6, 1, "CF", "NetCashFromOperations", "Net cash from operations", 0),
        (6, 2, "CF", cash, "Cash, beginning of period", 0),
        (6, 3, "CF", cash, "Cash, end of period", 0),
    ])
    num = _num([
        ("NetCashFromOperations", 20260331, 3, 90.0), ("NetCashFromOperations", 20250331, 3, 80.0),
        (cash, 20250630, 0, 10.0), (cash, 20260331, 0, 25.0),  # this year: Jun 30 → Mar 31
        (cash, 20240630, 0, 7.0), (cash, 20250331, 0, 12.0),  # last year
    ])
    (s,) = filings.build_statements(pre, num, period=PERIOD)
    assert s.columns == ["9 months ended Mar 31, 2026", "9 months ended Mar 31, 2025"]
    assert s.lines[s.columns[0]].tolist() == [90.0, 10.0, 25.0]
    assert s.lines[s.columns[1]].tolist() == [80.0, 7.0, 12.0]


@pytest.mark.parametrize("label", ["Balance, beginning of period", "Balance, end of period", "Balance"])
def test_one_label_for_both_balances(label):
    pre = _pre([(6, 1, "EQ", "Equity", label, 0), (6, 2, "EQ", "NetIncomeLoss", "Net income", 0),
                (6, 3, "EQ", "Equity", label, 0)])
    num = _num([("Equity", 20251231, 0, 10.0), ("NetIncomeLoss", PERIOD, 1, 5.0), ("Equity", PERIOD, 0, 15.0)])
    (s,) = filings.build_statements(pre, num, period=PERIOD)
    assert s.lines[s.columns[0]].tolist() == [10.0, 5.0, 15.0]


def test_stray_and_off_period_columns_are_dropped():
    pre = _pre([(2, i, "IS", f"T{i}", f"Line {i}", 0) for i in range(1, 6)]
               + [(4, 1, "BS", "Assets", "Total assets", 0), (4, 2, "BS", "Cash", "Cash", 0)])
    num = [(f"T{i}", d, 1, float(i)) for i in range(1, 6) for d in (20260331, 20250331)]
    num += [("T1", 20251231, 1, 9.0)]  # one line's figure for last quarter: off-period
    num += [("T2", 20260331, 2, 9.0)]  # a six-month figure no other line has: too sparse
    num += [("Assets", 20260331, 0, 100.0), ("Cash", 20260331, 0, 10.0),
            ("Assets", 20250630, 0, 90.0), ("Cash", 20250630, 0, 9.0)]
    stmts = _by_title(filings.build_statements(pre, _num(num), period=PERIOD))
    assert stmts["Income statement"].columns == ["3 months ended Mar 31, 2026", "3 months ended Mar 31, 2025"]
    # a balance sheet's comparative is the last fiscal year-end, never filtered by period
    assert stmts["Balance sheet"].columns == ["Mar 31, 2026", "Jun 30, 2025"]


def test_equity_statement_by_component():
    pre = _pre([
        (7, 1, "EQ", "StockholdersEquity", "Balance, beginning of period", 0),
        (7, 2, "EQ", "NetIncomeLoss", "Net income", 0),
        (7, 3, "EQ", "StockRepurchased", "Common stock repurchased", 1),
        (7, 4, "EQ", "StockholdersEquity", "Balance, end of period", 0),
    ])
    paid, kept = "EquityComponents=AdditionalPaidInCapital;", "EquityComponents=RetainedEarnings;"
    num = _num([
        ("StockholdersEquity", 20251231, 0, 500.0), ("StockholdersEquity", 20260331, 0, 520.0),
        ("NetIncomeLoss", 20260331, 1, 30.0),
        ("StockholdersEquity", 20251231, 0, 200.0, "USD", paid),
        ("StockholdersEquity", 20251231, 0, 300.0, "USD", kept),
        ("StockholdersEquity", 20260331, 0, 196.0, "USD", paid),
        ("StockholdersEquity", 20260331, 0, 324.0, "USD", kept),
        ("NetIncomeLoss", 20260331, 1, 30.0, "USD", kept),
        # repurchases are tagged per component only — never in total
        ("StockRepurchased", 20260331, 1, 4.0, "USD", paid),
        ("StockRepurchased", 20260331, 1, 6.0, "USD", kept),
    ])
    (s,) = filings.build_statements(pre, num, period=PERIOD)
    col = "3 months ended Mar 31, 2026"
    assert s.columns == [col]
    assert s.lines[col].tolist()[:2] == [500.0, 30.0] and np.isnan(s.lines[col].iloc[2])
    block = s.components[col]
    assert list(block.columns) == ["Additional paid in capital", "Retained earnings", "Total"]
    assert block["Additional paid in capital"].tolist()[0] == 200.0
    assert block["Retained earnings"].tolist() == [300.0, 30.0, -6.0, 324.0]


def test_component_label():
    assert filings.component_label("EquityComponents=RetainedEarnings;") == "Retained earnings"
    assert filings.component_label("EquityComponents=AOCIAttributableToParent;") == "AOCI attributable to parent"


@pytest.mark.parametrize("values, scale", [
    ([82_886e6, 26_828e6, -623e6], "Millions"),
    ([1_234e3, 5_000e3], "Thousands"),
    ([1_234.56, 7.0], "Exact"),
    ([5e6] * 19 + [1.25], "Millions"),  # one stray exact figure doesn't decide it
    ([], "Exact"),
])
def test_detect_scale(values, scale):
    assert filings.detect_scale(values) == scale


def test_format_value():
    assert filings.format_value(82_886e6, 1e6) == "82,886"
    assert filings.format_value(-623e6, 1e6) == "(623)"
    assert filings.format_value(1_234e6, 1e9, decimals=1) == "1.2"
    assert filings.format_value(4.27, per_share=True) == "4.27"
    assert filings.format_value(-0.5, per_share=True) == "(0.50)"
    assert filings.format_value(np.nan, 1e6) == ""
    # finer than a cent stays as filed
    assert filings.format_value(0.0001, per_share=True) == "0.0001"
    assert filings.format_value(0.205, per_share=True) == "0.205"
    assert filings.format_value(1234.5, per_share=True) == "1,234.50"


def test_annual_filing_drops_the_quarterly_note_but_keeps_a_stub():
    pre = _pre([(2, i, "IS", f"T{i}", f"Line {i}", 0) for i in (1, 2)])
    num = _num([(f"T{i}", d, q, 1.0) for i in (1, 2)
                for d, q in ((20251231, 4), (20251231, 1), (20241231, 2))])
    (s,) = filings.build_statements(pre, num, period=20251231, annual=True)
    assert s.periods == [(20241231, 2), (20251231, 4)]
    (s,) = filings.build_statements(pre, num, period=20251231)
    assert (20251231, 1) in s.periods
    # the full year tagged only for a subsidiary: a lone quarter mustn't pose as the statement
    num.loc[num["qtrs"] == 4, "coreg"] = "Sub Inc"
    (s,) = filings.build_statements(pre, num, period=20251231, annual=True)
    assert s.periods == [(20241231, 2)]


def test_balance_sheet_keeps_the_filing_date_however_sparse():
    pre = _pre([(2, i, "BS", f"T{i}", f"Line {i}", 0) for i in range(1, 11)])
    num = _num([(f"T{i}", 20251231, 0, 1.0) for i in range(1, 11)] + [("T1", PERIOD, 0, 2.0)])
    (s,) = filings.build_statements(pre, num, period=PERIOD)
    assert s.columns == ["Mar 31, 2026", "Dec 31, 2025"]


def test_units_other_than_dollars():
    pre = _pre([(2, 1, "IS", "Revenues", "Revenue", 0), (2, 2, "IS", "Cost", "Cost", 0),
                (2, 3, "IS", "TaxRate", "Tax rate", 0)])
    num = _num([("Revenues", PERIOD, 1, 5e6, "HKD"), ("Cost", PERIOD, 1, 3e6, "HKD"),
                ("Revenues", PERIOD, 1, 1e6, "USD", "Segment=US;"),  # doesn't displace the total
                ("TaxRate", PERIOD, 1, 0.21, "pure")])
    stmts = filings.build_statements(pre, num, period=PERIOD)
    lines = stmts[0].lines
    assert lines[stmts[0].columns[0]].tolist() == [5e6, 3e6, 0.21]
    assert lines["plain"].tolist() == [False, False, True]
    assert filings.currency(stmts) == "HKD" and filings.money_scale(stmts) == "Millions"


def test_components_with_one_member_name_stay_apart():
    assert filings._component_labels(["ClassOfStock=CommonStock;", "EquityComponents=CommonStock;"]) == {
        "ClassOfStock=CommonStock;": "Common stock (class of stock)",
        "EquityComponents=CommonStock;": "Common stock",
    }


def test_filing_index(tmp_path):
    cols = dict(adsh=str, cik=int, name=str, form=str, period=int, fy=float, fp=str, filed=int)

    def write(q, rows):
        d = tmp_path / q
        d.mkdir()
        pd.DataFrame(rows, columns=list(cols)).astype(cols).to_parquet(d / "sub.txt.parquet")

    write("2025q4.zip", [
        ("a-1", 42, "CO", "10-Q", 20250930, 2025, "Q3", 20251101),
        ("a-2", 42, "CO", "8-K", 20251015, np.nan, "", 20251015),
        ("b-1", 7, "OTHER", "10-Q", 20250930, 2025, "Q3", 20251101),
    ])
    write("2026q1.zip", [
        ("a-3", 42, "CO", "10-K", 20251231, 2025, "FY", 20260215),
        ("a-1", 42, "CO", "10-Q", 20250930, 2025, "Q3", 20251101),  # listed again
    ])
    idx = filings.filing_index(42, root=tmp_path)
    assert idx["adsh"].tolist() == ["a-3", "a-1"]
    assert idx.loc[idx["adsh"] == "a-1", "q"].item() == "2026q1.zip"
    assert filings.describe(idx.iloc[0]) == "10-K · FY2025 · period Dec 31, 2025 · filed Feb 15, 2026"
    assert filings.describe(idx.iloc[1]) == "10-Q · Q3 FY2025 · period Sep 30, 2025 · filed Nov 1, 2025"
    assert filings.filing_index(99, root=tmp_path).empty


def test_edgar_url():
    assert filings.edgar_url(789019, "0001193125-26-191507") == (
        "https://www.sec.gov/Archives/edgar/data/789019/000119312526191507/0001193125-26-191507-index.htm"
    )
