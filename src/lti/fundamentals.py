"""Build the flat ``fundamentals`` table that every downstream module consumes.

One row per company-filing (one 10-K). Every filing is kept, including
restatements / 10-K/A — point-in-time filtering happens later in :mod:`lti.pit`,
so duplicate ``(cik, period_end)`` rows are expected and intentional.

The 10-Qs go in a companion table, ``quarterly.parquet``: a trailing-twelve-month
row per usable 10-Q (:mod:`lti.quarterly`), shaped like an annual row, which
:func:`load_fundamentals` appends so a snapshot sees the latest quarter.
"""

from __future__ import annotations

import gc
import logging

import lti.config as config
from lti import rawtags, sec_update, sectors, tickers

import pandas as pd

LOGGER = logging.getLogger(__name__)

# --- standardized tag -> flat column name -----------------------------------

BS_MAP = {
    "Assets": "assets",
    "AssetsCurrent": "assets_current",
    "Cash": "cash",
    "AssetsNoncurrent": "assets_noncurrent",
    "Liabilities": "liabilities",
    "LiabilitiesCurrent": "liabilities_current",
    "LiabilitiesNoncurrent": "liabilities_noncurrent",
    "Equity": "equity",
    "HolderEquity": "equity_holders",
    "RetainedEarnings": "retained_earnings",
    "AdditionalPaidInCapital": "additional_paid_in_capital",
    "TreasuryStockValue": "treasury_stock",
    "LiabilitiesAndEquity": "liabilities_and_equity",
}

IS_MAP = {
    "Revenues": "revenues",
    "CostOfRevenue": "cost_of_revenue",
    "GrossProfit": "gross_profit",
    "OperatingExpenses": "operating_expenses",
    "OperatingIncomeLoss": "operating_income",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxExpenseBenefit": "pretax_income",
    "AllIncomeTaxExpenseBenefit": "income_tax",
    "IncomeLossFromContinuingOperations": "income_continuing",
    "IncomeLossFromDiscontinuedOperationsNetOfTax": "income_discontinued",
    "ProfitLoss": "profit_loss",
    "NetIncomeLossAttributableToNoncontrollingInterest": "net_income_nci",
    "NetIncomeLoss": "net_income",
    "OutstandingShares": "shares_outstanding",
    "EarningsPerShare": "eps",
}

CF_MAP = {
    "NetCashProvidedByUsedInOperatingActivities": "cfo",
    "NetCashProvidedByUsedInInvestingActivities": "cfi",
    "NetCashProvidedByUsedInFinancingActivities": "cff",
    "DepreciationDepletionAndAmortization": "dep_amort",
    "ShareBasedCompensation": "stock_comp",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
    "PaymentsForRepurchaseOfCommonStock": "buybacks",
    "PaymentsOfDividends": "dividends_paid",
    "ProceedsFromIssuanceOfDebt": "debt_issued",
    "RepaymentsOfDebt": "debt_repaid",
}

_SMOKE_DEFAULT_QUARTERS = [
    f"{y}q{q}.zip" for y in (2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)
    for q in (1, 2, 3, 4)
]

_ID_COLS = ["adsh", "coreg", "report", "ddate", "qtrs"]


# --- loading standardized statement frames ----------------------------------


def _standardized_result_df(path) -> pd.DataFrame:
    from secfsdstools.f_standardize.standardizing import StandardizedBag

    return StandardizedBag.load(str(path)).result_df


def _smoke_standardized_frames(quarters: list[str], forms: tuple[str, ...] = ("10-K",)) -> dict[str, pd.DataFrame]:
    """Standardize a handful of quarters in-memory via ZipCollector (no full pipeline)."""
    from secfsdstools.e_collector.zipcollecting import ZipCollector
    from secfsdstools.f_standardize.bs_standardize import BalanceSheetStandardizer
    from secfsdstools.f_standardize.cf_standardize import CashFlowStandardizer
    from secfsdstools.f_standardize.is_standardize import IncomeStatementStandardizer
    from secfsdstools.u_usecases.bulk_loading import default_postloadfilter

    available = set(sec_update.all_quarter_zip_names())
    use = [q for q in quarters if q in available]
    missing = sorted(set(quarters) - available)
    if missing:
        LOGGER.warning("smoke: %d requested quarters not downloaded yet: %s", len(missing), missing)
    if not use:
        raise RuntimeError("smoke: none of the requested quarters are available; run `lti update` first")

    out: dict[str, pd.DataFrame] = {}
    for stmt, standardizer_cls in (
        ("BS", BalanceSheetStandardizer),
        ("IS", IncomeStatementStandardizer),
        ("CF", CashFlowStandardizer),
    ):
        LOGGER.info("smoke: collecting %s for %d quarters", stmt, len(use))
        raw = ZipCollector.get_zip_by_names(
            names=use,
            forms_filter=list(forms),
            stmt_filter=[stmt],
            post_load_filter=default_postloadfilter,
        ).collect()
        joined = raw.join()
        standardizer = standardizer_cls()
        standardizer.process(joined.pre_num_df)
        out[stmt] = standardizer.get_standardize_bag().result_df.copy()
        del raw, joined, standardizer
        gc.collect()
    return out


# --- per-statement flattening ---------------------------------------------


def _flatten_statement(df: pd.DataFrame, tag_map: dict[str, str], keep_qtrs: set[int], label: str) -> pd.DataFrame:
    """One row per ``adsh``: rename tags, keep only the wanted ``qtrs``, dedupe."""
    present_tags = [t for t in tag_map if t in df.columns]
    cols = _ID_COLS + present_tags
    sub = df.loc[df["qtrs"].isin(keep_qtrs), [c for c in cols if c in df.columns]].copy()

    # main co-registrant only (MainCoregRawFilter already applied, but be defensive)
    if "coreg" in sub.columns:
        sub = sub[sub["coreg"].isin(["", None]) | sub["coreg"].isna()]

    value_cols = present_tags
    sub["_nan_count"] = sub[value_cols].isna().sum(axis=1)
    sub = (
        sub.sort_values(["adsh", "_nan_count"])
        .drop_duplicates("adsh", keep="first")
        .drop(columns=["_nan_count", "coreg", "report", "qtrs"], errors="ignore")
    )
    sub = sub.rename(columns={t: tag_map[t] for t in present_tags})
    sub = sub.rename(columns={"ddate": f"period_end_{label}"})
    return sub.reset_index(drop=True)


def _lag_prior_period(df: pd.DataFrame, lag_cols: dict[str, str]) -> pd.DataFrame:
    """Attach ``lag_cols`` (``src -> dst``) from the company's previous fiscal
    period, as its latest filing for that period reported them."""
    have = {src: dst for src, dst in lag_cols.items() if src in df.columns}
    if not have:
        return df

    latest = (
        df.sort_values(["cik", "period_end", "filed"])
        .drop_duplicates(["cik", "period_end"], keep="last")
        .loc[:, ["cik", "period_end", *have.keys()]]
        .copy()
    )
    latest = latest.sort_values(["cik", "period_end"])
    for src, dst in have.items():
        latest[dst] = latest.groupby("cik")[src].shift(1)
    prev = latest.drop(columns=list(have.keys()))
    return df.merge(prev, on=["cik", "period_end"], how="left")


# ``filed_prev`` records which filing the ``*_prev`` figures came from, so a
# per-share one (``eps_prev``) can be restated from *its* share basis — a split
# between the two 10-Ks would otherwise read as a 50% fall in EPS.
_PRIOR_YEAR_COLS = {
    "revenues": "revenues_prev",
    "net_income": "net_income_prev",
    "eps": "eps_prev",
    "equity": "equity_prev",
    "filed": "filed_prev",
}


def _add_prior_year(df: pd.DataFrame) -> pd.DataFrame:
    return _lag_prior_period(df, _PRIOR_YEAR_COLS)


def add_free_cash_flow(df: pd.DataFrame) -> pd.DataFrame:
    """``free_cash_flow``: operating cash flow, less capex, less stock-based pay.

    Operating cash flow adds stock compensation back as a non-cash expense, but
    it is a real cost: staff paid in shares instead of cash, the bill landing on
    the owners as dilution — or as the buybacks that offset it, which are cash.
    Left in, it flatters exactly the companies that pay most in stock, and every
    model built on free cash flow inherits that: the DCF, ``fcf_yield``,
    ``fcf_margin``, cash conversion.

    ``free_cash_flow_reported`` keeps the textbook ``cfo − |capex|``. A filing
    with no stock-comp line on its cash-flow statement is taken to have none —
    the line is where material stock pay shows — which leaves its free cash flow
    as it was. A stock-comp figure too large by a scale error only pushes a
    company down the cash-yield rankings and out of the DCF, never up them.
    """
    if not {"cfo", "capex"} <= set(df.columns):
        return df
    df["free_cash_flow_reported"] = df["cfo"] - df["capex"].abs()
    sbc = df["stock_comp"].abs().fillna(0.0) if "stock_comp" in df.columns else 0.0
    df["free_cash_flow"] = df["free_cash_flow_reported"] - sbc
    return df


# --- public API ----------------------------------------------------------


def build_fundamentals(smoke: bool = False, quarters: list[str] | None = None) -> "str":
    """Build ``fundamentals.parquet`` (or ``fundamentals.smoke.parquet``).

    Returns the output path as a string.
    """
    paths = config.get_paths()

    if smoke:
        frames = _smoke_standardized_frames(quarters or _SMOKE_DEFAULT_QUARTERS)
        bs_raw, is_raw, cf_raw = frames["BS"], frames["IS"], frames["CF"]
    else:
        LOGGER.info("loading concatenated standardized bags")
        bs_raw = _standardized_result_df(paths.concat_std_bs)
        is_raw = _standardized_result_df(paths.concat_std_is)
        cf_raw = _standardized_result_df(paths.concat_std_cf)

    bs = _flatten_statement(bs_raw, BS_MAP, keep_qtrs={0}, label="bs")
    is_ = _flatten_statement(is_raw, IS_MAP, keep_qtrs={4}, label="is")
    cf = _flatten_statement(cf_raw, CF_MAP, keep_qtrs={4}, label="cf")
    del bs_raw, is_raw, cf_raw
    gc.collect()

    merged = is_.merge(bs, on="adsh", how="outer").merge(cf, on="adsh", how="outer")

    # attach identity from the index
    idx = sec_update.index_dataframe()
    idx = idx.loc[idx["form"] == "10-K", ["adsh", "cik", "name", "form", "filed", "period"]].copy()
    idx = idx.rename(columns={"name": "company"})
    idx = idx.sort_values("filed").drop_duplicates("adsh", keep="last")
    merged = merged.merge(idx, on="adsh", how="inner")

    # canonical period end: prefer IS, then BS, then CF, then the index period
    pe = merged.get("period_end_is")
    for alt in ("period_end_bs", "period_end_cf"):
        if alt in merged.columns:
            pe = pe.fillna(merged[alt]) if pe is not None else merged[alt]
    merged["period_end"] = pd.to_datetime(pe, format="%Y%m%d", errors="coerce")
    merged.loc[merged["period_end"].isna(), "period_end"] = pd.to_datetime(
        merged["period"], format="%Y%m%d", errors="coerce"
    )
    merged["filed"] = pd.to_datetime(merged["filed"], format="%Y%m%d", errors="coerce")
    merged = merged.drop(columns=["period_end_is", "period_end_bs", "period_end_cf", "period"], errors="ignore")

    merged = merged.dropna(subset=["cik", "period_end"])
    merged["cik"] = merged["cik"].astype("int64")
    merged["fiscal_year"] = merged["period_end"].dt.year.astype("int16")
    merged = merged[merged["fiscal_year"] >= config.get_universe_config().start_year]

    # attach ticker (many NaN expected — survivorship hole)
    cik_map = tickers.get_cik_ticker_map()[["cik", "ticker", "tickers_all"]]
    merged = merged.merge(cik_map, on="cik", how="left")

    # industry classification, for the financials / utilities exclusions
    merged = merged.merge(rawtags.build_sic_map(), on="adsh", how="left")
    merged = sectors.add_sector_columns(merged)

    # debt / net fixed assets, which the standardizers don't emit
    raw_bs = rawtags.build_raw_bs_tags().drop(columns=["ddate_raw"], errors="ignore")
    merged = merged.merge(raw_bs, on="adsh", how="left")
    merged = rawtags.add_debt_provenance(merged)

    # EBIT as the filer tagged it, rather than as the standardizer derived it
    merged = merged.merge(rawtags.build_raw_is_tags(), on="adsh", how="left")

    # what the debt costs, for interest coverage
    merged = rawtags.resolve_interest(rawtags.add_interest(merged, rawtags.build_raw_interest()))

    # share counts: many filers footnote the weighted average, which the data
    # sets don't carry, so fill from the balance sheet and cross-check every
    # source — before the prior-year lag, so eps_prev inherits the checks
    merged = merged.merge(rawtags.build_raw_share_tags(), on="adsh", how="left")
    merged = rawtags.reconcile_shares(merged)

    # convenience columns
    merged = add_free_cash_flow(merged)
    if {"total_debt", "cash"} <= set(merged.columns):
        # unknown debt stays unknown — treating it as zero would make leveraged
        # companies look cheap, which is the exact error EV is meant to avoid.
        # Unknown cash is taken as zero, which only ever inflates EV (conservative).
        merged["net_debt"] = merged["total_debt"] - merged["cash"].fillna(0.0)

    merged = _add_prior_year(merged)

    # stable column order
    front = [
        "cik", "ticker", "tickers_all", "company", "adsh", "form",
        "fiscal_year", "period_end", "filed",
    ]
    ordered = front + [c for c in merged.columns if c not in front]
    merged = merged[ordered].sort_values(["cik", "period_end", "filed"]).reset_index(drop=True)

    out_path = paths.fundamentals_parquet
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    LOGGER.info("wrote %d rows -> %s", len(merged), out_path)
    del merged
    gc.collect()
    build_quarterly_table(smoke=smoke, quarters=quarters)
    if not smoke:
        from lti import successors

        successors.build_successors(pd.read_parquet(out_path, columns=["cik", "filed", "period_end", "revenues", "sic"]))
    return str(out_path)


def build_quarterly_table(smoke: bool = False, quarters: list[str] | None = None) -> str:
    """Build ``quarterly.parquet``: a trailing-twelve-month row per usable 10-Q (:mod:`lti.quarterly`).

    Reads the same standardized statements as :func:`build_fundamentals` — the
    pipeline keeps 10-Qs alongside 10-Ks — and the annual table it wrote, so it
    can run on its own (``lti build-quarterly``) without rebuilding that.
    """
    from lti import quarterly

    paths = config.get_paths()
    annual = load_fundamentals(smoke=smoke, quarterly=False, linked=False)  # keyed as filed, like the 10-Qs
    if smoke:
        frames = _smoke_standardized_frames(quarters or _SMOKE_DEFAULT_QUARTERS, forms=("10-K", "10-Q"))
        bs_raw, is_raw, cf_raw = frames["BS"], frames["IS"], frames["CF"]
    else:
        LOGGER.info("loading concatenated standardized bags for the 10-Qs")
        bs_raw = _standardized_result_df(paths.concat_std_bs)
        is_raw = _standardized_result_df(paths.concat_std_is)
        cf_raw = _standardized_result_df(paths.concat_std_cf)
    idx = sec_update.index_dataframe()[["adsh", "cik", "name", "form", "filed", "period"]]
    rows = quarterly.build_quarterly(
        bs_raw, is_raw, cf_raw, idx, annual,
        cik_map=tickers.get_cik_ticker_map(),
        sic_map=rawtags.build_sic_map(),
        raw_bs=rawtags.build_raw_bs_tags(),
        raw_shares=rawtags.build_raw_share_tags(),
        raw_interest=rawtags.build_raw_interest(),
    )
    out_path = paths.quarterly_parquet
    rows.to_parquet(out_path, index=False)
    LOGGER.info("wrote %d trailing-twelve-month 10-Q rows -> %s", len(rows), out_path)
    return str(out_path)


def price_universe(fund: pd.DataFrame) -> list[str]:
    """The tickers ``lti fetch-prices`` caches: every primary ticker with a share
    count — without one there is no market cap, so no screen can use the price."""
    mask = fund["ticker"].notna()
    if "shares_outstanding" in fund.columns:
        mask &= fund["shares_outstanding"].notna()
    return sorted(fund.loc[mask, "ticker"].astype(str).unique().tolist())


def filings_through(fund: pd.DataFrame) -> str | None:
    """The latest filing date in ``fund``, as ``YYYY-MM-DD`` — how current the table is.

    The SEC publishes its data sets a quarter at a time, so this trails today by up
    to four months even on the day of a rebuild.
    """
    filed = pd.to_datetime(fund["filed"], errors="coerce").max() if "filed" in fund.columns else pd.NaT
    return None if pd.isna(filed) else str(filed.date())


def load_fundamentals(smoke: bool | None = None, quarterly: bool = True, linked: bool = True) -> pd.DataFrame:
    """The fundamentals table: a row per 10-K, and — with ``quarterly`` and a built
    ``quarterly.parquet`` — a trailing-twelve-month row per usable 10-Q after them
    (``form == "10-Q"``; :func:`lti.pit.annual` strips them again).

    With ``linked``, a company that re-registered under a new CIK has its earlier
    filings filed under the new one (:mod:`lti.successors`); ``cik_reported`` keeps
    the registrant that filed each row."""
    paths = config.get_paths()
    path = paths.fundamentals_parquet
    qpath = paths.quarterly_parquet
    if smoke is True:
        path, qpath = paths.derived_dir / "fundamentals.smoke.parquet", paths.derived_dir / "quarterly.smoke.parquet"
    elif smoke is False:
        path, qpath = paths.derived_dir / "fundamentals.parquet", paths.derived_dir / "quarterly.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `lti build-fundamentals`")
    df = pd.read_parquet(path)
    if "filed_prev" not in df.columns and "filed" in df.columns:
        # built before the column existed; it derives exactly from what's here
        df = _lag_prior_period(df, {"filed": "filed_prev"})
    if "free_cash_flow_reported" not in df.columns:
        # built before stock-based pay came out of free cash flow; likewise
        df = add_free_cash_flow(df)
    if quarterly and qpath.exists():
        q = pd.read_parquet(qpath)
        if not q.empty:
            df = pd.concat([df, q], ignore_index=True)
    if linked and smoke is not True:
        # a company that re-registered under a new CIK keeps one history (lti.successors)
        from lti import successors

        df = successors.apply_successors(df, successors.load_successors())
    return df


def coverage_report(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-column non-null coverage plus cik / ticker / per-year counts."""
    if df is None:
        df = load_fundamentals()
    n_ttm = int((df["form"] == "10-Q").sum()) if "form" in df.columns else 0
    df = df[df["form"] != "10-Q"] if n_ttm else df

    n = len(df)
    non_null = (df.notna().sum() / n * 100).round(1).rename("pct_non_null")
    report = non_null.to_frame()
    report["n_non_null"] = df.notna().sum()

    summary = pd.DataFrame(
        {
            "metric": ["rows", "distinct_cik", "distinct_cik_with_ticker", "distinct_ticker", "fiscal_year_min", "fiscal_year_max"],
            "value": [
                n,
                df["cik"].nunique(),
                df.loc[df["ticker"].notna(), "cik"].nunique(),
                df["ticker"].nunique(),
                int(df["fiscal_year"].min()),
                int(df["fiscal_year"].max()),
            ],
        }
    )
    print(summary.to_string(index=False))
    print(f"(and {n_ttm:,} trailing-twelve-month rows from 10-Qs — `lti build-quarterly`)")
    print()
    print("rows per fiscal_year:")
    print(df.groupby("fiscal_year").size().to_string())
    print()
    print("column coverage (%):")
    print(report.sort_values("pct_non_null", ascending=False).to_string())
    return report
