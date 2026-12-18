"""모델 A(Chronos-2) 입력·전처리·출력 테스트. 네트워크와 모델 다운로드 없이 가짜 데이터·가짜 파이프라인으로 돈다."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from capstone.models.model_a import chronos2 as c2

REPO_ROOT = Path(__file__).resolve().parents[3]


def _prices(days, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": rng.integers(1_000, 10_000, len(days)).astype(float)}, index=days)


def _panel(n=60, tickers=("AAA", "GOOG"), macro=True):
    days = pd.bdate_range("2024-01-01", periods=n)
    data = {}
    for i, tk in enumerate(tickers):
        d = _prices(days, seed=i)
        if macro:
            d["UST10Y"] = np.linspace(4, 5, n)
            d["OIL"] = np.linspace(70, 80, n) + i
        d["log_volume"] = np.log1p(d["volume"])
        data[tk] = d
    return data


class FakePipeline:
    """Chronos2Pipeline.predict_quantiles 흉내: 마지막 입력값 × (0.9, 1.0, 1.1)을 순서를 섞어 돌려준다."""

    def __init__(self):
        self.items = None

    def predict_quantiles(self, items, prediction_length, quantile_levels):
        self.items = items
        q = []
        for it in items:
            last = float(it["target"][-1])
            arr = np.tile(np.array([1.1, 0.9, 1.0]) * last, (prediction_length, 1))   # 정렬 안 됨
            q.append(arr[None, :, :])                                                  # (변수 1, H, 3)
        return q, None


class FakeResp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


# ----------------------------------------------------------------------------- 데이터
def test_download_start():
    assert c2.download_start("2021-01-01", 378) == str((pd.Timestamp("2021-01-01") - pd.DateOffset(days=664)).date())


def test_build_panel_lags_macro_one_day_and_ffills():
    days = pd.bdate_range("2024-01-01", periods=6)              # 월~월
    px = _prices(days)
    macro_days = days.delete(2)                                 # 1/3 매크로 없음(휴일 흉내)
    macro = pd.DataFrame({"M": np.arange(len(macro_days), dtype=float)}, index=macro_days)
    out = c2.build_panel(px, macro, "2024-12-31")
    # 첫날은 하루 전 매크로가 없어 빠진다
    assert out.index[0] == days[1]
    # t의 매크로 = t−1 값, 1/3 값은 1/2 값으로 채운 뒤 1/4에 붙는다
    m = macro["M"].reindex(macro.index.union(days)).ffill().reindex(days).shift(1)
    assert np.allclose(out["M"].values, m.dropna().values)
    assert out.loc[days[3], "M"] == macro.loc[days[1], "M"]
    assert np.allclose(out["log_volume"], np.log1p(out["volume"]))


def test_build_panel_truncates_after_pred_end_plus_15_days():
    days = pd.bdate_range("2024-01-01", periods=60)
    out = c2.build_panel(_prices(days), None, "2024-01-31")
    assert out.index[-1] <= pd.Timestamp("2024-02-15")
    assert out.index[-1] == days[days <= pd.Timestamp("2024-02-15")][-1]
    assert not out.isna().any().any()


def test_load_prices_drops_intraday_bar_and_falls_back_to_csv(tmp_path):
    days = pd.bdate_range("2024-01-01", periods=5, tz="America/New_York")
    raw = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 10.0, "Dividends": 0.0},
                       index=days)
    now_intraday = pd.Timestamp("2024-01-05 11:00", tz="America/New_York")
    out = c2.load_prices("X", "2024-01-01", now=now_intraday, fetch=lambda t, s: raw)
    assert list(out.columns) == c2.PRICE_COLS
    assert out.index.tz is None and out.index[-1] == pd.Timestamp("2024-01-04")
    after_close = pd.Timestamp("2024-01-05 17:00", tz="America/New_York")
    assert c2.load_prices("X", "2024-01-01", now=after_close, fetch=lambda t, s: raw).index[-1] == pd.Timestamp("2024-01-05")

    raw.tz_localize(None).to_csv(tmp_path / "X.csv")
    out = c2.load_prices("X", "2024-01-01", price_dir=tmp_path, now=after_close, fetch=lambda t, s: pd.DataFrame())
    assert len(out) == 5
    with pytest.raises(RuntimeError):
        c2.load_prices("X", "2024-01-01", now=after_close, fetch=lambda t, s: pd.DataFrame())


def test_load_treasury_computes_spread_and_breakeven():
    nominal = "Date,1 Mo,2 Yr,10 Yr\n01/03/2024,5.5,4.3,4.0\n01/02/2024,5.5,4.4,3.9\n"
    real = "Date,5 YR,10 YR\n01/03/2024,1.9,1.8\n01/02/2024,1.8,1.7\n"
    calls = []

    def fetch(url, headers, timeout):
        calls.append(url)
        return FakeResp(real if "real_yield" in url else nominal)

    out = c2.load_treasury(2024, fetch=fetch, end_year=2024)
    assert len(calls) == 2
    assert list(out.columns) == ["UST10Y", "SPREAD_10Y2Y", "BEI10Y"]
    row = out.loc["2024-01-03"]
    assert row["UST10Y"] == pytest.approx(4.0)
    assert row["SPREAD_10Y2Y"] == pytest.approx(-0.3)
    assert row["BEI10Y"] == pytest.approx(2.2)


def test_load_treasury_reads_local_files(tmp_path):
    (tmp_path / "yield_nominal.csv").write_text("Date,2 Yr,10 Yr\n01/02/2024,4.4,3.9\n")
    (tmp_path / "real_yield.csv").write_text("Date,10 YR\n01/02/2024,1.7\n")
    (tmp_path / "other.csv").write_text("x\n1\n")
    out = c2.load_treasury(2024, treasury_dir=tmp_path, fetch=lambda *a, **k: pytest.fail("네트워크 호출"))
    assert out.loc["2024-01-02", "BEI10Y"] == pytest.approx(2.2)


# ----------------------------------------------------------------------------- 예측
def test_make_origins_respects_period_ctx_and_horizon():
    data = _panel(n=60)
    days = data["AAA"].index
    cfg = c2.Config(tickers=("AAA", "GOOG"), ctx=20, H=3, pred_start=str(days[10].date()), pred_end=str(days[-1].date()))
    o = c2.make_origins(data, cfg)
    pos = [p for tk, p in o.points if tk == "AAA"]
    assert pos[0] == 19 and pos[-1] == 59                      # ctx 부족 시점 제외, 끝 날짜까지
    i = o.points.index(("AAA", 30))
    assert o.tdates[i] == days[33]
    assert o.real_ret[i] == pytest.approx(data["AAA"]["close"].iloc[33] / data["AAA"]["close"].iloc[30] - 1)
    j = o.points.index(("AAA", 58))                            # t+3이 데이터 밖
    assert np.isnan(o.real[j]) and pd.isna(o.tdates[j])


def test_chronos_forecast_uses_only_past_window_and_covariates():
    data = _panel(n=60)
    cfg = c2.Config(tickers=("AAA", "GOOG"), ctx=20, H=3, pred_start="2024-01-01", pred_end="2024-12-31")
    o = c2.make_origins(data, cfg)
    pipe = FakePipeline()
    cov = ["log_volume", "UST10Y", "OIL"]
    q = c2.chronos_forecast(pipe, data, o, cov, cfg)
    k = o.points.index(("GOOG", 40))
    item = pipe.items[k]
    assert np.allclose(item["target"], data["GOOG"]["close"].values[21:41])       # [p−ctx+1, p]
    assert list(item["past_covariates"]) == cov
    assert np.allclose(item["past_covariates"]["OIL"], data["GOOG"]["OIL"].values[21:41])
    assert q.shape == (len(o.points), 3, 3)
    assert (np.diff(q, axis=-1) >= 0).all()                                         # 분위수 정렬


def test_prediction_frame_matches_model_b_format():
    data = _panel(n=60)
    days = data["AAA"].index
    cfg = c2.Config(tickers=("AAA", "GOOG"), ctx=20, H=3, pred_start="2024-01-01", pred_end=str(days[-1].date()))
    out = c2.predict(FakePipeline(), data, ["log_volume", "UST10Y", "OIL"], cfg)
    assert list(out.columns) == c2.OUTPUT_COLS
    assert set(out["ticker"]) == {"AAA", "GOOGL"}                                   # GOOG → GOOGL
    assert out["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert out.equals(out.sort_values(["date", "ticker"]).reset_index(drop=True))
    assert np.allclose(out["pred_ret"], 0.0, atol=1e-6)                                 # float32 입력
    assert np.allclose(out["pred_q10"], -0.1) and np.allclose(out["pred_q90"], 0.1)
    ok = out["real_ret"].notna()
    assert np.allclose(out.loc[ok, "residual"], out.loc[ok, "real_ret"] - out.loc[ok, "pred_ret"])
    last = sorted(out["date"].unique())[-3:]                                        # 마지막 H일은 실제값 없음
    assert out.loc[out["date"].isin(last), ["real_ret", "residual", "target_date"]].isna().all().all()
    assert ok.sum() == len(out) - 3 * 2


def test_saved_inputs_round_trip_gives_same_predictions():
    data = _panel(n=60)
    cfg = c2.Config(tickers=("AAA", "GOOG"), ctx=20, H=3, pred_start="2024-01-01", pred_end="2024-12-31")
    cov = ["log_volume", "UST10Y", "OIL"]
    frame = c2.panel_to_frame(data)
    back, cov_back = c2.frame_to_panel(frame)
    assert set(cov_back) == set(cov) and cov_back[0] == "log_volume"
    for tk in data:
        pd.testing.assert_frame_equal(back[tk], data[tk][back[tk].columns], check_names=False, check_freq=False)
    a = c2.predict(FakePipeline(), data, cov, cfg)
    b = c2.predict(FakePipeline(), back, cov_back, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert c2.frame_to_panel(frame, use_macro=False)[1] == ["log_volume"]


def test_check_coverage():
    data = _panel(n=60)
    days = data["AAA"].index
    ok = c2.Config(ctx=20, H=3, pred_start=str(days[25].date()), pred_end=str(days[50].date()))
    assert c2.check_coverage(data, ok) == []
    with pytest.raises(ValueError, match="끝 날짜"):
        c2.check_coverage(data, c2.Config(ctx=20, pred_start=str(days[25].date()), pred_end="2025-12-31"))
    with pytest.raises(ValueError, match="ctx"):
        c2.check_coverage(data, c2.Config(ctx=40, pred_start=str(days[25].date()), pred_end=str(days[50].date())))
    notes = c2.check_coverage(data, c2.Config(ctx=20, H=3, pred_start=str(days[25].date()), pred_end=str(days[58].date())))
    assert len(notes) == 2


def _load_script():
    spec = importlib.util.spec_from_file_location("run_model_a_chronos2", REPO_ROOT / "scripts" / "run_model_a_chronos2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_inputs_option_rejects_uncovered_period(tmp_path):
    mod = _load_script()
    path = tmp_path / "inputs.parquet"
    c2.panel_to_frame(_panel(n=60)).to_parquet(path, index=False)
    args = mod.parse_args(["--inputs", str(path), "--tickers", "AAA,GOOG", "--ctx", "20",
                           "--start", "2024-02-01", "--end", "2026-09-30"])
    with pytest.raises(ValueError, match="덮지 못한다"):
        mod.prepare_inputs(args, mod.make_config(args))
    args = mod.parse_args(["--inputs", str(path), "--tickers", "AAA,GOOG", "--ctx", "20",
                           "--start", "2024-02-01", "--end", "2024-03-01", "--no-macro"])
    data, cov = mod.prepare_inputs(args, mod.make_config(args))
    assert cov == ["log_volume"] and list(data) == ["AAA", "GOOG"]
    args = mod.parse_args(["--inputs", str(path), "--tickers", "AAA,MSFT"])
    with pytest.raises(ValueError, match="없는 종목"):
        mod.prepare_inputs(args, mod.make_config(args))
