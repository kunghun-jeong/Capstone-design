"""모델 A: Chronos-2로 종목별 t+H 종가를 예측해 모델 B 입력 파일(modelA_full.csv)의 표를 만든다.

`notebooks/modelA_chronos2_vs_timesfm3.ipynb`의 메인 모델(Chronos-2 | price+volume+macro)을 옮겼다.
노트북의 입력·전처리·예측 계산은 바꾸지 않았다. 평가와 비교 모델은 노트북에 남겼다
(TimesFM-3.0은 이 노트북, Chronos-2 가격만·TimesFM-2.5·Kronos는 notebooks/modelA_predict.ipynb).

입력
  - 종가(타깃): yfinance `history(auto_adjust=True)`. 장중에 받으면 아직 끝나지 않은 당일 봉은 뺀다.
  - 과거 공변량: log(1+거래량) + 매크로 6개(받기에 실패한 매크로는 경고하고 뺀다)
    · 미 재무부 금리: 10년물(UST10Y), 10년−2년 금리차(SPREAD_10Y2Y), 기대인플레이션 = 명목 − 실질 10년(BEI10Y)
    · QQQ 20일 실현변동성(MKT_RV20), 유가 USO(OIL), 달러 UUP(USD)
    · 매크로는 휴일을 앞값으로 채운 뒤 **하루 늦춰** 붙인다(t의 매크로 = t−1 값).
  - 입력 창: 시점 p의 과거 ctx 거래일 [p−ctx+1, p]. 미래 값은 넣지 않는다.

출력 표 (지금 모델 B가 쓰는 modelA_full.csv와 같은 9개 열, 같은 순서)
  date, ticker, target_date, close, real_ret, pred_ret, pred_q10, pred_q90, residual
  - pred_* = 분위수 종가 / 당일 종가 − 1, residual = real_ret − pred_ret
  - 티커: 구글은 yfinance에서 **GOOG**로 받고 출력에서만 **GOOGL**로 적는다. 뉴스·Reddit 데이터가 GOOGL
    기준이기 때문이다(configs/news_preprocessing.yaml, reddit_preprocessing.yaml). 따라서 출력의 GOOGL 행
    가격은 GOOG 종가다(모델 A 리포트의 한계와 같음).

이 모듈은 파일을 쓰지 않는다. 실행·저장은 scripts/run_model_a_chronos2.py.
"""
from __future__ import annotations

import io
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

TICKERS = ("NVDA", "AMD", "MU", "TSM", "AVGO", "MRVL",   # 반도체
           "MSFT", "GOOG", "AMZN", "META")               # 하이퍼스케일러
OUTPUT_TICKER_NAMES = {"GOOG": "GOOGL"}                  # 출력 파일에서만 바꾼다
PRICE_COLS = ["open", "high", "low", "close", "volume"]
OUTPUT_COLS = ["date", "ticker", "target_date", "close", "real_ret", "pred_ret", "pred_q10", "pred_q90", "residual"]
UA = {"User-Agent": "Mozilla/5.0"}


@dataclass
class Config:
    tickers: tuple[str, ...] = TICKERS
    H: int = 3                          # t+H 거래일 예측
    ctx: int = 378                      # 과거 입력 길이
    pred_start: str = "2021-01-01"      # 예측 시작일 (노트북과 같음)
    pred_end: str = "2026-09-30"        # 예측 종료일 (지금 modelA_full.csv의 끝)
    use_macro: bool = True
    mkt_ticker: str = "QQQ"             # 시장 변동성
    oil_ticker: str = "USO"             # 유가 (원유 ETF)
    usd_ticker: str = "UUP"             # 달러 (달러 인덱스 ETF)
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    model_id: str = "amazon/chronos-2"
    device: str = "auto"                # auto = GPU가 있으면 cuda
    ticker_names: dict[str, str] = field(default_factory=lambda: dict(OUTPUT_TICKER_NAMES))


# ----------------------------------------------------------------------------- 데이터
def download_start(pred_start: str, ctx: int) -> str:
    """다운로드 시작일 = 예측 시작일 − (ctx·1.6 + 60)일 (ctx 거래일 + 여유분)."""
    return str((pd.Timestamp(pred_start) - pd.DateOffset(days=int(ctx * 1.6) + 60)).date())


def _yf_history(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf
    return yf.Ticker(ticker).history(start=start, auto_adjust=True)


def load_prices(ticker: str, start: str, price_dir: str | Path | None = None, now: pd.Timestamp | None = None,
                fetch: Callable[[str, str], pd.DataFrame] | None = None) -> pd.DataFrame:
    """수정주가 OHLCV(소문자 열, 날짜 인덱스). yfinance가 실패하면 price_dir/{ticker}.csv를 읽는다."""
    try:
        df = (fetch or _yf_history)(ticker, start)
    except Exception as e:
        print(f"{ticker} yfinance 오류:", e)
        df = pd.DataFrame()
    if df.empty:
        if price_dir is None:
            raise RuntimeError(f"{ticker}: yfinance 실패, --price-dir로 {ticker}.csv 위치를 주면 그 파일을 쓴다")
        print(f"{ticker}: yfinance 실패 → {ticker}.csv 사용")
        df = pd.read_csv(Path(price_dir) / f"{ticker}.csv", index_col=0, parse_dates=True)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna()
    df.columns = [c.lower() for c in df.columns]
    now_ny = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    if df.index[-1].date() == now_ny.date() and now_ny.hour < 16:   # 장중 미완성 봉
        df = df.iloc[:-1]
    return df


def read_treasury(src) -> pd.DataFrame:
    """명목 금리표(2 Yr 열 있음)와 실질 금리표(2 Yr 열 없음)를 모두 읽는다. 열: y10, (y2)."""
    df = pd.read_csv(src)
    cols = {c.strip().lower(): c for c in df.columns}
    out = pd.DataFrame(index=pd.to_datetime(df[df.columns[0]]))
    for key, name in [("10 yr", "y10"), ("2 yr", "y2")]:
        if key in cols:
            out[name] = pd.to_numeric(df[cols[key]], errors="coerce").values
    return out


def treasury_url(kind: str, y: int) -> str:
    return ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{y}/all?type={kind}&field_tdr_date_value={y}&page&_format=csv")


def load_treasury(start_year: int, treasury_dir: str | Path | None = None, fetch: Callable | None = None,
                  end_year: int | None = None) -> pd.DataFrame:
    """일별 UST10Y, SPREAD_10Y2Y, BEI10Y(실질 금리표가 있을 때만).

    treasury_dir에 이름에 yield/treasury가 든 CSV가 있으면 그 파일들을 쓰고(노트북의 '업로드 파일'),
    없으면 재무부 사이트에서 연도별로 받는다.
    """
    local = []
    if treasury_dir is not None:
        local = sorted(Path(treasury_dir) / f for f in os.listdir(treasury_dir) if f.lower().endswith(".csv")
                       and ("yield" in f.lower() or "treasury" in f.lower()))
    nominal, real = [], []
    if local:
        print("재무부 금리: 업로드 파일 사용 →", ", ".join(p.name for p in local))
        for f in local:
            t = read_treasury(f)
            (nominal if "y2" in t else real).append(t)
    else:
        if treasury_dir is not None:
            print(f"재무부 금리: {treasury_dir}에 yield/treasury CSV 없음 → 사이트에서 받는다")
        if fetch is None:
            import requests
            fetch = requests.get
        for y in range(int(start_year), (end_year or pd.Timestamp.today().year) + 1):
            for kind, bucket in [("daily_treasury_yield_curve", nominal),
                                 ("daily_treasury_real_yield_curve", real)]:
                r = fetch(treasury_url(kind, y), headers=UA, timeout=30)
                r.raise_for_status()
                bucket.append(read_treasury(io.StringIO(r.text)))
        print(f"재무부 금리: 명목·실질 각 {len(nominal)}개 연도 다운로드")

    def merge(frames):
        d = pd.concat(frames).sort_index()
        return d[~d.index.duplicated(keep="last")]

    n = merge(nominal)
    out = pd.DataFrame({"UST10Y": n["y10"], "SPREAD_10Y2Y": n["y10"] - n["y2"]})
    if real:
        r10 = merge(real)["y10"].reindex(out.index.union(merge(real).index))
        out = out.reindex(r10.index)
        out["BEI10Y"] = out["UST10Y"] - r10        # 기대인플레이션 = 명목 − 실질
    return out


def load_market_vol(ticker: str, start: str, **kw) -> pd.DataFrame:
    c = load_prices(ticker, start, **kw)["close"]
    rv = np.log(c).diff().rolling(20).std() * np.sqrt(252) * 100
    return rv.rename("MKT_RV20").to_frame()


def load_etf(ticker: str, name: str, start: str, **kw) -> pd.DataFrame:
    return load_prices(ticker, start, **kw)["close"].rename(name).to_frame()


def load_macro(cfg: Config, start: str, treasury_dir=None, price_dir=None, fetch_treasury=None,
               fetch_prices=None) -> tuple[pd.DataFrame | None, dict[str, str]]:
    """매크로 원자료(날짜 인덱스)와 사용한 매크로 이름·설명. 실패한 항목은 경고하고 뺀다(노트북과 같음)."""
    macro, parts = {}, []
    if not cfg.use_macro:
        return None, macro
    try:
        t = load_treasury(int(start[:4]), treasury_dir, fetch=fetch_treasury)
        parts.append(t)
        macro.update({"UST10Y": "10년물 금리", "SPREAD_10Y2Y": "10년-2년 금리차"})
        if "BEI10Y" in t:
            macro["BEI10Y"] = "10년 기대인플레이션(명목−실질)"
        else:
            print("재무부 실질금리 없음 → 물가 변수 제외")
    except Exception as e:
        print("재무부 금리 실패 → 제외:", repr(e))
    kw = dict(price_dir=price_dir, fetch=fetch_prices)
    for fn, args, key, desc in [(load_market_vol, (cfg.mkt_ticker, start), "MKT_RV20", f"{cfg.mkt_ticker} 20일 변동성"),
                                (load_etf, (cfg.oil_ticker, "OIL", start), "OIL", f"유가({cfg.oil_ticker})"),
                                (load_etf, (cfg.usd_ticker, "USD", start), "USD", f"달러({cfg.usd_ticker})")]:
        try:
            parts.append(fn(*args, **kw))
            macro[key] = desc
        except Exception as e:
            print(f"{desc} 실패 → 제외:", repr(e))
    return (pd.concat(parts, axis=1) if parts else None), macro


def build_panel(px: pd.DataFrame, macro_raw: pd.DataFrame | None, pred_end: str) -> pd.DataFrame:
    """한 종목의 모델 입력 표. 매크로는 휴일 앞값 채움 → 가격 날짜에 맞춤 → 하루 늦춤(shift 1).

    끝은 pred_end + 15일까지 남긴다(마지막 시점의 t+H 실제값까지). 결측 행은 뺀다.
    """
    px = px.copy()
    if macro_raw is not None:
        m = (macro_raw.reindex(macro_raw.index.union(px.index)).ffill()
                      .reindex(px.index).shift(1))
        px = px.join(m)
    px["log_volume"] = np.log1p(px["volume"])
    return px.loc[: pd.Timestamp(pred_end) + pd.Timedelta(days=15)].dropna()


def load_inputs(cfg: Config, treasury_dir=None, price_dir=None, fetch_treasury=None,
                fetch_prices=None) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """다운로드·전처리 → (종목별 입력 표, 공변량 열 목록)."""
    start = download_start(cfg.pred_start, cfg.ctx)
    macro_raw, macro = load_macro(cfg, start, treasury_dir, price_dir, fetch_treasury, fetch_prices)
    data = {tk: build_panel(load_prices(tk, start, price_dir, fetch=fetch_prices), macro_raw, cfg.pred_end)
            for tk in cfg.tickers}
    return data, ["log_volume"] + list(macro)


def panel_to_frame(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """종목별 입력 표 → 긴 표(ticker, date, 가격, 매크로, log_volume). 입력 파일 저장용."""
    frames = []
    for tk, d in data.items():
        f = d.copy()
        f.index.name = "date"
        frames.append(f.reset_index().assign(ticker=tk))
    df = pd.concat(frames, ignore_index=True)
    return df[["ticker", "date"] + [c for c in df.columns if c not in ("ticker", "date")]]


def frame_to_panel(df: pd.DataFrame, use_macro: bool = True) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """panel_to_frame의 역. 반환: (종목별 입력 표, 공변량 열 목록). 매크로 열은 표의 열에서 다시 읽는다."""
    macro_cols = [c for c in df.columns if c not in ("ticker", "date", *PRICE_COLS, "log_volume")]
    data = {}
    for tk in pd.unique(df["ticker"]):
        d = df[df["ticker"] == tk].drop(columns="ticker").set_index("date").sort_index()
        d.index = pd.DatetimeIndex(pd.to_datetime(d.index))
        data[tk] = d
    return data, ["log_volume"] + (macro_cols if use_macro else [])


def check_coverage(data: dict[str, pd.DataFrame], cfg: Config) -> list[str]:
    """저장된 입력이 요청 기간을 덮는지 확인한다. 못 덮으면 ValueError, 실제값이 빌 시점은 경고 문구로 돌려준다."""
    start, end = pd.Timestamp(cfg.pred_start), pd.Timestamp(cfg.pred_end)
    problems, notes = [], []
    for tk, d in data.items():
        if d.index[-1] < end:
            problems.append(f"{tk}: 입력 마지막 날 {d.index[-1].date()} < 끝 날짜 {end.date()}")
        n_before = int((d.index < start).sum())
        if n_before < cfg.ctx - 1:
            problems.append(f"{tk}: 시작 날짜 앞 과거 {n_before}거래일 < ctx−1 = {cfg.ctx - 1}")
        n_after = int((d.index > end).sum())
        if n_after < cfg.H:
            notes.append(f"{tk}: 끝 날짜 뒤 데이터 {n_after}거래일 < H = {cfg.H} → 마지막 시점들의 real_ret·residual은 비어 있다")
    if problems:
        raise ValueError("저장된 입력이 요청 기간을 덮지 못한다(--inputs 없이 다시 받을 것):\n  " + "\n  ".join(problems))
    return notes


# ----------------------------------------------------------------------------- 예측
@dataclass
class Origins:
    points: list[tuple[str, int]]   # (종목, 입력 표 안의 위치)
    base: np.ndarray                # 시점 종가
    real: np.ndarray                # t+H 종가 (없으면 NaN)
    real_ret: np.ndarray
    dates: pd.DatetimeIndex
    tdates: list


def make_origins(data: dict[str, pd.DataFrame], cfg: Config) -> Origins:
    """예측 시점: 기간 안의 거래일 중 과거가 ctx일 이상 있는 날."""
    points = []
    for tk, d in data.items():
        mask = (d.index >= pd.Timestamp(cfg.pred_start)) & (d.index <= pd.Timestamp(cfg.pred_end))
        pos = np.flatnonzero(mask)
        pos = pos[pos >= cfg.ctx - 1]
        if len(pos) and pos[0] > np.flatnonzero(mask)[0]:
            print(f"주의: {tk}는 과거 데이터가 부족해 일부 시점을 건너뜀")
        points += [(tk, int(p)) for p in pos]
    H = cfg.H
    base = np.array([data[tk]["close"].iloc[p] for tk, p in points])
    real = np.array([data[tk]["close"].iloc[p + H] if p + H < len(data[tk]) else np.nan for tk, p in points])
    dates = pd.DatetimeIndex([data[tk].index[p] for tk, p in points])
    tdates = [data[tk].index[p + H] if p + H < len(data[tk]) else pd.NaT for tk, p in points]
    return Origins(points, base, real, real / base - 1, dates, tdates)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_pipeline(cfg: Config):
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(cfg.model_id, device_map=resolve_device(cfg.device))


def window(d: pd.DataFrame, p: int, col: str, ctx: int) -> np.ndarray:
    """위치 p까지의 과거 ctx개 값 [p−ctx+1, p]."""
    return d[col].values[p - ctx + 1: p + 1].astype(np.float32)


def chronos_forecast(pipeline, data: dict[str, pd.DataFrame], origins: Origins, cov_cols: list[str],
                     cfg: Config) -> np.ndarray:
    """(시점, H, 분위수 수) 분위수 종가. 분위수 축은 정렬해 교차를 없앤다(노트북과 같음)."""
    items = [{"target": window(data[tk], p, "close", cfg.ctx),
              "past_covariates": {c: window(data[tk], p, c, cfg.ctx) for c in cov_cols}}
             for tk, p in origins.points]
    q, _ = pipeline.predict_quantiles(items, prediction_length=cfg.H, quantile_levels=list(cfg.quantiles))
    to_np = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)   # noqa: E731
    return np.sort(np.stack([to_np(x[0]) for x in q]), axis=-1)


def _ymd(ts) -> str | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def prediction_frame(origins: Origins, q: np.ndarray, ticker_names: dict[str, str] | None = None) -> pd.DataFrame:
    """모델 B 입력 표(OUTPUT_COLS). q의 분위수 축은 (q10, q50, q90) 순서로 가정한다(Config 기본값)."""
    names = OUTPUT_TICKER_NAMES if ticker_names is None else ticker_names
    base = origins.base
    out = pd.DataFrame({
        "date": origins.dates, "ticker": [names.get(tk, tk) for tk, _ in origins.points],
        "target_date": [_ymd(t) for t in origins.tdates],
        "close": base, "real_ret": origins.real_ret,
        "pred_ret": q[:, -1, 1] / base - 1,
        "pred_q10": q[:, -1, 0] / base - 1,
        "pred_q90": q[:, -1, 2] / base - 1,
    })
    out["residual"] = out["real_ret"] - out["pred_ret"]
    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[OUTPUT_COLS]


def predict(pipeline, data: dict[str, pd.DataFrame], cov_cols: list[str], cfg: Config) -> pd.DataFrame:
    """입력 표 → 모델 B 입력 표."""
    origins = make_origins(data, cfg)
    if not origins.points:
        raise ValueError("예측할 시점이 없다 — 날짜와 입력 기간을 확인할 것")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        q = chronos_forecast(pipeline, data, origins, cov_cols, cfg)
    return prediction_frame(origins, q, cfg.ticker_names)
