"""모델 B 시간 흐름 실험의 공통 틀: 종목×거래일 텐서, k일 시퀀스, 수작업 시간 특징, walk-forward 평가.

KBS 2021(Abuhmed et al., "Robust hybrid deep learning models for Alzheimer's progression detection")의
하이브리드 BiLSTM 설계를 ε 예측에 옮기기 위한 토대다. 이 모듈은 BiLSTM 없이도 도는 부분만 담는다.

데이터 모양
  - 패널: 거래일 D × 종목 T 격자. 모든 (day, ticker)가 한 번씩 있어야 한다(모델 A CSV 기준).
  - 일별 소스 특징: 소스(뉴스, Reddit)마다 글 수 `cnt`(D,T)와 FinBERT 평균 `fb`(D,T, 점수 없는 칸은 NaN).

시점 정합
  - 날짜 t의 입력은 t 이하의 날짜만 쓴다(시퀀스, 롤링 특징 모두).
  - "평소 대비" 기준(언급량 급증)은 당일을 포함하지 않는다(AGENTS.md 규칙).
  - 모델 A 출력(pred_ret)은 입력에 넣지 않는다. ε = r − Â 라서 기계적으로 IC가 높아진다(AGENTS.md 규칙).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PURGE = 3


@dataclass
class Panel:
    days: np.ndarray        # (D,) 'YYYY-MM-DD'
    tickers: np.ndarray     # (T,)
    eps: np.ndarray         # (D,T) residual = real_ret − pred_ret
    real: np.ndarray        # (D,T)
    pred_a: np.ndarray      # (D,T)
    close: np.ndarray       # (D,T)


def load_panel(model_a_csv, start="2021-01-04", end="2026-09-30") -> Panel:
    a = pd.read_csv(model_a_csv)
    a["day"] = a["date"].astype(str).str[:10]
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    a = a[(a["day"] >= start) & (a["day"] <= end)]
    days, tickers = np.sort(a["day"].unique()), np.sort(a["ticker"].unique())
    if len(a) != len(days) * len(tickers) or a.duplicated(["day", "ticker"]).any():
        raise ValueError("패널이 완전한 거래일×종목 격자가 아니다")
    grid = {c: a.pivot(index="day", columns="ticker", values=c).loc[days, tickers].to_numpy(float)
            for c in ["residual", "real_ret", "pred_ret", "close"]}
    return Panel(days, tickers, grid["residual"], grid["real_ret"], grid["pred_ret"], grid["close"])


def daily_source(articles: pd.DataFrame, panel: Panel) -> dict[str, np.ndarray]:
    """글 단위(ticker, day, sent_score) → 종목·일 글 수와 FinBERT 평균. 패널 밖 글은 버린다."""
    di = {d: i for i, d in enumerate(panel.days)}
    ti = {t: i for i, t in enumerate(panel.tickers)}
    d = articles["day"].astype(str).str[:10].map(di)
    t = articles["ticker"].map(ti)
    ok = d.notna() & t.notna()
    d, t = d[ok].astype(int).to_numpy(), t[ok].astype(int).to_numpy()
    s = articles.loc[ok, "sent_score"].to_numpy(float)
    shape = (len(panel.days), len(panel.tickers))
    cnt, fbsum, fbcnt = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(cnt, (d, t), 1.0)
    has = ~np.isnan(s)
    np.add.at(fbsum, (d[has], t[has]), s[has])
    np.add.at(fbcnt, (d[has], t[has]), 1.0)
    fb = np.where(fbcnt > 0, fbsum / np.maximum(fbcnt, 1), np.nan)
    return {"cnt": cnt, "fb": fb, "fbcnt": fbcnt}


def sources_from_npz(z, panel: Panel, names=("news", "red")) -> tuple[dict, dict]:
    """S1 노트북의 daily_feats npz → (소스별 {cnt, fb, fbcnt} 격자, 소스별 평균 임베딩 (D,T,E) 격자)."""
    di = {d: i for i, d in enumerate(panel.days)}
    ti = {t: i for i, t in enumerate(panel.tickers)}
    r = np.array([di[d] for d in z["day"]])
    c = np.array([ti[t] for t in z["ticker"]])
    shape = (len(panel.days), len(panel.tickers))
    sources, embs = {}, {}
    for s in names:
        g = {}
        for k in ("cnt", "fb", "fbcnt"):
            a = np.zeros(shape)
            a[r, c] = z[f"{s}_{k}"]
            g[k] = a
        g["fb"] = np.where(g["fbcnt"] > 0, g["fb"], np.nan)
        sources[s] = g
        e = np.zeros((*shape, z[f"{s}_emb"].shape[1]), np.float32)
        e[r, c] = z[f"{s}_emb"]
        embs[s] = e
    return sources, embs


def daily_tensor(sources: dict[str, dict[str, np.ndarray]]) -> tuple[np.ndarray, list[str]]:
    """소스별 [글 유무, log(1+글 수), FinBERT 평균(없으면 0), 감성 유무] → (D,T,F)."""
    cols, names = [], []
    for name, s in sources.items():
        cols += [(s["cnt"] > 0).astype(float), np.log1p(s["cnt"]), np.nan_to_num(s["fb"]), (~np.isnan(s["fb"])).astype(float)]
        names += [f"{name}_has", f"{name}_logcnt", f"{name}_fb", f"{name}_fbhas"]
    return np.stack(cols, axis=-1), names


def sequences(x: np.ndarray, k: int) -> np.ndarray:
    """(D,T,F) → (D,T,k,F). 위치 k−1이 당일 t, 위치 0이 t−k+1. 시작 전 날짜는 0으로 채운다."""
    d = x.shape[0]
    pad = np.concatenate([np.zeros((k - 1, *x.shape[1:])), x], axis=0)
    idx = np.arange(d)[:, None] + np.arange(k)[None, :]
    return np.moveaxis(pad[idx], 1, 2)


def _past_mean(v: np.ndarray, w: int, include_today: bool) -> np.ndarray:
    """시간축(0) 롤링 평균. include_today=False면 t−w..t−1. 창이 비면 NaN."""
    c = np.concatenate([np.zeros((1, *v.shape[1:])), np.cumsum(v, axis=0)], axis=0)
    d = v.shape[0]
    end = np.arange(d) + (1 if include_today else 0)
    start = np.maximum(end - w, 0)
    n = (end - start).reshape(-1, *([1] * (v.ndim - 1))).astype(float)
    out = (c[end] - c[start]) / np.where(n > 0, n, np.nan)
    return out


def handcrafted(sources: dict[str, dict[str, np.ndarray]], windows=(1, 3, 5, 10), surge_base=20) -> tuple[np.ndarray, list[str]]:
    """수작업 시간 특징 (D,T,G): 최근 w일 글 수 가중 감성, 언급량 급증, 감성 변화. 모두 t 이하 정보만 쓴다."""
    cols, names = [], []
    for name, s in sources.items():
        fbw = np.nan_to_num(s["fb"]) * s["fbcnt"]
        logc = np.log1p(s["cnt"])
        for w in windows:
            num, den = _past_mean(fbw, w, True), _past_mean(s["fbcnt"], w, True)
            v = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            cols += [np.nan_to_num(v), (~np.isnan(v)).astype(float)]
            names += [f"{name}_fb{w}", f"{name}_fb{w}_has"]
        base = _past_mean(logc, surge_base, False)            # 당일 제외 기준
        cols += [np.nan_to_num(logc - base)]
        names += [f"{name}_surge{surge_base}"]
        num, den = _past_mean(fbw, 5, False), _past_mean(s["fbcnt"], 5, False)
        prev = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        chg = np.nan_to_num(s["fb"]) - np.nan_to_num(prev)
        cols += [np.where(np.isnan(s["fb"]) | np.isnan(prev), 0.0, chg)]
        names += [f"{name}_fbchg5"]
    return np.stack(cols, axis=-1), names


# ---------------------------------------------------------------- 평가 틀 (PR #16 experiment.py와 같은 분할)

def walk_forward(n_days: int, n_folds=5, first_test_frac=0.4, purge=PURGE) -> list[tuple[np.ndarray, np.ndarray]]:
    start = int(n_days * first_test_frac)
    edges = np.linspace(start, n_days, n_folds + 1).astype(int)
    return [(np.arange(0, max(lo - purge, 0)), np.arange(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]


def inner_split(train_days: np.ndarray, frac=0.8, purge=PURGE) -> tuple[np.ndarray, np.ndarray]:
    """학습 구간 안의 시간순 분할: 앞 frac은 적합, purge 뒤 나머지는 검증."""
    cut = int(len(train_days) * frac)
    return train_days[:cut], train_days[cut + purge:]


def _rankcorr(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def daily_ic(pred: np.ndarray, target: np.ndarray, day_ids) -> np.ndarray:
    return np.array([_rankcorr(pred[d], target[d]) for d in day_ids])


def ic_summary(ic: np.ndarray, horizon=3) -> tuple[float, float]:
    ic = ic[~np.isnan(ic)]
    se = ic.std(ddof=1) / np.sqrt(max(len(ic) / horizon, 1.0))
    return float(ic.mean()), float(ic.mean() / se) if se > 0 else float("nan")


def block_bootstrap(x: np.ndarray, block=5, n=2000, seed=0) -> tuple[float, float, float]:
    """순환 블록 부트스트랩 평균의 95% 구간."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = len(x)
    rng = np.random.default_rng(seed)
    st = rng.integers(0, m, (n, int(np.ceil(m / block))))
    idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    mu = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))


def evaluate(panel: Panel, eps_hat: np.ndarray, folds) -> dict:
    """ε̂(D,T, 테스트 날짜만 값)을 평가: ε IC, 최종 r̂=A+ε̂ IC, A 단독 대비 ΔIC(블록 부트스트랩), 상수 기준선 대비 R²."""
    test = np.concatenate([te for _, te in folds])
    ic_e = daily_ic(eps_hat, panel.eps, test)
    ic_f = daily_ic(panel.pred_a + eps_hat, panel.real, test)
    ic_a = daily_ic(panel.pred_a, panel.real, test)
    const = np.full_like(panel.eps, np.nan)
    for tr, te in folds:
        const[te] = panel.eps[tr].mean()
    y, c, e = panel.eps[test], const[test], eps_hat[test]
    e_ic, e_t = ic_summary(ic_e)
    f_ic, f_t = ic_summary(ic_f)
    d, lo, hi = block_bootstrap(ic_f - ic_a)
    return {"ic_eps": e_ic, "t_eps": e_t, "ic_final": f_ic, "t_final": f_t, "d_ic": d, "d_lo": lo, "d_hi": hi,
            "r2_vs_const": float(1 - ((y - e) ** 2).sum() / ((y - c) ** 2).sum()), "n_test_days": int(len(test))}


# ---------------------------------------------------------------- 표 모델 (대조군): 학습 구간 안에서만 하이퍼파라미터 선택

def _rows(z: np.ndarray, days: np.ndarray) -> np.ndarray:
    return z[days].reshape(len(days) * z.shape[1], -1)


def tabular_method(kind: str, seed=0):
    """kind ∈ {ridge, xgb, mlp, rf, dt}. 반환 f(z, eps, train_days, test_days) → (len(test_days),T) 예측.
    하이퍼파라미터는 학습 구간 마지막 20%(purge 3일)의 날짜별 IC 평균으로 고르고, 학습 구간 전체로 다시 적합한다."""
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor

    grids = {
        "ridge": [{"alpha": a} for a in (1e0, 1e1, 1e2, 1e3, 1e4)],
        "xgb": [{"n_estimators": n, "max_depth": 2} for n in (100, 300)],
        "mlp": [{"alpha": a} for a in (1e-1, 1e0, 1e1)],
        "rf": [{"max_depth": dpt} for dpt in (2, 4)],          # 논문 DFBL 최적 RF: max_depth=2, 100그루
        "dt": [{"max_depth": dpt} for dpt in (2, 3)],          # 해석 가능한 2단계(MRBL)
    }

    def make(p):
        if kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
        if kind == "rf":
            return RandomForestRegressor(n_estimators=100, max_depth=p["max_depth"], min_samples_leaf=50,
                                         random_state=seed, n_jobs=8)
        if kind == "dt":
            return DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=100, random_state=seed)
        if kind == "xgb":
            return XGBRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=0.03, subsample=0.7,
                                colsample_bytree=0.8, min_child_weight=50, reg_lambda=10.0, random_state=seed, n_jobs=8)
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=p["alpha"], max_iter=200,
                                                            early_stopping=True, validation_fraction=0.15,
                                                            n_iter_no_change=10, random_state=seed))

    def f(z, eps, train_days, test_days):
        fit_d, val_d = inner_split(train_days)
        t = z.shape[1]
        best = None
        for p in grids[kind]:
            m = make(p).fit(_rows(z, fit_d), eps[fit_d].ravel())
            pv = m.predict(_rows(z, val_d)).reshape(len(val_d), t)
            score = np.nanmean(daily_ic(pv, eps[val_d], range(len(val_d)))) if len(val_d) else -np.inf
            if best is None or score > best[0]:
                best = (score, p)
        m = make(best[1]).fit(_rows(z, train_days), eps[train_days].ravel())
        return m.predict(_rows(z, test_days)).reshape(len(test_days), t)

    return f


def run_method(panel: Panel, z: np.ndarray, method, folds) -> np.ndarray:
    eps_hat = np.full_like(panel.eps, np.nan)
    for tr, te in folds:
        eps_hat[te] = method(z, panel.eps, tr, te)
    return eps_hat
