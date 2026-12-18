"""모델 B: FinBERT 감성 피처 11개로 RNN·LSTM·GRU·Prophet이 ε를 예측할 수 있는가.

`notebooks/modelB_finbert_sequence_prophet.ipynb`를 레포 파이프라인으로 옮긴 모듈이다. 실행은
`scripts/run_model_b_finbert_sequence_prophet.py`가 맡고, 이 모듈은 파일을 쓰지 않고 계산 결과(DataFrame)만 돌려준다.

입력 (전처리 파이프라인 산출물)
  - 모델 A 예측 CSV: date, ticker, real_ret, pred_ret, residual (GOOG는 GOOGL로 맞춘다)
  - 뉴스 피처: news_features.parquet (`scripts/score_news_sentiment.py`)
  - Reddit 피처: ticker_day_sentiment.parquet (`scripts/score_reddit_sentiment.py`, 원문 없음. 레포에 올리지 말 것)

피처: `build_features`(experiment.py와 같음) — 뉴스 6개 / Reddit 5개 / 뉴스+Reddit 11개.
  z를 ±5로 자르고 결측은 0(결측 표시 열 추가), log_n_scored = log1p(n_scored). 모든 행을 쓴다(워밍업 제외 없음).
  11개 피처 모두 fold마다 학습 구간 행의 평균·표준편차로 표준화한다(테스트 정보 불사용).

모델
  - 기준선: A 단독(ε̂ = 0), 종목별 학습 구간 평균 ε(진단용), 당일 피처만 쓰는 Ridge·XGBoost·MLP(experiment.make_models 설정).
  - RNN·LSTM·GRU: 같은 종목의 과거 L거래일 피처 시퀀스 → 마지막 hidden → Linear. 1층, AdamW, MSE, 조기종료.
    탐색은 L → hidden → dropout×weight decay → 학습률 순서로 단계마다 검증 IC가 가장 높은 설정을 고른다.
  - Prophet: 종목별 모델, 당일 피처가 외부변수, 계절성 없음. flat(추세 없음)이 주결과, linear는 비교용.

평가 틀: walk-forward 5블록(첫 40%는 학습 전용), 학습은 테스트 시작 3거래일 전까지(purge).
  fold 안 검증 = 학습 구간 마지막 20%(앞 purge 3일). 주지표는 r̂ = pred_ret + ε̂의 날짜별 횡단면 Spearman IC와
  A 단독 대비 ΔIC(5일 블록 부트스트랩 95% 구간).

시점 정합
  - 시퀀스 창은 t 이하 날짜만 쓴다(같은 종목의 t-L+1 … t). 피처는 t 장 마감까지의 정보다.
  - 학습 타깃(t+3까지의 ε)은 검증·테스트 시작의 purge일 전에서 끝난다(assert로 확인).
  - 모델 A 출력(pred_ret)은 입력에 넣지 않는다(AGENTS.md 규칙).
"""
from __future__ import annotations

import copy
import itertools
import json
import logging
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from prophet import Prophet

# ── experiment.py와 같음 ──────────────────────────────────────────────────────────────────────────────
NEWS_FEATS = ["n_articles_z", "n_primary_z", "sent_z", "sent_z_primary"]
REDDIT_FEATS = ["mention_rate_z", "sent_mean_z", "mention_x_sent_z"]
CLIP = 5.0


# experiment.py와 같음
def load_dataset(model_a_csv, news_parquet, reddit_parquet, start="2021-01-04", end="2026-09-30") -> pd.DataFrame:
    a = pd.read_csv(model_a_csv, parse_dates=["date"])
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    a = a.rename(columns={"date": "day"})[["day", "ticker", "real_ret", "pred_ret", "residual"]]
    news = pd.read_parquet(news_parquet)[["ticker", "day", "has_sent", *NEWS_FEATS]]
    red = pd.read_parquet(reddit_parquet)[["ticker", "day", "n_scored", *REDDIT_FEATS]]
    red["day"], news["day"] = pd.to_datetime(red["day"]), pd.to_datetime(news["day"])
    df = a.merge(news, on=["ticker", "day"], how="left", validate="one_to_one")
    df = df.merge(red, on=["ticker", "day"], how="left", validate="one_to_one")
    df = df[df["day"].between(pd.Timestamp(start), pd.Timestamp(end))].reset_index(drop=True)
    if df["n_scored"].isna().any():
        raise ValueError("Reddit 피처가 없는 행이 있다 — 구간을 확인할 것")
    return df.sort_values(["day", "ticker"]).reset_index(drop=True)


# experiment.py와 같음
def build_features(df: pd.DataFrame, sets: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """z 점수를 ±CLIP으로 자르고 결측은 0으로 채운다(+결측 지표). 반환: 피처 표, 피처 집합별 열 이름."""
    out = df[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy()
    for c in NEWS_FEATS + REDDIT_FEATS:
        out[f"{c}_na"] = df[c].isna().astype("float32")
        out[c] = df[c].clip(-CLIP, CLIP).fillna(0.0)
    out["log_n_scored"] = np.log1p(df["n_scored"])
    news = NEWS_FEATS + ["sent_z_na", "sent_z_primary_na"]
    reddit = REDDIT_FEATS + ["log_n_scored", "sent_mean_z_na"]
    return out, {"news": news, "reddit": reddit, "both": news + reddit}


# experiment.py와 같음
def make_models(seed: int = 0) -> dict:
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    return {
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 9))),
        "xgboost": lambda: XGBRegressor(n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.7, colsample_bytree=0.8,
                                        min_child_weight=50, reg_lambda=10.0, random_state=seed, n_jobs=4),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-1, learning_rate_init=1e-3, max_iter=200,
                                                                    early_stopping=True, validation_fraction=0.15,
                                                                    n_iter_no_change=10, random_state=seed)),
    }


# experiment.py와 같음
def daily_ic(frame: pd.DataFrame, pred: str, target: str) -> pd.Series:
    """날짜별 횡단면 Spearman IC."""
    def one(g):
        return g[pred].rank().corr(g[target].rank()) if len(g) > 2 else np.nan
    return frame.groupby("day").apply(one, include_groups=False).dropna()


# experiment.py와 같음
def ic_summary(ic: pd.Series, horizon: int = 3) -> dict:
    """평균 IC와 t값. 3일 수익률이 겹치므로 독립 표본 수를 n/horizon 으로 줄여 계산한다."""
    n_eff = max(len(ic) / horizon, 1.0)
    se = ic.std(ddof=1) / np.sqrt(n_eff)
    return {"ic": float(ic.mean()), "t": float(ic.mean() / se) if se > 0 else np.nan, "n_days": int(len(ic))}


# experiment.py와 같음
@dataclass
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray


# experiment.py와 같음
def walk_forward_folds(days: pd.Series, n_folds: int = 5, first_test_frac: float = 0.4, purge: int = 3) -> list[Fold]:
    ud = np.sort(days.unique())
    start = int(len(ud) * first_test_frac)
    edges = np.linspace(start, len(ud), n_folds + 1).astype(int)
    folds = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        train_days, test_days = ud[: max(lo - purge, 0)], ud[lo:hi]
        folds.append(Fold(np.flatnonzero(days.isin(train_days)), np.flatnonzero(days.isin(test_days))))
    return folds
# ── 여기까지 experiment.py와 같음 ───────────────────────────────────────────────────────────────────────

BASELINES = ["ridge", "xgboost", "mlp"]
SEQ_MODELS = ["rnn", "lstm", "gru"]
PROPHETS = ["prophet_flat", "prophet_linear"]
ALL_MODELS = BASELINES + SEQ_MODELS + PROPHETS
SOURCE_SETS = [["reddit"], ["news"], ["news", "reddit"]]
NO_INPUT = "-"          # 입력 피처를 쓰지 않는 행(A_only, ticker_mean)


def input_label(sources: list[str]) -> str:
    """입력 조합 이름. |s = 스크립트(build_features) 피처."""
    return "+".join(sources) + "|s"


@dataclass
class Config:
    """노트북 설정 셀과 같은 기본값."""
    sources: list = field(default_factory=lambda: [list(s) for s in SOURCE_SETS])
    models: list = field(default_factory=lambda: list(ALL_MODELS))
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    search: bool = True                  # False면 base_hp(Prophet은 후보 목록의 첫 값) 하나만 학습
    smoke: bool = False                  # True: fold 1개·시드 1개·epoch 5·탐색 없음 (흐름 점검용)
    device: str = "auto"                 # auto = cuda가 있으면 cuda
    n_folds: int = 5
    first_test_frac: float = 0.4
    purge: int = 3
    horizon: int = 3
    val_frac: float = 0.2
    n_boot: int = 2000
    boot_block: int = 5
    base_hp: dict = field(default_factory=lambda: dict(L=20, hidden=16, dropout=0.1, wd=1e-4, lr=1e-3))
    search_stages: list = field(default_factory=lambda: [{"L": [5, 10, 20, 60]}, {"hidden": [8, 16, 32]},
                                                          {"dropout": [0.0, 0.1, 0.3], "wd": [1e-4, 1e-3]}, {"lr": [3e-4, 1e-3]}])
    batch: int = 256
    max_epochs: int = 100
    patience: int = 10
    clip_norm: float = 1.0
    prophet_prior: list = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])   # 외부변수 prior_scale. 작을수록 강한 규제
    prophet_cps: list = field(default_factory=lambda: [0.001, 0.01, 0.05])        # changepoint_prior_scale (linear만)

    def __post_init__(self):
        unknown = [m for m in self.models if m not in ALL_MODELS]
        if unknown:
            raise ValueError(f"알 수 없는 모델: {unknown} (가능: {ALL_MODELS})")
        bad = [s for s in self.sources if not s or any(x not in ("news", "reddit") for x in s)]
        if bad:
            raise ValueError(f"알 수 없는 입력 조합: {bad}")
        if self.smoke:
            self.seeds, self.max_epochs, self.search = [self.seeds[0]], 5, False


def prepare_panel(model_a_csv, news_parquet, reddit_parquet, start="2021-01-04", end="2026-09-30") -> tuple[pd.DataFrame, dict]:
    """load_dataset + build_features. 행은 (ticker, day) 순서(노트북과 같음 — XGBoost·MLP 결과가 행 순서에 따라 달라진다).
    반환: 피처 패널, {'news': 뉴스 피처 6개, 'reddit': Reddit 피처 5개}. DES의 이웃 검색 피처도 이 함수로 만든다."""
    df = load_dataset(model_a_csv, news_parquet, reddit_parquet, start, end)
    if df[["real_ret", "pred_ret", "residual"]].isna().any().any():
        raise ValueError("모델 A CSV에 real_ret·pred_ret·residual 결측이 있다")
    feat, sets = build_features(df)
    feat = feat.sort_values(["ticker", "day"]).reset_index(drop=True)
    return feat, {"news": sets["news"], "reddit": sets["reddit"]}


def block_boot(x, block: int = 5, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """순환 블록 부트스트랩: (평균, 2.5%, 97.5%)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x)
    if m == 0:
        return np.nan, np.nan, np.nan
    nb = int(np.ceil(m / block)); rng = np.random.default_rng(seed)
    st = rng.integers(0, m, (n, nb)); idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    mu = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))


def direction(p, t) -> float:
    m = (np.sign(p) != 0) & (np.sign(t) != 0)
    return float(np.mean(np.sign(p[m]) == np.sign(t[m]))) if m.any() else np.nan


def select_stage(cur: dict, res: list[dict], stage: dict) -> tuple[dict, dict]:
    """검증 IC가 가장 높은 설정을 고른다(동점이면 현재 설정 유지). cur·res 항목: {'hp', 'score'(검증 IC), ...}."""
    val = lambda r: r["score"] if np.isfinite(r["score"]) else -np.inf      # noqa: E731
    best = max([cur] + res, key=val)
    pick = lambda r: {p: r["hp"][p] for p in stage}                          # noqa: E731
    rec = {"cands": [{**pick(r), "val_ic": r["score"]} for r in res], "start": pick(cur), "best": pick(best),
           "gain": float(best["score"] - cur["score"]), "changed": best is not cur}
    return best, rec


def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class SeqNet(nn.Module):
    def __init__(self, kind: str, n_in: int, hidden: int, dropout: float):
        super().__init__()
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]     # nn.RNN 기본 활성화 tanh
        self.in_drop = nn.Dropout(dropout)
        self.rnn = cell(n_in, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, return_h: bool = False):
        out, _ = self.rnn(self.in_drop(x)); h = self.drop(out[:, -1])      # 마지막 시점 hidden
        y = self.head(h).squeeze(-1)
        return (y, h) if return_h else y


def pred_frame(inputs, rows, fold, model, seed, eps, lo=None, hi=None) -> pd.DataFrame:
    nan = np.full(len(rows), np.nan)
    return pd.DataFrame({"inputs": inputs, "row": rows, "fold": fold, "model": model, "seed": seed, "eps_hat": eps,
                         "lo80": nan if lo is None else lo, "hi80": nan if hi is None else hi})


class SequenceProphetRun:
    """한 번의 실행: 기준선·시퀀스 모델·Prophet 학습과 예측, 평가표 계산. 파일은 쓰지 않는다."""

    def __init__(self, panel: pd.DataFrame, feature_sets: dict, cfg: Config | None = None, log=print):
        self.cfg, self.log, self.panel = cfg or Config(), log, panel
        cfg = self.cfg
        self.days = pd.DatetimeIndex(np.sort(panel["day"].unique()))
        self.di = self.days.searchsorted(panel["day"])
        self.y, self.real = panel["residual"].to_numpy(), panel["real_ret"].to_numpy()
        self.pa, self.tick = panel["pred_ret"].to_numpy(), panel["ticker"].to_numpy()
        self.pos = panel.groupby("ticker", sort=False).cumcount().to_numpy()
        self.combos = {input_label(s): [f for src in s for f in feature_sets[src]] for s in cfg.sources}
        self.baselines = [m for m in BASELINES if m in cfg.models]
        self.seq_models = [m for m in SEQ_MODELS if m in cfg.models]
        self.prophets = [m for m in PROPHETS if m in cfg.models]

        folds = walk_forward_folds(pd.Series(self.days), cfg.n_folds, cfg.first_test_frac, cfg.purge)
        self.folds = [(f.train_idx, f.test_idx) for f in folds]               # 거래일 번호
        self.run_folds = [0] if cfg.smoke else list(range(cfg.n_folds))
        # 테스트 행 보조 배열: fold 번호, 상수 기준선(학습 구간 ε 평균), PMAE 분모 하한(학습 구간 |값|의 10% 분위)
        n = len(panel)
        self.fold_of = np.full(n, -1); self.const = np.full(n, np.nan)
        self.thr_eps = np.full(n, np.nan); self.thr_real = np.full(n, np.nan)
        for k in self.run_folds:
            trm, tem = np.isin(self.di, self.folds[k][0]), np.isin(self.di, self.folds[k][1])
            self.fold_of[tem] = k; self.const[tem] = self.y[trm].mean()
            self.thr_eps[tem] = np.quantile(np.abs(self.y[trm]), 0.1); self.thr_real[tem] = np.quantile(np.abs(self.real[trm]), 0.1)
        self.test_rows = np.flatnonzero(self.fold_of >= 0)

        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        self.feat_scale: dict = {}       # (학습 마지막 날짜, 피처) → 학습 구간 평균·표준편차
        self.logs: list[dict] = []
        self._win: dict = {}
        random.seed(0); np.random.seed(0)

    # ── 데이터 ──────────────────────────────────────────────────────────────────────────────────────
    def inner_split(self, tr_days):
        """학습 구간 마지막 val_frac = 검증. 검증 앞 purge (검증 뒤는 fold purge가 이미 막음)."""
        cut = int(len(tr_days) * (1 - self.cfg.val_frac))
        return tr_days[:max(cut - self.cfg.purge, 0)], tr_days[cut:]

    def fold_rows(self, k):
        return np.flatnonzero(np.isin(self.di, self.folds[k][0])), np.flatnonzero(np.isin(self.di, self.folds[k][1]))

    def fold_inputs(self, tr_days, feats):
        """피처를 학습 구간 행의 평균·표준편차로 표준화(테스트 정보 불사용). ε의 평균·표준편차도 학습 구간에서 계산."""
        tr = np.isin(self.di, tr_days)
        X = np.nan_to_num(self.panel[feats].to_numpy("float64"), nan=0.0)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd > 1e-8, sd, 1.0)                                    # 학습 구간에서 상수인 열은 평균만 뺌
        end_day = str(self.days[tr_days[-1]].date())
        for f, m, s in zip(feats, mu, sd):
            self.feat_scale[(end_day, f)] = {"mean": float(m), "std": float(s)}
        return ((X - mu) / sd).astype("float32"), float(self.y[tr].mean()), float(self.y[tr].std())

    def windows(self, L: int):
        """샘플 (종목 i, 날짜 t) = 같은 종목의 연속 L행(t 포함). 반환: rows (N,) 타깃 행 번호, W (N, L) 입력 행 번호(마지막 열 = t)."""
        if L not in self._win:
            rows = np.flatnonzero(self.pos >= L - 1)
            self._win[L] = (rows, rows[:, None] - np.arange(L - 1, -1, -1)[None, :])
        return self._win[L]

    def check_windows(self):
        """누수·형상 점검: 창이 종목 경계를 넘지 않고, 날짜가 증가하고, 모든 테스트 행에 창이 있는지."""
        Ls = {self.cfg.base_hp["L"]}
        if self.cfg.search:
            Ls |= {l for st in self.cfg.search_stages for l in st.get("L", [])}
        for L in sorted(Ls):
            rows, W = self.windows(L)
            assert (W[:, -1] == rows).all()
            assert (self.tick[W] == self.tick[rows][:, None]).all(), "창이 종목 경계를 넘음"
            assert (np.diff(self.di[W], axis=1) > 0).all(), "창 안 날짜가 증가하지 않음"
            assert np.isin(self.test_rows, rows).all(), f"L={L}: 창이 없는 테스트 행이 있음"

    # ── 지표 ────────────────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _ic(day, pred, target) -> pd.Series:
        return daily_ic(pd.DataFrame({"day": day, "p": pred, "t": target}), "p", "t")

    def evaluate(self, rows, eps, lo=None, hi=None) -> dict:
        """rows: 평가 행 번호, eps: 그 행의 ε̂(원 단위). ΔIC는 같은 행의 A 단독 대비."""
        y, real, pa, day = self.y[rows], self.real[rows], self.pa[rows], self.di[rows]
        final = pa + eps
        ic_e, ic_f, ic_a = self._ic(day, eps, y), self._ic(day, final, real), self._ic(day, pa, real)
        dm, dlo, dhi = block_boot((ic_f - ic_a).dropna().to_numpy(), self.cfg.boot_block, self.cfg.n_boot)
        se, sf = ic_summary(ic_e, self.cfg.horizon), ic_summary(ic_f, self.cfg.horizon)
        err = y - eps; sse = (err ** 2).sum()
        out = {"ic_final": sf["ic"], "t_final": sf["t"], "d_ic": dm, "d_ic_lo": dlo, "d_ic_hi": dhi,
               "ic_eps": se["ic"], "t_eps": se["t"], "dir_eps": direction(eps, y), "dir_final": direction(final, real),
               "cover80": np.nan, "width80": np.nan,
               "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
               "r2_vs_const": float(1 - sse / ((y - self.const[rows]) ** 2).sum()), "r2_oos": float(1 - sse / (y ** 2).sum())}
        if lo is not None and not np.isnan(lo).all():
            out["cover80"] = float(np.mean((y >= lo) & (y <= hi))); out["width80"] = float(np.mean(hi - lo))
        for name, t, p, thr in [("eps", y, eps, self.thr_eps[rows]), ("final", real, final, self.thr_real[rows])]:
            m = np.abs(t) >= thr                     # PMAE: 0 근처 분모 제외 (제외 비율 함께 보고, 판단에는 안 씀)
            out[f"pmae_{name}"] = float(np.mean(np.abs(t - p)[m] / np.abs(t[m]))) if m.any() else np.nan
            out[f"pmae_{name}_excl"] = float(1 - m.mean())
            den = np.abs(t) + np.abs(p)
            out[f"smape_{name}"] = float(np.mean(np.where(den > 0, 2 * np.abs(t - p) / np.where(den > 0, den, 1), 0.0)))
        out["n_days"] = sf["n_days"]
        return out

    def _val_score(self, vr, pv):
        ic = self._ic(self.di[vr], self.pa[vr] + pv, self.real[vr])
        return ic_summary(ic, self.cfg.horizon)["ic"], ic

    # ── 기준선 ──────────────────────────────────────────────────────────────────────────────────────
    def run_baselines(self) -> list[pd.DataFrame]:
        preds = []
        for k in self.run_folds:
            trr, ter = self.fold_rows(k)
            tmean = pd.Series(self.y[trr]).groupby(self.tick[trr]).mean()
            preds += [pred_frame(NO_INPUT, ter, k, "A_only", -1, np.zeros(len(ter))),
                      pred_frame(NO_INPUT, ter, k, "ticker_mean", -1, tmean.loc[self.tick[ter]].to_numpy())]
        for label, feats in self.combos.items():
            for k in self.run_folds:
                trr, ter = self.fold_rows(k)
                X, _, _ = self.fold_inputs(self.folds[k][0], feats)
                for name in self.baselines:
                    seeds = [0] if name == "ridge" else self.cfg.seeds
                    p = np.mean([make_models(s)[name]().fit(X[trr], self.y[trr]).predict(X[ter]) for s in seeds], axis=0)
                    preds.append(pred_frame(label, ter, k, name, -1, p))
            if self.baselines:
                self.log(f"{label} 기준선 완료")
        return preds

    # ── RNN·LSTM·GRU ────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _predict(self, model, X, W, s_idx, want_h=False):
        model.eval(); ps, hs = [], []
        for b in range(0, len(s_idx), 4096):
            s = torch.as_tensor(s_idx[b:b + 4096], device=self.device)
            p, h = model(X[W[s]], return_h=True)
            ps.append(p.cpu().numpy())
            if want_h:
                hs.append(h.cpu().numpy())
        p = np.concatenate(ps)
        return (p, np.concatenate(hs)) if want_h else p

    def _train_one(self, kind, hp, X, yt, y_np, W, rows, fit_s, val_s, seed):
        cfg = self.cfg
        set_seed(seed)
        model = SeqNet(kind, X.shape[1], hp["hidden"], hp["dropout"]).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        rt = torch.as_tensor(rows, device=self.device); rng = np.random.default_rng(seed)
        y_val = y_np[rows[val_s]]
        best, best_state, best_ep, bad, curve, n_clip, n_step = np.inf, None, 0, 0, [], 0, 0
        for ep in range(cfg.max_epochs):
            model.train(); perm = rng.permutation(fit_s); tot = 0.0
            for b in range(0, len(perm), cfg.batch):
                s = torch.as_tensor(perm[b:b + cfg.batch], device=self.device)
                loss = F.mse_loss(model(X[W[s]]), yt[rt[s]])
                opt.zero_grad(set_to_none=True); loss.backward()
                gn = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm))
                n_clip += gn > cfg.clip_norm; n_step += 1
                opt.step(); tot += loss.item() * len(s)
            vl = float(np.mean((self._predict(model, X, W, val_s) - y_val) ** 2))
            curve.append((tot / len(perm), vl))
            if vl < best - 1e-7:
                best, best_state, best_ep, bad = vl, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        model.load_state_dict(best_state)
        return model, {"best_epoch": best_ep, "epochs": ep + 1, "val_mse": best, "clip_frac": n_clip / max(n_step, 1), "curve": curve}

    def run_seq(self, kind: str, feats: list[str], label: str) -> list[pd.DataFrame]:
        cfg, preds = self.cfg, []
        for k in self.run_folds:
            t0 = time.time()
            tr_days, te_days = self.folds[k]; fit_days, val_days = self.inner_split(tr_days)
            X_np, ymu, ysd = self.fold_inputs(tr_days, feats)
            X = torch.tensor(X_np, device=self.device)
            y_np = ((self.y - ymu) / ysd).astype("float32"); yt = torch.tensor(y_np, device=self.device)
            cache = {}

            def fit_hp(hp):
                key = json.dumps(hp, sort_keys=True)
                if key in cache:
                    return cache[key]
                rows, W_np = self.windows(hp["L"]); W = torch.as_tensor(W_np, device=self.device); sd = self.di[rows]
                fit_s, val_s, te_s = (np.flatnonzero(np.isin(sd, d)) for d in (fit_days, val_days, te_days))
                if not (sd[fit_s].max() <= val_days[0] - cfg.purge - 1 and sd[val_s].max() <= te_days[0] - cfg.purge - 1):
                    raise AssertionError("학습 타깃 누수")
                runs = []
                for seed in cfg.seeds:
                    model, info = self._train_one(kind, hp, X, yt, y_np, W, rows, fit_s, val_s, seed)
                    pv = self._predict(model, X, W, val_s) * ysd + ymu
                    pt, h = self._predict(model, X, W, te_s, want_h=True); pt = pt * ysd + ymu
                    info.update(seed=seed, sat=float(np.mean(np.abs(h) > 0.99)))
                    runs.append((pv, pt, info))
                vr = rows[val_s]; pv_ens = np.mean([r[0] for r in runs], axis=0)
                score, _ = self._val_score(vr, pv_ens)
                cache[key] = {"hp": hp, "score": score, "runs": runs, "val_rows": vr, "te_rows": rows[te_s], "pv_ens": pv_ens}
                return cache[key]

            r, stages = fit_hp(dict(cfg.base_hp)), []
            if cfg.search:
                for stage in cfg.search_stages:
                    res = [fit_hp(dict(r["hp"], **dict(zip(stage, v)))) for v in itertools.product(*stage.values())]
                    r, rec = select_stage(r, res, stage); stages.append(rec)
            hp = r["hp"]
            vr, ter = r["val_rows"], r["te_rows"]
            q10, q90 = np.quantile(self.y[vr] - r["pv_ens"], [0.1, 0.9])
            pt_ens = np.mean([x[1] for x in r["runs"]], axis=0)
            preds.append(pred_frame(label, ter, k, kind, -1, pt_ens, pt_ens + q10, pt_ens + q90))
            for _, pt, info in r["runs"]:
                preds.append(pred_frame(label, ter, k, kind, info["seed"], pt, pt + q10, pt + q90))
            infos = [x[2] for x in r["runs"]]
            self.logs.append({"inputs": label, "model": kind, "fold": k, "hp": hp, "val_ic": r["score"], "n_configs": len(cache),
                              "best_epoch": float(np.mean([i["best_epoch"] for i in infos])),
                              "clip_frac": float(np.mean([i["clip_frac"] for i in infos])),
                              "tanh_sat": float(np.mean([i["sat"] for i in infos])),
                              "std_ratio": float(pt_ens.std() / self.y[ter].std()),   # 0에 가까우면 상수 예측으로 붕괴
                              "q10": float(q10), "q90": float(q90), "stages": stages})
            self.log(f"{label} {kind} fold {k}: 선택 {hp} | 검증 IC {r['score']:.4f} | 설정 {len(cache)}개 | {time.time() - t0:.0f}s")
        return preds

    # ── Prophet ────────────────────────────────────────────────────────────────────────────────────
    def _prophet_predict(self, growth, hp, feats, X, trr, ter, purge_before, interval):
        """종목별로 trr 행에 맞추고 ter 행을 예측. 학습 행은 purge_before(예측 첫 날짜)의 purge 거래일 전까지만."""
        yhat, lo, hi = (np.full(len(ter), np.nan) for _ in range(3))
        day = self.panel["day"].to_numpy()
        frame = lambda rows, cols: pd.DataFrame({"ds": day[rows], "y": self.y[rows],   # noqa: E731
                                                 **{feats[j]: X[rows, j].astype(float) for j in cols}})
        for t in np.unique(self.tick[ter]):
            a, pos = trr[self.tick[trr] == t], np.flatnonzero(self.tick[ter] == t)
            b = ter[pos]
            if self.di[a].max() > purge_before - self.cfg.purge - 1:
                raise AssertionError(f"{t}: 학습 타깃 누수")
            cols = [j for j in range(len(feats)) if np.ptp(X[a, j]) > 0]          # 학습 구간에서 상수인 열 제외
            extra = {} if interval else {"uncertainty_samples": 0}                # 탐색 중에는 구간 계산 생략
            m = Prophet(growth=growth, changepoint_prior_scale=hp["changepoint_prior_scale"], interval_width=0.8,
                        yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False, **extra)
            for j in cols:
                m.add_regressor(feats[j], prior_scale=hp["prior_scale"], standardize=True)
            np.random.seed(0)
            m.fit(frame(a, cols))
            f = m.predict(frame(b, cols).drop(columns="y"))                       # 날짜순(panel과 같은 순서)
            assert (f["ds"].to_numpy() == day[b]).all()
            yhat[pos] = f["yhat"].to_numpy()
            if interval:
                lo[pos], hi[pos] = f["yhat_lower"].to_numpy(), f["yhat_upper"].to_numpy()
        return yhat, lo, hi

    def run_prophet(self, growth: str, feats: list[str], label: str) -> list[pd.DataFrame]:
        for name in ("prophet", "cmdstanpy"):
            logging.getLogger(name).setLevel(logging.ERROR)
        cfg, name, preds = self.cfg, f"prophet_{growth}", []
        for k in self.run_folds:
            t0 = time.time()
            tr_days, te_days = self.folds[k]; fit_days, val_days = self.inner_split(tr_days)
            X, _, _ = self.fold_inputs(tr_days, feats)
            trr, ter = self.fold_rows(k)
            fr, vr = trr[np.isin(self.di[trr], fit_days)], trr[np.isin(self.di[trr], val_days)]
            cache = {}

            def fit_hp(hp):
                key = json.dumps(hp, sort_keys=True)
                if key not in cache:
                    pv, _, _ = self._prophet_predict(growth, hp, feats, X, fr, vr, val_days[0], False)
                    cache[key] = {"hp": hp, "score": self._val_score(vr, pv)[0]}
                return cache[key]

            r, stages = fit_hp({"prior_scale": cfg.prophet_prior[0], "changepoint_prior_scale": cfg.prophet_cps[0]}), []
            if cfg.search:
                for stage in [{"prior_scale": cfg.prophet_prior}] + ([{"changepoint_prior_scale": cfg.prophet_cps}] if growth == "linear" else []):
                    res = [fit_hp(dict(r["hp"], **dict(zip(stage, v)))) for v in itertools.product(*stage.values())]
                    r, rec = select_stage(r, res, stage); stages.append(rec)
            yhat, lo, hi = self._prophet_predict(growth, r["hp"], feats, X, trr, ter, te_days[0], True)
            preds.append(pred_frame(label, ter, k, name, -1, yhat, lo, hi))
            self.logs.append({"inputs": label, "model": name, "fold": k, "hp": r["hp"], "val_ic": r["score"], "n_configs": len(cache),
                              "std_ratio": float(yhat.std() / self.y[ter].std()), "stages": stages})
            self.log(f"{label} {name} fold {k}: 선택 {r['hp']} | 검증 IC {r['score']:.4f} | {time.time() - t0:.0f}s")
        return preds

    # ── 전체 실행 ──────────────────────────────────────────────────────────────────────────────────
    def run(self) -> pd.DataFrame:
        """모든 모델을 학습·예측한다. 반환: 테스트 행의 예측(긴 표, row = panel 행 번호)."""
        self.check_windows()
        preds = self.run_baselines()
        for label, feats in self.combos.items():
            for kind in self.seq_models:
                preds += self.run_seq(kind, feats, label)
        for label, feats in self.combos.items():
            for name in self.prophets:
                preds += self.run_prophet(name.removeprefix("prophet_"), feats, label)
        out = pd.concat(preds, ignore_index=True)
        for key, d in out.groupby(["inputs", "model", "seed"]):            # 모든 (입력, 모델, 시드)의 테스트 행이 같아야 함
            assert np.array_equal(np.sort(d["row"].to_numpy()), self.test_rows), f"{key}: 테스트 행이 다름"
        assert out["eps_hat"].notna().all(), "예측에 결측 있음"
        return out

    # ── 결과표 ──────────────────────────────────────────────────────────────────────────────────────
    def tables(self, preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """summary(입력×모델), per_fold, criteria(사전 등록한 성공 기준), compare(짝지은 IC 차이)."""
        tr = self.test_rows
        byk = {key: d.set_index("row") for key, d in preds.groupby(["inputs", "model", "seed"])}

        def get(inputs, model, seed=-1, rows=tr):
            d = byk[(inputs, model, seed)].loc[rows]
            return d.eps_hat.to_numpy(), d.lo80.to_numpy(), d.hi80.to_numpy()

        new_models = self.seq_models + self.prophets
        order = [(NO_INPUT, "A_only"), (NO_INPUT, "ticker_mean")] + [(lab, m) for lab in self.combos for m in self.baselines + new_models]
        summary = pd.DataFrame([{"inputs": i, "model": m, **self.evaluate(tr, *get(i, m))} for i, m in order]).set_index(["inputs", "model"])
        assert summary["n_days"].nunique() == 1, "모델마다 평가 일수가 다름"
        per_fold = pd.DataFrame([{"fold": k, "inputs": i, "model": m, **self.evaluate(rk, *get(i, m, rows=rk))}
                                 for k in self.run_folds for rk in [tr[self.fold_of[tr] == k]] for i, m in order])

        ic_a = self._ic(self.di[tr], self.pa[tr], self.real[tr])
        cache = {}

        def final_ic(inputs, m, seed=-1):
            if (inputs, m, seed) not in cache:
                cache[(inputs, m, seed)] = self._ic(self.di[tr], self.pa[tr] + get(inputs, m, seed)[0], self.real[tr])
            return cache[(inputs, m, seed)]

        crit = []
        for i in self.combos:
            for m in new_models:
                s = summary.loc[(i, m)]
                row = {"inputs": i, "model": m, "d_ic": s.d_ic, "d_ic_ci": f"[{s.d_ic_lo:.4f}, {s.d_ic_hi:.4f}]", "ci_excludes_0": s.d_ic_lo > 0,
                       "r2_vs_const>0": s.r2_vs_const > 0, "seed_agree": np.nan, "seed_d_ic": None}
                ok = row["ci_excludes_0"] and row["r2_vs_const>0"]
                if m in SEQ_MODELS:                                                  # Prophet은 시드 없음
                    seed_d = [float((final_ic(i, m, sd) - ic_a).mean()) for sd in self.cfg.seeds]
                    row["seed_agree"] = float(np.mean(np.sign(seed_d) == np.sign(s.d_ic))); row["seed_d_ic"] = np.round(seed_d, 4).tolist()
                    ok = ok and row["seed_agree"] > 0.5
                row["success"] = bool(ok)
                crit.append(row)
        crit = pd.DataFrame(crit, columns=["inputs", "model", "d_ic", "d_ic_ci", "ci_excludes_0", "r2_vs_const>0",
                                           "seed_agree", "seed_d_ic", "success"]).set_index(["inputs", "model"])

        def ic_diff(kind, a, b):
            dm, lo, hi = block_boot((final_ic(*a) - final_ic(*b)).dropna().to_numpy(), self.cfg.boot_block, self.cfg.n_boot)
            return {"비교": kind, "a": " ".join(a), "b": " ".join(b), "d_ic": dm, "lo": lo, "hi": hi, "a_better": lo > 0, "b_better": hi < 0}

        compare = [ic_diff("기준선 대비", (i, m), (i, b)) for i in self.combos for m in new_models for b in self.baselines]
        for big, small in itertools.permutations(self.cfg.sources, 2):
            if set(big) > set(small):
                compare += [ic_diff("소스 추가", (input_label(big), m), (input_label(small), m)) for m in self.baselines + new_models]
        compare += [ic_diff("종목별 상수 대비", (i, m), (NO_INPUT, "ticker_mean")) for i in self.combos for m in self.prophets]
        compare = pd.DataFrame(compare, columns=["비교", "a", "b", "d_ic", "lo", "hi", "a_better", "b_better"])
        return {"summary": summary, "per_fold": per_fold, "criteria": crit, "compare": compare}

    def search_log(self) -> pd.DataFrame:
        """입력·모델·fold별 선택 하이퍼파라미터, 검증 IC, 시도한 설정 수, 진단 수치."""
        rows = []
        for lg in self.logs:
            r = {k: v for k, v in lg.items() if k not in ("hp", "stages")}
            r.update({f"hp_{k}": v for k, v in lg["hp"].items()})
            r["n_changed_stages"] = sum(st["changed"] for st in lg["stages"])
            rows.append(r)
        return pd.DataFrame(rows)

    def prediction_files(self, preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(DES 입력용, 최종 예측 수익률). 정답 열(real_ret·residual)은 넣지 않는다.
        DES 입력용: 시드별(0…, rnn·lstm·gru만) + 시드 평균(seed −1, 모든 모델). 쓸 때는 seed == -1로 거를 것.
        최종 예측 수익률: 시드 평균만, r_hat = pred_ret(모델 A) + eps_hat(모델 B)."""
        out = preds.copy()
        out["day"] = self.panel["day"].to_numpy()[out.row]; out["ticker"] = self.tick[out.row]
        out["pred_ret"] = self.pa[out.row]; out["r_hat"] = out.pred_ret + out.eps_hat
        des_input = out[["inputs", "day", "ticker", "fold", "model", "seed", "eps_hat", "r_hat", "lo80", "hi80"]].reset_index(drop=True)
        final = out[out.seed == -1][["inputs", "day", "ticker", "fold", "model", "pred_ret", "eps_hat", "r_hat"]].reset_index(drop=True)
        return des_input, final
