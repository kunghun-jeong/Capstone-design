"""모델 B: 동적 앙상블 선택(DES)으로 (종목, 날짜)마다 ε 예측 모델을 골라 합치면 모델 A 단독보다 나아지는가.

`notebooks/modelB_dynamic_ensemble.ipynb`를 레포 파이프라인으로 옮긴 모듈이다. 실행은 `scripts/run_model_b_finbert_des.py`가 맡고,
이 모듈은 파일을 쓰지 않고 계산 결과(DataFrame)만 돌려준다. 모델은 다시 학습하지 않고 저장된 예측만 조합한다.

입력
  - 후보 예측: `scripts/run_model_b_finbert_sequence_prophet.py`의 des_input.parquet (seed == -1 = 시드 평균만 사용)
  - 이웃 검색 피처 패널: `finbert_sequence_prophet.prepare_panel`(후보 모델의 입력과 같은 피처 11개)

방법 (Juraev et al., 2026, VisionDES의 DES 구조를 회귀·순위 평가에 맞게 바꿈)
  평가 날짜 t의 각 행에서
  1. 참조 풀: t−(purge+1) 거래일까지의 테스트 행(정답 ε가 확정된 행만).
  2. 이웃: 당일 피처를 풀의 평균·표준편차로 표준화해 유클리드 거리가 가까운 K개. 이웃 가중치 s = exp(−d²/h²), h = 이웃 거리의 중앙값.
  3. 유능도: c_m = Σ s·e_m² / Σ s. e = ε̂ − ε에서 그날 종목 평균을 뺀 상대 오차. 작을수록 유능.
  4. 선택·결합: c가 작은 M개를 w ∝ exp(−(c − c_min)/std(c))로 가중 평균(std는 후보 전체의 c).
  대조군: 단순 평균, 정적 선택(풀 전체), 최근 N거래일 선택, 무작위 이웃(시드 여러 개).
  성공 기준(셋 모두): 모델 A 단독·단순 평균·무작위 이웃 대비 IC 차이의 95% 구간 하한 > 0.

평가 틀은 시퀀스 실험과 같다(walk-forward 5블록, purge 3일). 앞의 warmup_folds개 fold는 첫 참조 풀로만 쓰고 나머지 fold에서 평가한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from capstone.models.model_b import finbert_sequence_prophet as fsp

DES_MODELS = list(fsp.ALL_MODELS)       # ridge, xgboost, mlp, rnn, lstm, gru, prophet_flat, prophet_linear
NO_INPUT = fsp.NO_INPUT
A_KEY = (NO_INPUT, "A_only")
CRITERIA = ["A 단독", "단순 평균", "무작위 이웃"]


@dataclass
class Config:
    """노트북 설정 셀과 같은 기본값. K·M·후보는 결과를 보기 전에 고정한 값이다."""
    main_inputs: str = "news+reddit|s"
    models: list = field(default_factory=lambda: list(DES_MODELS))
    K: int = 100
    M: int = 3
    recent_days: int = 60                # 대조군 '최근 성과'의 창
    placebo_seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])   # 대조군 '무작위 이웃'의 시드
    warmup_folds: int = 1                # 앞의 이 fold들은 참조 풀로만 사용
    sensitivity: bool = True
    sens_K: list = field(default_factory=lambda: [50, 200])
    sens_M: list = field(default_factory=lambda: [1, 5])
    sens_inputs: list = field(default_factory=lambda: ["reddit|s", "news|s"])
    n_folds: int = 5
    first_test_frac: float = 0.4
    purge: int = 3
    horizon: int = 3
    n_boot: int = 2000
    boot_block: int = 5

    def __post_init__(self):
        unknown = [m for m in self.models if m not in DES_MODELS]
        if unknown:
            raise ValueError(f"알 수 없는 모델: {unknown} (가능: {DES_MODELS})")
        if not 1 <= self.M <= len(self.models) + 1:
            raise ValueError(f"M은 1 ~ 후보 수({len(self.models) + 1}) 사이여야 한다: {self.M}")


def feature_cols(inputs: str, feature_sets: dict[str, list[str]]) -> list[str]:
    """입력 라벨('news+reddit|s')의 소스 순서대로 이웃 검색 피처를 이어 붙인다."""
    return [f for s in inputs.split("|")[0].split("+") for f in feature_sets[s]]


def walk_forward_folds(n_days: int, n_folds: int = 5, first_test_frac: float = 0.4, purge: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """experiment.walk_forward_folds와 같은 경계(날짜 인덱스 기준). 반환: [(학습 날짜 번호, 테스트 날짜 번호)]."""
    start = int(n_days * first_test_frac)
    edges = np.linspace(start, n_days, n_folds + 1).astype(int)
    return [(np.arange(0, max(lo - purge, 0)), np.arange(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]


def daily_ic(day, pred, target) -> pd.Series:
    """날짜별 횡단면 Spearman IC (experiment.daily_ic와 같은 정의, 배열 입력)."""
    d = pd.DataFrame({"day": day, "p": pred, "t": target})
    r = d.groupby("day")[["p", "t"]].rank()
    r["day"] = d["day"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):          # 상수 예측(A_only의 ε̂ = 0)은 상관이 NaN → 제외
        return r.groupby("day")[["p", "t"]].apply(lambda g: g["p"].corr(g["t"]) if len(g) > 2 else np.nan).dropna()


def demean_by_day(X, day) -> np.ndarray:
    """날짜마다 평균을 뺀다(1차원·2차원 모두)."""
    X = np.asarray(X, float)
    _, g = np.unique(day, return_inverse=True)
    n = np.bincount(g)
    if X.ndim == 1:
        return X - (np.bincount(g, X) / n)[g]
    return X - np.column_stack([np.bincount(g, c) / n for c in X.T])[g]


def des_predict(E, y, Z, day, query, K: int = 100, M: int = 3, purge: int = 3, recent_days: int = 60,
                neighbor: str = "knn", seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """query 행마다 과거 행에서 모델을 골라 ε̂를 합친다.

    E (행, 모델) ε̂ | y (행,) ε | Z (행, 피처) | day (행,) 거래일 번호 | query 예측할 행 번호
    neighbor: 'knn'(본 방법) / 'random'(무작위 이웃) / 'all'(풀 전체) / 'recent'(최근 recent_days거래일)
    반환: ε̂ (len(query),), 가중치 (len(query), 모델)
    """
    if neighbor not in ("knn", "random", "all", "recent"):
        raise ValueError(f"알 수 없는 neighbor: {neighbor}")
    L = demean_by_day(E - y[:, None], day) ** 2
    rng = np.random.default_rng(seed)
    W = np.zeros((len(query), E.shape[1]))
    for t in np.unique(day[query]):
        pool = np.flatnonzero(day <= t - purge - 1)               # 정답이 확정된 과거만
        if len(pool) < K:
            raise ValueError(f"참조 풀이 K보다 작음: {len(pool)} < {K}")
        pos = np.flatnonzero(day[query] == t)
        if neighbor == "recent":
            pool = pool[day[pool] >= np.unique(day[pool])[-recent_days:][0]]
        if neighbor in ("all", "recent"):
            C = np.repeat(L[pool].mean(0)[None], len(pos), axis=0)
        else:
            mu, sd = Z[pool].mean(0), Z[pool].std(0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            Zp, Zq = (Z[pool] - mu) / sd, (Z[query[pos]] - mu) / sd
            C = np.empty((len(pos), E.shape[1]))
            for a, z in enumerate(Zq):
                d2 = ((Zp - z) ** 2).sum(1)
                near = np.lexsort((-day[pool], d2))[:K]           # 거리가 같으면 최근 행 우선
                h2 = np.median(np.sqrt(d2[near])) ** 2
                s = np.exp(-d2[near] / h2) if h2 > 0 else (d2[near] == 0).astype(float)
                ref = pool[near] if neighbor == "knn" else rng.choice(pool, K, replace=False)
                C[a] = s @ L[ref] / s.sum()
        for a, c in zip(pos, C):
            top = np.argsort(c, kind="stable")[:M]
            sd_c = c.std()
            w = np.exp(-(c[top] - c[top[0]]) / sd_c) if sd_c > 0 else np.ones(len(top))
            W[a, top] = w / w.sum()
    return (W * E[query]).sum(1), W


class DESRun:
    """패널(prepare_panel)과 후보 예측(des_input)을 받아 DES·대조군·민감도를 계산한다."""

    def __init__(self, panel: pd.DataFrame, feature_sets: dict[str, list[str]], preds: pd.DataFrame,
                 cfg: Config | None = None, log=print):
        self.cfg, self.log, self.feature_sets = cfg or Config(), log, feature_sets
        c = self.cfg
        self.panel = panel.reset_index(drop=True)
        self.days = pd.DatetimeIndex(np.sort(self.panel["day"].unique()))
        self.DI = self.days.searchsorted(self.panel["day"])
        self.Y = self.panel["residual"].to_numpy(float)
        self.REAL = self.panel["real_ret"].to_numpy(float)
        self.PA = self.panel["pred_ret"].to_numpy(float)
        self.TICK = self.panel["ticker"].to_numpy()

        self.folds = walk_forward_folds(len(self.days), c.n_folds, c.first_test_frac, c.purge)
        self.fold_of = np.full(len(self.panel), -1)
        self.const = np.full(len(self.panel), np.nan)             # 학습 구간 ε 평균(R² 기준선)
        for k, (tr, te) in enumerate(self.folds):
            tem = np.isin(self.DI, te)
            self.fold_of[tem] = k
            self.const[tem] = self.Y[np.isin(self.DI, tr)].mean()
        self.test_rows = np.flatnonzero(self.fold_of >= 0)
        self.eval_rows = np.flatnonzero(self.fold_of >= c.warmup_folds)
        if len(self.eval_rows) == 0:
            raise ValueError("평가 행이 없다 — warmup_folds를 확인할 것")

        self.eps = self._load_preds(preds)
        self.cand = self.candidates(c.main_inputs)
        self.names = [m for _, m in self.cand]
        self.E = self.stack(self.cand)
        if not (self.E[:, 0] == 0).all():
            raise ValueError("A_only의 ε̂가 0이 아님")
        self.yT, self.dT = self.Y[self.test_rows], self.DI[self.test_rows]   # 아래 배열은 모두 test_rows 순서
        self.isE = self.fold_of[self.test_rows] >= c.warmup_folds
        self.query = np.flatnonzero(self.isE)
        self.Z = self.features(c.main_inputs)

    # ── 입력 ──
    def _load_preds(self, preds: pd.DataFrame) -> dict:
        P = preds.copy()
        P["day"] = pd.to_datetime(P["day"])
        if "seed" in P.columns:
            P = P[P["seed"] == -1]                                # 시드 평균만 사용
        key = self.panel[["day", "ticker"]].assign(row=np.arange(len(self.panel)))
        P = P.merge(key, on=["day", "ticker"], how="left", validate="many_to_one")
        if P["row"].isna().any():
            raise ValueError("패널에 없는 (종목, 날짜)의 예측이 있다")
        P["row"] = P["row"].astype(int)
        if not (P["fold"].to_numpy() == self.fold_of[P["row"]]).all():
            raise ValueError("예측 파일의 fold 경계가 패널과 다르다")
        if not np.allclose(P["r_hat"] - P["eps_hat"], self.PA[P["row"]], atol=1e-6):
            raise ValueError("예측을 만들 때 쓴 모델 A와 지금 모델 A 파일이 다르다")
        eps = {}
        for k, d in P.groupby(["inputs", "model"]):
            d = d.sort_values("row")
            if not np.array_equal(d["row"].to_numpy(), self.test_rows):
                raise ValueError(f"{k}: 예측 행이 패널의 테스트 행과 다르다")
            eps[k] = d["eps_hat"].to_numpy(float)
        return eps

    def candidates(self, *inputs: str) -> list[tuple[str, str]]:
        """A_only를 맨 앞에 둔 후보 목록."""
        keys = [A_KEY] + [(i, m) for i in inputs for m in self.cfg.models]
        missing = [k for k in keys if k not in self.eps]
        if missing:
            raise ValueError(f"예측 파일에 없는 모델: {missing}")
        return keys

    def stack(self, keys) -> np.ndarray:
        E = np.column_stack([self.eps[k] for k in keys])
        if not np.isfinite(E).all():
            raise ValueError("후보 예측에 결측이 있다")
        return E

    def features(self, inputs: str) -> np.ndarray:
        Z = self.panel[feature_cols(inputs, self.feature_sets)].to_numpy(float)[self.test_rows]
        if not np.isfinite(Z).all():
            raise ValueError("이웃 검색 피처에 결측이 있다")
        return Z

    # ── 평가 ──
    def evaluate(self, rows, eps) -> dict:
        """rows: 패널 행 번호, eps: 그 행의 ε̂. ΔIC는 같은 행의 A 단독 대비."""
        c = self.cfg
        y, real, pa, day = self.Y[rows], self.REAL[rows], self.PA[rows], self.DI[rows]
        ic_e, ic_f, ic_a = daily_ic(day, eps, y), daily_ic(day, pa + eps, real), daily_ic(day, pa, real)
        dm, dlo, dhi = fsp.block_boot((ic_f - ic_a).dropna().to_numpy(), c.boot_block, c.n_boot)
        se, sf = fsp.ic_summary(ic_e, c.horizon), fsp.ic_summary(ic_f, c.horizon)
        sse = ((y - eps) ** 2).sum()
        return {"ic_final": sf["ic"], "t_final": sf["t"], "d_ic": dm, "d_ic_lo": dlo, "d_ic_hi": dhi, "ic_eps": se["ic"], "t_eps": se["t"],
                "rmse": float(np.sqrt(np.mean((y - eps) ** 2))), "r2_vs_const": float(1 - sse / ((y - self.const[rows]) ** 2).sum()),
                "n_days": sf["n_days"]}

    def fin_ic(self, eps) -> pd.Series:
        r = self.eval_rows
        return daily_ic(self.DI[r], self.PA[r] + eps, self.REAL[r])

    def a_only_ic(self) -> dict:
        """테스트 구간 전체(시퀀스 실험과 같은 구간)의 A 단독 IC."""
        r = self.test_rows
        return fsp.ic_summary(daily_ic(self.DI[r], self.PA[r], self.REAL[r]), self.cfg.horizon)

    def predict(self, E=None, Z=None, query=None, **kw) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        kw = {"K": c.K, "M": c.M, "purge": c.purge, "recent_days": c.recent_days, **kw}
        return des_predict(self.E if E is None else E, self.yT, self.Z if Z is None else Z, self.dT,
                           self.query if query is None else query, **kw)

    def leakage_check(self, des: np.ndarray) -> None:
        """아직 확정되지 않은 ε(t−purge 이후)를 바꿔도 t의 예측이 그대로인지 평가 구간의 처음·중간·마지막 날짜에서 확인."""
        c, days = self.cfg, np.unique(self.dT[self.query])
        for t in days[[0, len(days) // 2, -1]]:
            bad = self.dT >= t - c.purge
            y_bad = self.yT.copy()
            y_bad[bad] += np.random.default_rng(0).normal(0, 1, bad.sum())
            q = self.query[self.dT[self.query] == t]
            got = des_predict(self.E, y_bad, self.Z, self.dT, q, K=c.K, M=c.M, purge=c.purge, recent_days=c.recent_days)[0]
            if not np.allclose(got, des[self.dT[self.query] == t]):
                raise AssertionError("미래 정답이 예측에 섞임")

    def diagnostics(self) -> dict:
        """후보 ε̂ 상관(날짜별 평균 제거, 평가 구간)과 A 단독·오라클(정답을 보고 고름) 지표."""
        corr = pd.DataFrame(demean_by_day(self.E, self.dT)[self.isE][:, 1:], columns=self.names[1:]).corr()
        loss = demean_by_day(self.E - self.yT[:, None], self.dT) ** 2
        oracle = self.E[np.arange(len(self.E)), loss.argmin(1)]
        bench = pd.DataFrame({"A_only": self.evaluate(self.eval_rows, self.E[self.isE, 0]),
                              "oracle(정답을 봄)": self.evaluate(self.eval_rows, oracle[self.isE])}).T
        return {"eps_corr": corr, "oracle": bench}

    def run(self) -> dict:
        """반환: des(평가 행 예측 표), summary, compare, criteria, per_fold, sensitivity, picks, quality."""
        c, q, E, log = self.cfg, self.query, self.E, self.log
        des, W = self.predict()
        if not (np.allclose(W.sum(1), 1) and np.isfinite(des).all()):
            raise AssertionError("DES 가중치·예측 이상")
        self.leakage_check(des)
        log("누수 점검 통과")

        recent = f"최근 {c.recent_days}일 선택"
        pred = {"DES (본 방법)": des, "단순 평균": E[q].mean(1), "정적 선택(풀 전체)": self.predict(neighbor="all")[0],
                recent: self.predict(neighbor="recent")[0]}
        placebo = [self.predict(neighbor="random", seed=s)[0] for s in c.placebo_seeds]
        log("DES·대조군 계산 완료")

        table = {**pred, **{f"무작위 이웃 (시드 {s})": p for s, p in zip(c.placebo_seeds, placebo)},
                 **{m: E[q, j] for j, m in enumerate(self.names)}}
        if (NO_INPUT, "ticker_mean") in self.eps:
            table["ticker_mean (참고)"] = self.eps[(NO_INPUT, "ticker_mean")][q]
        summary = pd.DataFrame({k: self.evaluate(self.eval_rows, v) for k, v in table.items()}).T

        ref = {"A 단독": self.fin_ic(E[q, 0]), "단순 평균": self.fin_ic(pred["단순 평균"]),
               "무작위 이웃": pd.concat([self.fin_ic(p) for p in placebo], axis=1).mean(axis=1),
               "정적 선택(풀 전체)": self.fin_ic(pred["정적 선택(풀 전체)"]), recent: self.fin_ic(pred[recent]),
               **{m: self.fin_ic(E[q, j]) for j, m in enumerate(self.names) if j > 0}}
        f_des = self.fin_ic(des)
        compare = pd.DataFrame({k: dict(zip(["IC 차이", "lo", "hi"], fsp.block_boot((f_des - v).dropna().to_numpy(), c.boot_block, c.n_boot)))
                                for k, v in ref.items()}).T
        compare["DES가 나음"], compare["DES가 나쁨"] = compare["lo"] > 0, compare["hi"] < 0
        criteria = compare.loc[CRITERIA, ["IC 차이", "lo", "hi"]].assign(passed=compare.loc[CRITERIA, "lo"] > 0)

        per_fold = pd.DataFrame([{"fold": k, "model": n, **self.evaluate(self.eval_rows[m], v[m])}
                                 for k in range(c.warmup_folds, c.n_folds) for m in [self.fold_of[self.eval_rows] == k]
                                 for n, v in {**pred, "A_only": E[q, 0]}.items()])

        sens = {}
        if c.sensitivity:
            sens[f"주결과 (K={c.K}, M={c.M})"] = des
            sens.update({f"K={k}": self.predict(K=k)[0] for k in c.sens_K})
            sens.update({f"M={m}": self.predict(M=m)[0] for m in c.sens_M})
            cand_sets = {f"후보 {i}": ([i], i) for i in c.sens_inputs}
            cand_sets["후보 전체(입력 3종)"] = ([c.main_inputs] + list(c.sens_inputs), c.main_inputs)
            for name, (inputs, feat) in cand_sets.items():
                sens[name] = self.predict(E=self.stack(self.candidates(*inputs)), Z=self.features(feat))[0]
            log("민감도 계산 완료")
        sensitivity = pd.DataFrame({k: self.evaluate(self.eval_rows, v) for k, v in sens.items()}).T

        picks = pd.DataFrame({"선택 빈도": (W > 0).mean(0), "평균 가중치": W.mean(0)}, index=self.names).sort_values("선택 빈도", ascending=False)
        Lq = (demean_by_day(E - self.yT[:, None], self.dT) ** 2)[q]
        chosen, overall = float((Lq * (W > 0)).sum(1).mean() / c.M), float(Lq.mean())
        quality = pd.Series({"고른 모델의 평균 오차²": chosen, "후보 전체의 평균 오차²": overall, "비율": chosen / overall})

        r = self.eval_rows
        out = pd.DataFrame({"day": self.panel["day"].to_numpy()[r], "ticker": self.TICK[r], "fold": self.fold_of[r],
                            "eps_hat": des, "pred_ret": self.PA[r], "r_hat": self.PA[r] + des})
        out = pd.concat([out, pd.DataFrame(W, columns=self.names).add_prefix("w_")], axis=1)   # w_*: 그 예측에 쓴 모델별 가중치
        return {"des": out, "summary": summary, "compare": compare, "criteria": criteria, "per_fold": per_fold,
                "sensitivity": sensitivity, "picks": picks, "quality": quality, "weights": W}
