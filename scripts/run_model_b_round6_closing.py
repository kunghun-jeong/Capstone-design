"""모델 B 6라운드(마무리 분석): 지금까지 시도한 모든 조합을 한 번에 검정하고, Reddit이 가격을 앞서는지 뒤따르는지 본다.

  python scripts/run_model_b_round6_closing.py --model-a modelA_full.csv
  python scripts/run_model_b_round6_closing.py --model-a modelA_full.csv --dry   # 코드 점검만(실제 지표 출력 안 함)

사전 등록(2026-12-10) — 결과를 보기 전에 정했고, 이 파일을 실행 전에 커밋했다.
실행 전에 확인한 것은 저장된 예측 파일의 열 이름·행 수와 Reddit 피처 열 이름뿐이다. 새 모델은 학습하지 않는다.

배경
  방향 예측 6개 라운드(234개 조합)와 5라운드 TabNet 모두 A 단독(IC 0.0387)을 유의하게 넘지 못했다.
  지금 결론 "효과를 못 찾았다"는 두 가지가 비어 있다.
  (1) 조합을 수백 개 본 뒤 가장 좋은 것을 고르면 우연히 좋아 보이는 조합이 생긴다. 이 선택까지 감안한 검정이 없다.
  (2) 효과가 있다면 얼마 이하인지(상한)를 말하지 못한다.
  또 4라운드의 "Reddit은 가격을 따라간다"는 해석은 사전 등록한 검정이 아니었다.

A. 시도한 모든 조합에 대한 종합 검정
  대상: data/processed/model_b/ 아래 저장된 방향 예측 전부.
    1차(finbert_newsapprox), 2차(v2_finbert, v2_all), 1라운드, 마무리, 2라운드, D1(d1, d1_c1r), 3라운드, 5라운드 T1.
    v2·1차 파일은 B̂(ε 예측)만 저장돼 있으므로 최종 = pred_ret + B̂ 로 만든다. 나머지는 저장된 최종 예측을 그대로 쓴다.
    4라운드(크기)·5라운드 T2(크기)·최종 후보 점검 파일(D1 조합의 재실행)은 방향 예측이 아니거나 중복이라 뺀다.
    날짜별 IC가 이미 넣은 계열과 완전히 같은 계열, A와 순위가 같아 차이가 늘 0인 계열(예: A + 상수)은 뺀다.
  손실 차이: d_k,t = IC_k,t − IC_A,t (날짜별 횡단면 Spearman, 테스트 전 구간 866일)
  부트스트랩: 원형 블록(길이 5), 10,000회, 시드 0. ω_k = √n × (부트스트랩 평균의 표준편차).
  Q1(1차) Hansen(2005) SPA 검정. H0: 모든 k에서 E[d_k] ≤ 0("어떤 조합도 A보다 낫지 않다").
     통계량 T = max(0, max_k √n·d̄_k/ω_k), 일관(consistent) 재중심화로 p값을 낸다.
     본페로니 4개 → p < 0.0125일 때만 "A를 이기는 조합이 있다"고 말한다.
  Q2(1차) 동시 상한. 모든 조합에 대해 한꺼번에 성립하는 98.75% 단측 상한 UB_k = d̄_k + c·ω_k/√n
     (c = 부트스트랩 max_k √n(d̄_k − d̄*_k)/ω_k 의 98.75% 분위수). 보고하는 값은 UB_max = max_k UB_k
     = "시도한 어떤 조합도 실제 ΔIC가 이 값을 넘지 않는다".
     동등성 기준 δ = +0.02(A IC의 약 절반, 단일 비교 표준오차의 약 2배): UB_max < δ 이면 "실질적으로 효과 없음(동등)".

B. Reddit의 선후 관계(반응 대 예측)
  시점: Reddit 하루 = 전날 장 마감 ~ 당일 장 마감(configs/reddit_preprocessing.yaml cutoff: close).
  수익률: 모델 A 파일의 종가로 일간 로그수익률 lr_t = log(close_t / close_{t−1}).
    과거 3일 past3_t = log(close_{t−1} / close_{t−4}) — Reddit 하루보다 먼저 끝난다.
    미래 3일 fut3_t  = log(1 + real_ret_t) = log(close_{t+3} / close_t) — 모델 A의 타깃과 같다.
    둘 다 같은 날의 길이가 같은 창이고, Reddit 하루와 겹치는 당일(lr_t)은 둘 다 뺀다.
    종목 간 변동성 차이를 없애려고 σ_t·√3 으로 나눈다. σ_t = t−4일까지 60거래일 일간 수익률 표준편차(최소 40일).
  피처(감성 출처 = 미세조정 SocBERT ft): 감성 sent_mean_z, 관심도 mention_rate_z.
  IC: 날짜별 횡단면 Spearman(유효 종목 5개 이상인 날만), 구간 = 피처가 있는 전 기간(2021~2026-09). 모델 학습이 없으므로
    테스트 구간에 한정하지 않는다.
  Q3(1차) 감성: c_t = IC(sent_t, z_past3) − IC(sent_t, z_fut3). 평균 c의 98.75% 구간 하한 > 0 이면
     "감성은 미래를 예측하기보다 과거 수익률에 반응한다".
  Q4(1차) 관심도: c_t = IC(att_t, |z_past3|) − IC(att_t, |z_fut3|). 같은 기준.
     (관심도는 크기와 관련된 피처이므로 절댓값 수익률과 비교한다.)

2차(보고만, 판정에 쓰지 않음)
  a. 라운드별·구간별(dev, holdout) SPA p값, 조합 수, d̄ > 0 인 조합 수, 가장 좋은 조합과 그 단순(선택 무시) p값
  b. 모든 조합을 같은 비중으로 평균한 ΔIC와 95% 구간("평균적인 텍스트 결합"의 효과)
  c. 최종 후보(D1 ft · C1r · XGBoost · plus) 단독의 95% 단측 상한과 δ = 0.02 TOST(90% 양측 구간)
  d. 최소 검출 효과: 단일 비교 표준오차 중앙값 × 2.8(유의수준 5% 양측, 검정력 80%)
  e. 래그 프로파일: IC(피처_t, z lr_{t+k}), k = −5..+5 (k = 0은 Reddit 하루와 같은 날), 감성은 부호 있는 수익률,
     관심도는 절댓값
  f. 편상관: 반응 = IC(피처_t, past3 | 피처_{t−4}), 예측 = IC(피처_t, fut3 | past3) — 날짜별로 순위를 잔차화
  g. 종목별 시계열 Spearman(종목 10개 평균), 다른 감성 출처(finbert, mix)와 att_spike, 연도별 Q3·Q4 대비
예상(실행 전에 적어 둠): Q1 기각 못 함(p > 0.0125). Q2 UB_max는 +0.03~+0.05 수준이라(가짜 데이터 점검에서 조합 150개의 동시 임계값이 약 3.7) δ = 0.02 동등은 못 보임.
  Q3 확인(감성은 과거 수익률과 뚜렷한 양의 관계, 미래와는 0 근처). Q4 확인(관심도는 과거 큰 움직임 뒤에 늘어남).
해석 주의: Q3·Q4가 확인돼도 인과는 아니다. "Reddit 정보가 가격보다 늦게 나온다"는 것과 맞는 관찰일 뿐이다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_b.experiment import daily_ic  # noqa: E402

PRED_DIR = REPO_ROOT / "data/processed/model_b"
# (폴더, 라운드 이름, 저장 형태) — "eps"는 B̂만 저장된 파일(최종 = pred_ret + B̂)
SOURCES = [("finbert_newsapprox", "1차", "eps"), ("v2_finbert", "2차", "eps"), ("v2_all", "2차", "eps"),
           ("round1", "1라운드", "final"), ("final_round", "마무리", "final"), ("round2", "2라운드", "final"),
           ("d1", "D1", "final"), ("d1_c1r", "D1", "final"), ("round3", "3라운드", "final"), ("round5_tabnet", "5라운드", "final")]
NON_PRED = {"day", "ticker", "real_ret", "pred_ret", "residual", "event"}
CANDIDATE = "d1_c1r:ft|C1r|xgboost|plus"
DEV_END = pd.Timestamp("2026-01-21")
BLOCK, B_SPA, SEED, ALPHA_PRI, DELTA = 5, 10_000, 0, 0.0125, 0.02
FT = ("data/processed/reddit_2021_socbert/ft/ticker_day_sentiment.parquet", "data/processed/reddit_2021_extra/ft.parquet")
ALT_SENT = {"finbert": "data/processed/reddit_2021/ticker_day_sentiment.parquet",
            "mix": "data/processed/reddit_2021_socbert/mix/ticker_day_sentiment.parquet"}
MIN_N = 5


# ---------- 공통: 원형 블록 부트스트랩 ----------
def cbb_counts(n: int, B: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """원형 블록 부트스트랩 표본마다 각 날짜가 뽑힌 횟수(B × n). 평균 = counts @ x / n."""
    nb = int(np.ceil(n / block))
    out = np.zeros((B, n), dtype=np.float32)
    for s in range(0, B, 1000):
        b = min(1000, B - s)
        st = rng.integers(0, n, (b, nb))
        idx = ((st[:, :, None] + np.arange(block)) % n).reshape(b, -1)[:, :n]
        for i in range(b):
            out[s + i] = np.bincount(idx[i], minlength=n)
    return out


def boot_means(x: np.ndarray, B: int = B_SPA, seed: int = SEED) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return cbb_counts(len(x), B, BLOCK, np.random.default_rng(seed)) @ x / len(x)


def ci(x: np.ndarray, level: float = 0.95, seed: int = SEED) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    mu = boot_means(x, seed=seed)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(mu, a)), float(np.quantile(mu, 1 - a))


# ---------- A. 종합 검정 ----------
def daily_ic_matrix(day: np.ndarray, P: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """열마다 날짜별 횡단면 Spearman(평균 순위의 Pearson). 반환: 날짜 × 열."""
    R = pd.DataFrame(P).groupby(day).rank()
    ry = pd.Series(y).groupby(day).rank()
    Rd = R - R.groupby(day).transform("mean")
    yd = ry - ry.groupby(day).transform("mean")
    num = Rd.mul(yd, axis=0).groupby(day).sum()
    den = np.sqrt((Rd ** 2).groupby(day).sum().mul((yd ** 2).groupby(day).sum(), axis=0))
    return num / den


def load_universe(model_a: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    a = pd.read_csv(model_a, parse_dates=["date"]).rename(columns={"date": "day"})
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    base = a[["day", "ticker", "real_ret", "pred_ret"]]
    cols, fam = {}, {}
    test_keys = None
    for folder, family, kind in SOURCES:
        d = pd.read_parquet(PRED_DIR / folder / "predictions.parquet")
        d["day"] = pd.to_datetime(d["day"])
        d = base[["day", "ticker"]].merge(d, on=["day", "ticker"], how="left", validate="one_to_one")
        pc = [c for c in d.columns if c not in NON_PRED and (folder != "round5_tabnet" or c.startswith("T1|"))]
        for c in pc:
            v = d[c].to_numpy(float)
            v = d["pred_ret"].to_numpy(float) + v if kind == "eps" else v
            keys = ~np.isnan(v)
            if test_keys is None:
                test_keys = keys
            if not np.array_equal(keys, test_keys):
                raise ValueError(f"{folder}:{c} 의 테스트 행이 다른 파일과 다르다")
            cols[f"{folder}:{c}"], fam[f"{folder}:{c}"] = v, family
    m = test_keys
    day = base.loc[m, "day"].to_numpy()
    P = np.column_stack([v[m] for v in cols.values()])
    ic = daily_ic_matrix(day, P, base.loc[m, "real_ret"].to_numpy())
    ic.columns = list(cols)
    ic_a = daily_ic_matrix(day, base.loc[m, ["pred_ret"]].to_numpy(), base.loc[m, "real_ret"].to_numpy())[0]
    # 점검: 벡터화 IC가 기존 daily_ic 와 같은지
    chk = daily_ic(base.loc[m], "pred_ret", "real_ret")
    info = {"ic_matches_daily_ic": bool(np.allclose(chk.to_numpy(), ic_a.loc[chk.index].to_numpy(), atol=1e-10)),
            "n_raw": ic.shape[1], "n_nan_ic": int(ic.isna().sum().sum())}
    ic = ic.fillna(0.0)                      # 상수 예측(순위 정보 없음)인 날 = IC 0
    D = ic.sub(ic_a, axis=0)
    keep, seen = [], []
    for c in D.columns:
        v = D[c].to_numpy()
        if np.allclose(v, 0.0, atol=1e-12):
            continue
        if any(np.allclose(v, s, atol=1e-12) for s in seen):
            continue
        keep.append(c)
        seen.append(v)
    info.update({"n_dropped_same_as_A": int(sum(np.allclose(D[c], 0, atol=1e-12) for c in D.columns)),
                 "n_kept": len(keep), "n_days": D.shape[0]})
    return D[keep], ic_a, {**info, "family": {c: fam[c] for c in keep}}


def spa(D: np.ndarray, B: int = B_SPA, seed: int = SEED, level: float = 1 - ALPHA_PRI) -> dict:
    """Hansen(2005) SPA(l·c·u 재중심화)·White RC p값과 동시 단측 상한."""
    n, K = D.shape
    C = cbb_counts(n, B, BLOCK, np.random.default_rng(seed))
    M = C @ D / n                                     # B × K 부트스트랩 평균
    dbar = D.mean(0)
    om = np.sqrt(n) * M.std(0, ddof=1)
    ok = om > 1e-12
    dbar, om, M = dbar[ok], om[ok], M[:, ok]
    sn = np.sqrt(n)
    T = max(0.0, float(np.max(sn * dbar / om)))
    thr = om / sn * np.sqrt(2 * np.log(np.log(n)))
    g = {"l": np.maximum(dbar, 0.0), "c": np.where(dbar >= -thr, dbar, 0.0), "u": dbar}
    p = {}
    for k, gk in g.items():
        Ts = np.maximum(0.0, np.max(sn * (M - gk) / om, axis=1))
        p[f"p_spa_{k}"] = float((1 + np.sum(Ts >= T)) / (B + 1))
    T_rc = float(np.max(sn * dbar))
    p["p_rc"] = float((1 + np.sum(np.max(sn * (M - dbar), axis=1) >= T_rc)) / (B + 1))
    S = np.max(sn * (dbar - M) / om, axis=1)
    c = float(np.quantile(S, level))
    ub = dbar + c * om / sn
    best = int(np.argmax(dbar))
    p_naive_best = float(np.mean(M[:, best] - dbar[best] >= dbar[best]))
    return {"n_models": int(ok.sum()), "n_days": n, "T": T, **p, "c_sim": c, "ub_max": float(ub.max()),
            "argmax_ub": int(np.argmax(ub)), "best_idx": best, "best_dbar": float(dbar[best]), "p_naive_best": p_naive_best,
            "n_pos": int((dbar > 0).sum()), "se_median": float(np.median(om / sn)), "_ub": ub, "_dbar": dbar, "_om": om, "_ok": ok}


# ---------- B. 선후 관계 ----------
def load_leadlag(model_a: Path) -> pd.DataFrame:
    a = pd.read_csv(model_a, parse_dates=["date"]).rename(columns={"date": "day"})
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    a = a.sort_values(["ticker", "day"]).reset_index(drop=True)
    g = a.groupby("ticker", sort=False)
    lc = np.log(a["close"])
    a["lr"] = lc - lc.groupby(a["ticker"]).shift(1)
    a["sig"] = a.groupby("ticker", sort=False)["lr"].transform(lambda s: s.rolling(60, min_periods=40).std().shift(4))
    s3 = a["sig"] * np.sqrt(3)
    a["z_past3"] = (lc.groupby(a["ticker"]).shift(1) - lc.groupby(a["ticker"]).shift(4)) / s3
    a["fut3"] = np.log1p(a["real_ret"])
    a["z_fut3"] = a["fut3"] / s3
    a["fut3_close"] = lc.groupby(a["ticker"]).shift(-3) - lc
    for k in range(-5, 6):
        a[f"z_lr{k:+d}"] = g["lr"].shift(-k) / a["sig"]
    red = pd.read_parquet(REPO_ROOT / FT[0])[["ticker", "day", "sent_mean_z", "mention_rate_z"]]
    ex = pd.read_parquet(REPO_ROOT / FT[1])[["ticker", "day", "att_spike"]]
    for d in (red, ex):
        d["day"] = pd.to_datetime(d["day"])
    a = a.merge(red, on=["ticker", "day"], how="left", validate="one_to_one").merge(ex, on=["ticker", "day"], how="left", validate="one_to_one")
    for name, path in ALT_SENT.items():
        s = pd.read_parquet(REPO_ROOT / path)[["ticker", "day", "sent_mean_z"]].rename(columns={"sent_mean_z": f"sent_{name}"})
        s["day"] = pd.to_datetime(s["day"])
        a = a.merge(s, on=["ticker", "day"], how="left", validate="one_to_one")
    a = a.rename(columns={"sent_mean_z": "sent", "mention_rate_z": "att"})
    a = a.sort_values(["ticker", "day"]).reset_index(drop=True)
    for c in ("sent", "att", "sent_finbert", "sent_mix", "att_spike"):
        a[f"{c}_lag4"] = a.groupby("ticker", sort=False)[c].shift(4)
    for c in [c for c in a.columns if c.startswith("z_")]:
        a[f"abs_{c}"] = a[c].abs()
    return a.sort_values(["day", "ticker"]).reset_index(drop=True)


def _ic_day(g: pd.DataFrame, x: str, y: str, ctrl_x: str | None = None, ctrl_y: str | None = None) -> float:
    cols = [x, y] + [c for c in (ctrl_x, ctrl_y) if c]
    g = g[cols].dropna()
    if len(g) < MIN_N:
        return np.nan
    rx, ry = g[x].rank().to_numpy(float), g[y].rank().to_numpy(float)
    rx, ry = rx - rx.mean(), ry - ry.mean()

    def resid(r, c):
        rc = g[c].rank().to_numpy(float)
        rc = rc - rc.mean()
        return r - (r @ rc) / (rc @ rc) * rc if rc @ rc > 0 else r
    if ctrl_x:
        rx = resid(rx, ctrl_x)
    if ctrl_y:
        ry = resid(ry, ctrl_y)
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else np.nan


def ic_series(df: pd.DataFrame, x: str, y: str, **kw) -> pd.Series:
    return df.groupby("day").apply(lambda g: _ic_day(g, x, y, **kw), include_groups=False)


def contrast(df: pd.DataFrame, x: str, past: str, fut: str) -> pd.Series:
    """같은 종목 집합(과거·미래가 모두 있는 행)에서 IC(x, past) − IC(x, fut)."""
    d = df.dropna(subset=[x, past, fut])
    return (ic_series(d, x, past) - ic_series(d, x, fut)).dropna()


# ---------- 실행 ----------
def self_test() -> None:
    """가짜 데이터로 SPA 구현 점검: 효과 없는 계열만 있으면 p가 크고, 한 계열에 효과를 넣으면 p가 작아야 한다."""
    rng = np.random.default_rng(1)
    n, K = 866, 150
    common = rng.normal(0, 0.25, (n, 1))
    D0 = 0.5 * common + rng.normal(0, 0.25, (n, K)) - 0.003
    r0 = spa(D0, B=2000)
    D1 = D0.copy()
    D1[:, 7] += 0.08
    r1 = spa(D1, B=2000)
    print(f"  [점검] 효과 없음: SPA p_c {r0['p_spa_c']:.3f} (커야 함)   효과 주입: SPA p_c {r1['p_spa_c']:.4f} (작아야 함), "
          f"주입 계열이 최댓값 {r1['best_idx'] == 7}")
    cov = np.mean([spa(rng.normal(0, 0.3, (300, 20)), B=500, seed=s, level=0.9)["_ub"].min() >= 0 for s in range(60)])
    print(f"  [점검] 동시 90% 상한이 참값 0 을 덮는 비율 {cov:.2f} (0.9 안팎이어야 함)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", type=Path, required=True)
    ap.add_argument("--dry", action="store_true", help="데이터 적재·점검만, 실제 지표는 출력하지 않음")
    ap.add_argument("--out", type=Path, default=PRED_DIR / "round6_closing")
    args = ap.parse_args()
    t0 = time.time()

    D, ic_a, info = load_universe(args.model_a)
    fam = info.pop("family")
    print(f"[A] 조합 {info['n_raw']}개 → A와 같음 {info['n_dropped_same_as_A']}개·중복 제외 후 {info['n_kept']}개, 테스트 {info['n_days']}일, "
          f"벡터화 IC = daily_ic: {info['ic_matches_daily_ic']}, IC 결측(0으로 채움) {info['n_nan_ic']}칸")
    print("    라운드별 조합 수:", pd.Series(fam).value_counts().to_dict())
    ll = load_leadlag(args.model_a)
    ok = ll.dropna(subset=["fut3", "fut3_close"])
    print(f"[B] 행 {len(ll)}, fut3 = 종가 기준 3일 수익률 일치: {bool(np.allclose(ok['fut3'], ok['fut3_close'], atol=1e-6))}, "
          f"감성 결측 {ll['sent'].isna().mean():.1%}, 관심도 결측 {ll['att'].isna().mean():.1%}, σ 결측 {ll['sig'].isna().mean():.1%}")
    if args.dry:
        self_test()
        print(f"dry OK ({time.time() - t0:.0f}s): 지표는 출력하지 않음")
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    days = D.index
    res = {"info": info}

    # ----- A -----
    r = spa(D.to_numpy())
    names = np.array(D.columns)[r["_ok"]]
    combos = pd.DataFrame({"combo": names, "family": [fam[c] for c in names], "d_ic": r["_dbar"], "se": r["_om"] / np.sqrt(len(days)),
                           "ub_sim": r["_ub"]}).sort_values("d_ic", ascending=False)
    combos.to_csv(out / "combos.csv", index=False)
    res["Q1"] = {k: v for k, v in r.items() if not k.startswith("_")}
    res["Q1"]["best_combo"], res["Q1"]["argmax_ub_combo"] = names[r["best_idx"]], names[r["argmax_ub"]]
    rows = [{"scope": "전체", "period": "전체", **{k: v for k, v in r.items() if not k.startswith("_") and "idx" not in k}}]
    for per, mk in (("dev", days <= DEV_END), ("holdout", days > DEV_END)):
        rr = spa(D.loc[mk].to_numpy())
        rows.append({"scope": "전체", "period": per, **{k: v for k, v in rr.items() if not k.startswith("_") and "idx" not in k}})
    for f_ in pd.Series(fam).unique():
        cs = [c for c in D.columns if fam[c] == f_]
        rr = spa(D[cs].to_numpy())
        rows.append({"scope": f_, "period": "전체", **{k: v for k, v in rr.items() if not k.startswith("_") and "idx" not in k}})
    pd.DataFrame(rows).to_csv(out / "spa.csv", index=False)
    avg = ci(D.mean(1).to_numpy())
    cand = D[CANDIDATE].to_numpy()
    cm = boot_means(cand)
    res["secondary_A"] = {"avg_all_combos": avg, "candidate": {"d_ic": float(cand.mean()), "ci90": [float(np.quantile(cm, 0.05)), float(np.quantile(cm, 0.95))],
                          "tost_equiv": bool(np.quantile(cm, 0.95) < DELTA and np.quantile(cm, 0.05) > -DELTA)},
                          "mde80": 2.8 * r["se_median"]}

    # ----- B -----
    q = {}
    for key, x, past, fut in (("Q3", "sent", "z_past3", "z_fut3"), ("Q4", "att", "abs_z_past3", "abs_z_fut3")):
        c = contrast(ll, x, past, fut)
        m, lo, hi = ci(c.to_numpy(), level=1 - ALPHA_PRI)
        d = ll.dropna(subset=[x, past, fut])
        q[key] = {"feature": x, "contrast": m, "ci98.75": [lo, hi], "confirmed": bool(lo > 0), "n_days": int(len(c)),
                  "ic_past": ci(ic_series(d, x, past).dropna().to_numpy()), "ic_fut": ci(ic_series(d, x, fut).dropna().to_numpy()),
                  "partial_react": ci(ic_series(d.dropna(subset=[f"{x}_lag4"]), x, past, ctrl_x=f"{x}_lag4").dropna().to_numpy()),
                  "partial_pred": ci(ic_series(d, x, fut, ctrl_y=past).dropna().to_numpy()),
                  "by_year": {int(y): float(c[c.index.year == y].mean()) for y in sorted(set(c.index.year))}}
    res.update(q)
    prof = []
    for x, absret in (("sent", False), ("att", True), ("sent_finbert", False), ("sent_mix", False), ("att_spike", True)):
        for k in range(-5, 6):
            y = f"{'abs_' if absret else ''}z_lr{k:+d}"
            m, lo, hi = ci(ic_series(ll, x, y).dropna().to_numpy())
            prof.append({"feature": x, "k": k, "target": y, "ic": m, "lo95": lo, "hi95": hi})
    pd.DataFrame(prof).to_csv(out / "leadlag_profile.csv", index=False)
    alt = {}
    for x, absret in (("sent_finbert", False), ("sent_mix", False), ("att_spike", True)):
        p_, f2 = ("abs_z_past3", "abs_z_fut3") if absret else ("z_past3", "z_fut3")
        alt[x] = ci(contrast(ll, x, p_, f2).to_numpy())
    ts = {}
    for x, p_, f2 in (("sent", "z_past3", "z_fut3"), ("att", "abs_z_past3", "abs_z_fut3")):
        per = ll.dropna(subset=[x, p_, f2]).groupby("ticker")
        ts[x] = {"past": float(per.apply(lambda g: g[x].corr(g[p_], method="spearman"), include_groups=False).mean()),
                 "fut": float(per.apply(lambda g: g[x].corr(g[f2], method="spearman"), include_groups=False).mean())}
    res["secondary_B"] = {"alt_sources_contrast": alt, "time_series_spearman": ts}
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float))

    # ----- 출력 -----
    q1 = res["Q1"]
    print(f"\n[Q1] SPA(일관) p = {q1['p_spa_c']:.4f} (l {q1['p_spa_l']:.4f}, u {q1['p_spa_u']:.4f}, RC {q1['p_rc']:.4f}), 조합 {q1['n_models']}개·{q1['n_days']}일"
          f" → {'A를 이기는 조합 있음' if q1['p_spa_c'] < ALPHA_PRI else '어떤 조합도 A보다 낫다고 할 수 없음'}")
    print(f"     최고 조합 {q1['best_combo']} d̄ {q1['best_dbar']:+.4f} (선택 무시 단순 p {q1['p_naive_best']:.4f}), d̄>0 조합 {q1['n_pos']}개")
    print(f"[Q2] 동시 98.75% 상한 UB_max = {q1['ub_max']:+.4f} ({q1['argmax_ub_combo']}), c = {q1['c_sim']:.2f}"
          f" → {'동등(δ 0.02 미만)' if q1['ub_max'] < DELTA else 'δ 0.02 동등은 못 보임'}")
    for key in ("Q3", "Q4"):
        v = q[key]
        print(f"[{key}] {v['feature']}: IC(과거3일) {v['ic_past'][0]:+.4f} [{v['ic_past'][1]:+.4f}, {v['ic_past'][2]:+.4f}]  "
              f"IC(미래3일) {v['ic_fut'][0]:+.4f} [{v['ic_fut'][1]:+.4f}, {v['ic_fut'][2]:+.4f}]")
        print(f"      대비 {v['contrast']:+.4f} [98.75% {v['ci98.75'][0]:+.4f}, {v['ci98.75'][1]:+.4f}] → "
              f"{'확인: 미래보다 과거에 반응' if v['confirmed'] else '확인 안 됨'} ({v['n_days']}일)")
        print(f"      편상관 반응 {v['partial_react'][0]:+.4f} [{v['partial_react'][1]:+.4f}, {v['partial_react'][2]:+.4f}]  "
              f"예측 {v['partial_pred'][0]:+.4f} [{v['partial_pred'][1]:+.4f}, {v['partial_pred'][2]:+.4f}]  연도별 대비 "
              + " ".join(f"{y}:{c:+.3f}" for y, c in v["by_year"].items()))
    print("\n[2차 A] 라운드·구간별 SPA")
    for row in rows:
        print(f"  {row['scope']:6s} {row['period']:7s} 조합 {row['n_models']:3d}  p_c {row['p_spa_c']:.4f}  최고 d̄ {row['best_dbar']:+.4f}  "
              f"UB_max {row['ub_max']:+.4f}  d̄>0 {row['n_pos']}")
    sa = res["secondary_A"]
    print(f"  모든 조합 평균 ΔIC {sa['avg_all_combos'][0]:+.4f} [{sa['avg_all_combos'][1]:+.4f}, {sa['avg_all_combos'][2]:+.4f}]")
    print(f"  최종 후보 ΔIC {sa['candidate']['d_ic']:+.4f} 90% [{sa['candidate']['ci90'][0]:+.4f}, {sa['candidate']['ci90'][1]:+.4f}] "
          f"→ TOST(δ 0.02) {'동등' if sa['candidate']['tost_equiv'] else '동등 못 보임'}")
    print(f"  최소 검출 효과(단일 비교, 검정력 80%) ≈ {sa['mde80']:.4f}")
    print("[2차 B] 래그 프로파일 IC (k<0 과거, k=0 당일, k>0 미래)")
    pf = pd.DataFrame(prof)
    for x in pf["feature"].unique():
        s = pf[pf["feature"] == x]
        print(f"  {x:13s} " + " ".join(f"{k:+d}:{v:+.3f}" for k, v in zip(s["k"], s["ic"])))
    print("  다른 출처 대비:", {k: round(v[0], 4) for k, v in alt.items()}, " 시계열 Spearman:", {k: {a: round(b, 4) for a, b in v.items()} for k, v in ts.items()})
    print(f"\n완료 {time.time() - t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
