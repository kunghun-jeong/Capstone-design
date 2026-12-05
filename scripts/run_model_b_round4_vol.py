"""모델 B 4라운드: "텍스트는 방향이 아니라 크기를 안다" — Reddit 관심도가 모델 A 오차의 크기 |ε|를 예측하는가.

  python scripts/run_model_b_round4_vol.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet

사전 등록(2026-12-05) — 결과를 보기 전에 정했고, 이 파일을 실행 전에 커밋했다. 실행 전에 확인한 것은 열 이름과 결측 여부뿐이다.

배경
  6개 라운드 234개 조합에서 텍스트가 수익률의 "방향"(A 잔차 ε의 부호·순위)을 보완한다는 증거는 없었다.
  반면 관심도(글 수 급증)가 변동성·거래량과 함께 움직인다는 것은 선행 연구(예: Antweiler & Frank 2004)에서
  반복 확인된 관계다. Chronos-2(모델 A)는 가격 이력만 보므로 실적 발표·신제품 같은 예정된 사건이나 갑작스러운
  화제를 모른다. Reddit 언급량은 그런 사건 직전·당일에 늘어난다.
가설
  H1(1차): Reddit 피처는 모델 A 자신의 불확실성(분위수 폭)과 과거 실현 변동성으로 설명되지 않는 |ε|의 횡단면 차이를 예측한다.
  구조는 그대로 A + B다. 다만 B가 ε의 부호 대신 크기를 예측하고, 그 결과로 A의 예측 구간을 보정한다.
설정(감성 출처 = 미세조정 SocBERT ft)
  타깃  y = log(|ε| + 0.001), ε = real_ret − pred_ret
  M0  통제 변수만: a_logw = log(q90 − q10), rv20·rv60 = 과거 3일 수익률 절댓값의 20·60일 평균(log),
      last_abs = 직전 3일 수익률 절댓값(log), ae20 = A의 과거 |ε| 20일 평균(log).
      과거 값은 모두 t−3일에 시작해 t일에 끝난 수익률까지만 쓴다(누수 없음).
  MR  Reddit 피처만: 기존 Reddit 피처 + att_spike, sent_std, sent_disagree, pos_n5, |sent_mean_z|, |sent_d5| (+결측 지표)
  M1  M0 + Reddit
  M2  M0 + Reddit + 뉴스(n_articles_z, n_primary_z, sent_z, sent_z_primary, |sent_z| + 결측 지표)
  모델: ridge, xgboost(make_models 기본값, 시드 0·1·2 평균). 통제 변수가 결측인 초기 행은 학습에서 뺀다.
평가: walk-forward 5블록·purge 3일, dev = 앞 4블록, holdout = 마지막 블록(지난 라운드와 같음).
  변동성 IC = 날짜별 횡단면 Spearman(예측 ŷ, |ε|). ΔIC는 날짜별 차이의 원형 블록 부트스트랩 95% 구간.
1차 지표(하나): XGBoost에서 M1 − M0의 dev 변동성 ΔIC. "개선"은 dev 구간 하한 > 0 이고 holdout ΔIC > 0 일 때만 말한다.
2차 지표(보고만, 판정에 쓰지 않음)
  a. ridge의 M1 − M0, MR 단독 수준, M2 − M1(뉴스의 추가분)
  b. log|ε|의 OOS R²(학습 평균 대비, 시계열+횡단면 모두 포함)
  c. 80% 예측 구간: 중심 pred_ret, 반폭 h = c·exp(ŷ). c는 학습 구간 마지막 126거래일로 split-conformal 보정
     (그 앞 구간에서 따로 학습). 기준선은 A 자신의 (q90 − q10)/2를 같은 방식으로 보정한 구간과 보정 없는 [q10, q90].
     Winkler 구간 점수(α = 0.2, 낮을수록 좋음)·포함률, M1 − M0 차이의 부트스트랩 구간.
  d. 방향과의 연결: 위험 조정 점수 A / exp(ŷ)의 수익률 IC(대 A 단독).
  e. 언급량 급증일(이벤트 행이 하나라도 있는 날, 2라운드 정의)만 본 변동성 ΔIC.
해석 주의: H1이 맞아도 "텍스트가 수익률 방향을 맞힌다"는 뜻은 아니다. 모델 B의 역할이 점 예측 보정에서 불확실성 보정으로 바뀐다.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from capstone.models.model_b.experiment import daily_ic, make_models, walk_forward_folds  # noqa: E402
from capstone.models.model_b.seq_models import block_bootstrap_ci  # noqa: E402
from run_model_b_round1 import load  # noqa: E402

EPS, ALPHA, CAL_DAYS, PURGE, SEEDS = 1e-3, 0.2, 126, 3, [0, 1, 2]
EV_THR, EV_MIN_N = np.log(2), 10
CTRL = ["a_logw", "rv20", "rv60", "last_abs", "ae20"]
RED_EXTRA = ["att_spike", "sent_std", "sent_disagree", "pos_n5", "abs_sent", "abs_d5", "att_spike_na", "sent_std_na", "sent_disagree_na"]
NEWS = ["n_articles_z", "n_primary_z", "sent_z", "sent_z_primary", "abs_news", "n_articles_z_na", "n_primary_z_na", "sent_z_na", "sent_z_primary_na"]
PRIMARY = ("xgboost", "M1", "M0")


def prepare(feat: pd.DataFrame) -> pd.DataFrame:
    f = feat.sort_values(["ticker", "day"]).reset_index(drop=True)
    g = f.groupby("ticker", sort=False)
    ar, ae = g["real_ret"].shift(3).abs(), g["residual"].shift(3).abs()
    roll = lambda s, n: s.groupby(f["ticker"]).transform(lambda x: x.rolling(n, min_periods=n // 2).mean())  # noqa: E731
    f["a_logw"] = np.log(f["pred_q90"] - f["pred_q10"])
    f["rv20"], f["rv60"] = np.log(roll(ar, 20) + EPS), np.log(roll(ar, 60) + EPS)
    f["last_abs"], f["ae20"] = np.log(ar + EPS), np.log(roll(ae, 20) + EPS)
    for c in ("att_spike", "sent_std", "sent_disagree"):
        f[f"{c}_na"] = f[c].isna().astype("float32")
    f["abs_sent"], f["abs_d5"], f["abs_news"] = f["sent_mean_z"].abs(), f["sent_d5"].abs(), f["sent_z"].abs()
    f["ev"] = (f["att_spike"] >= EV_THR) & (f["log_n_scored"] >= np.log1p(EV_MIN_N))
    fill = ["att_spike", "sent_std", "sent_disagree", "pos_n5", "abs_d5"]
    f[fill] = f[fill].fillna(0.0)
    return f.sort_values(["day", "ticker"]).reset_index(drop=True)


def fit_predict(model, X, y, tr, te_list):
    seeds = SEEDS if model == "xgboost" else [0]
    out = [np.zeros(len(te)) for te in te_list]
    for s in seeds:
        m = make_models(s)[model](); m.fit(X[tr], y[tr])
        for i, te in enumerate(te_list):
            out[i] += m.predict(X[te]) / len(seeds)
    return out


def boot(x) -> tuple[float, float, float]:
    return block_bootstrap_ci(np.asarray(x, float))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/round4_vol")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feat, base = load(args.model_a, args.news, "ft")
    f = prepare(feat)
    sets = {"M0": CTRL, "MR": base + RED_EXTRA, "M1": CTRL + base + RED_EXTRA, "M2": CTRL + base + RED_EXTRA + NEWS}
    day, real, a, eps = (f[c].to_numpy() for c in ("day", "real_ret", "pred_ret", "residual"))
    abs_e, y = np.abs(eps), np.log(np.abs(eps) + EPS)
    valid = f[CTRL].notna().all(axis=1).to_numpy()
    half_a = ((f["pred_q90"] - f["pred_q10"]) / 2).to_numpy()
    folds = walk_forward_folds(f["day"])
    test = np.zeros(len(f), bool)
    for fo in folds:
        test[fo.test_idx] = True
    hold = np.zeros(len(f), bool); hold[folds[-1].test_idx] = True
    ev_day = pd.Series(f["ev"].to_numpy()).groupby(day).transform("any").to_numpy()
    periods = {"dev": test & ~hold, "hold": hold, "all": test, "event": test & ev_day}
    assert valid[test].all()

    def winkler(h):
        return 2 * h + (2 / ALPHA) * np.maximum(abs_e - h, 0)

    def daily(vals, mask):
        return pd.Series(vals[mask]).groupby(day[mask]).mean()

    def vic(pred, mask):
        return daily_ic(pd.DataFrame({"day": day[mask], "p": pred[mask], "r": abs_e[mask]}), "p", "r")

    def ric(score, mask):
        return daily_ic(pd.DataFrame({"day": day[mask], "p": score[mask], "r": real[mask]}), "p", "r")

    # A 기준선 구간(같은 split-conformal 보정)
    h_a = np.full(len(f), np.nan)
    for fo in folds:
        ud = np.sort(np.unique(day[fo.train_idx]))
        cal = fo.train_idx[np.isin(day[fo.train_idx], ud[-CAL_DAYS:])]
        r = abs_e[cal] / half_a[cal]
        c = np.quantile(r, min(np.ceil((len(r) + 1) * (1 - ALPHA)) / len(r), 1.0))
        h_a[fo.test_idx] = c * half_a[fo.test_idx]
    preds = f[["day", "ticker", "real_ret", "pred_ret", "residual", "pred_q10", "pred_q90"]].copy()
    preds["h_A"] = h_a
    rows = []
    raw_cov = {k: float(((real >= f["pred_q10"].to_numpy()) & (real <= f["pred_q90"].to_numpy()))[m].mean()) for k, m in periods.items()}
    r = {"model": "A", "set": "A interval"}
    for k, m in periods.items():
        r[f"wk_{k}"] = float(winkler(h_a)[m].mean()); r[f"cov_{k}"] = float((abs_e <= h_a)[m].mean()); r[f"rawcov_{k}"] = raw_cov[k]
        r[f"ric_{k}"] = float(ric(a, m).mean())
    rows.append(r)
    print(f"A 구간: 보정 없는 [q10,q90] 포함률 all {raw_cov['all']:.3f} / 보정 후 {r['cov_all']:.3f}, Winkler all {r['wk_all']:.4f}", flush=True)

    store = {}
    for model in ("ridge", "xgboost"):
        for sname, cols in sets.items():
            t0 = time.time()
            X = f[cols].to_numpy("float32")
            yhat, ybar, h = (np.full(len(f), np.nan) for _ in range(3))
            for fo in folds:
                tr = fo.train_idx[valid[fo.train_idx]]
                yhat[fo.test_idx] = fit_predict(model, X, y, tr, [fo.test_idx])[0]
                ybar[fo.test_idx] = y[tr].mean()
                ud = np.sort(np.unique(day[tr]))
                cal = tr[np.isin(day[tr], ud[-CAL_DAYS:])]
                fit = tr[np.isin(day[tr], ud[: -CAL_DAYS - PURGE])]
                pc, pt = fit_predict(model, X, y, fit, [cal, fo.test_idx])
                rr = abs_e[cal] / np.exp(pc)
                c = np.quantile(rr, min(np.ceil((len(rr) + 1) * (1 - ALPHA)) / len(rr), 1.0))
                h[fo.test_idx] = c * np.exp(pt)
            store[(model, sname)] = (yhat, h)
            preds[f"{model}|{sname}|yhat"], preds[f"{model}|{sname}|h"] = yhat, h
            r = {"model": model, "set": sname}
            for k, m in periods.items():
                r[f"vic_{k}"] = float(vic(yhat, m).mean())
                r[f"r2_{k}"] = float(1 - ((y - yhat) ** 2)[m].sum() / ((y - ybar) ** 2)[m].sum())
                r[f"wk_{k}"] = float(winkler(h)[m].mean()); r[f"cov_{k}"] = float((abs_e <= h)[m].mean())
                adj = a / np.exp(yhat)
                ra = ric(adj, m); r[f"ric_{k}"] = float(ra.mean())
                r[f"dric_{k}"], r[f"dric_lo_{k}"], r[f"dric_hi_{k}"] = boot(ra - ric(a, m).reindex(ra.index))
                dw = daily(winkler(h), m) - daily(winkler(h_a), m)
                r[f"dwkA_{k}"], r[f"dwkA_lo_{k}"], r[f"dwkA_hi_{k}"] = boot(dw)
            if sname != "M0":
                for ref in (["M0"] if sname != "M2" else ["M0", "M1"]):
                    ry, rh = store[(model, ref)]
                    for k, m in periods.items():
                        v1, v0 = vic(yhat, m), vic(ry, m)
                        r[f"dvic_{ref}_{k}"], r[f"dvic_{ref}_lo_{k}"], r[f"dvic_{ref}_hi_{k}"] = boot(v1 - v0.reindex(v1.index))
                        dw = daily(winkler(h), m) - daily(winkler(rh), m)
                        r[f"dwk_{ref}_{k}"], r[f"dwk_{ref}_lo_{k}"], r[f"dwk_{ref}_hi_{k}"] = boot(dw)
            rows.append(r)
            msg = f"  {model:7s} {sname}: 변동성 IC dev {r['vic_dev']:.4f} hold {r['vic_hold']:.4f} all {r['vic_all']:.4f}  R² all {r['r2_all']:+.4f}  " \
                  f"구간 Winkler {r['wk_all']:.4f}(포함 {r['cov_all']:.3f})  A/σ̂ 수익률 ΔIC {r['dric_all']:+.4f}"
            if sname != "M0":
                msg += f"\n           vs M0 변동성 ΔIC dev {r['dvic_M0_dev']:+.4f} [{r['dvic_M0_lo_dev']:+.4f},{r['dvic_M0_hi_dev']:+.4f}] " \
                       f"hold {r['dvic_M0_hold']:+.4f} [{r['dvic_M0_lo_hold']:+.4f},{r['dvic_M0_hi_hold']:+.4f}] 이벤트일 {r['dvic_M0_event']:+.4f}" \
                       f"  Winkler Δ all {r['dwk_M0_all']:+.5f} [{r['dwk_M0_lo_all']:+.5f},{r['dwk_M0_hi_all']:+.5f}]"
            print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    m, s1, s0 = PRIMARY
    r = res[(res.model == m) & (res.set == s1)].iloc[0]
    ok = r[f"dvic_{s0}_lo_dev"] > 0 and r[f"dvic_{s0}_hold"] > 0
    print(f"\n[1차 지표] {m} {s1} − {s0} 변동성 ΔIC dev {r[f'dvic_{s0}_dev']:+.4f} [{r[f'dvic_{s0}_lo_dev']:+.4f},{r[f'dvic_{s0}_hi_dev']:+.4f}] "
          f"→ holdout {r[f'dvic_{s0}_hold']:+.4f} [{r[f'dvic_{s0}_lo_hold']:+.4f},{r[f'dvic_{s0}_hi_hold']:+.4f}] → {'개선' if ok else '개선 아님'}")


if __name__ == "__main__":
    main()
