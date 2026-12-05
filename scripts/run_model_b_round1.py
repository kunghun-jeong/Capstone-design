"""모델 B 1라운드: 학습 목표·결합 방식·추가 피처를 바꿔 A + B의 최종 IC가 오르는지 본다.

  python scripts/run_model_b_round1.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet

사전에 정한 비교(설정 R0~R4 × 감성 출처 finbert/mix × 모델 ridge/xgboost × 결합 3종):
  R0  타깃 ε 그대로, 기존 Reddit 피처(수준값)                — 2차 실험 재현용 기준
  R1  타깃 ε를 날짜별로 평균 제거(횡단면), 피처도 날짜별 z    — IC가 보는 것만 학습
  R2  R1 + 추가 피처(변화·놀람·의견 분산·포지션)
  R3  R2 + 모델 A 불확실성 피처(q90−q10 상대 폭, 그날 평균 폭의 평소 대비)
  R4  R3에서 타깃을 real − β·A (β는 학습 구간 횡단면 회귀)로, 결합도 β·A 기준
결합: plus = A + B̂ / lam = A + λ·B̂ / rank = rank(A) + w·rank(B̂) (날짜별 백분위 순위).
λ·w는 각 fold 학습 구간 안의 내부 walk-forward(학습 구간 뒤쪽 50%를 3블록)로만 고른다 → 테스트 정보 없음.

평가: walk-forward 5블록·purge 3일은 2차 실험과 같다. 앞 4블록(2023-04-19~2026-01-21)을 dev로 보고 설정을 고르며,
마지막 블록(2026-01-22~2026-09-30)은 dev 최고 설정 확인용 holdout으로 따로 적는다.
ΔIC = 최종 IC − A 단독 IC(같은 날짜), 원형 블록 부트스트랩(블록 5, 2000회) 95% 구간.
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

from capstone.models.model_b.experiment import (  # noqa: E402
    build_features, daily_ic, ic_summary, load_dataset, make_models, walk_forward_folds)
from capstone.models.model_b.seq_models import block_bootstrap_ci  # noqa: E402

SOURCES = {
    "finbert": ("data/processed/reddit_2021/ticker_day_sentiment.parquet", "data/processed/reddit_2021_extra/finbert.parquet"),
    "mix": ("data/processed/reddit_2021_socbert/mix/ticker_day_sentiment.parquet", "data/processed/reddit_2021_extra/mix.parquet"),
    "ft": ("data/processed/reddit_2021_socbert/ft/ticker_day_sentiment.parquet", "data/processed/reddit_2021_extra/ft.parquet"),
}
EXTRA = ["sent_d5", "sent_ewm5", "att_spike", "sent_std", "sent_disagree", "pos_net5", "pos_n5"]
UNC_CS = ["a_width_rel"]          # 종목마다 다른 값 → 날짜별 z
UNC_DAY = ["a_width_day"]         # 그날 전체에 같은 값 → z 하지 않음(트리가 다른 피처와의 상호작용으로 쓴다)
CONFIGS = {
    "R0": dict(target="raw", feats="base", cs=False),
    "R1": dict(target="cs", feats="base", cs=True),
    "R2": dict(target="cs", feats="extra", cs=True),
    "R3": dict(target="cs", feats="unc", cs=True),
    "R4": dict(target="beta", feats="unc", cs=True),
}
LAMS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
WS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
XGB_SEEDS = [0, 1, 2]


def cs_z(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = frame.groupby("day")[cols]
    z = (frame[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return z.fillna(0.0).clip(-3, 3)


def day_rank(day: np.ndarray, x: np.ndarray) -> np.ndarray:
    return pd.Series(x).groupby(day).rank(pct=True).to_numpy()


def mean_ic(day: np.ndarray, pred: np.ndarray, real: np.ndarray) -> float:
    f = pd.DataFrame({"day": day, "p": pred, "r": real})
    return float(daily_ic(f, "p", "r").mean())


def load(model_a: Path, news: Path, source: str) -> tuple[pd.DataFrame, list[str]]:
    td_path, extra_path = SOURCES[source]
    df = load_dataset(model_a, news, REPO_ROOT / td_path)
    feat, sets = build_features(df)
    a = pd.read_csv(model_a, parse_dates=["date"]).rename(columns={"date": "day"})
    a["ticker"] = a["ticker"].replace({"GOOG": "GOOGL"})
    feat = feat.merge(a[["day", "ticker", "pred_q10", "pred_q90"]], on=["day", "ticker"], how="left", validate="one_to_one")
    ex = pd.read_parquet(REPO_ROOT / extra_path)
    ex["day"] = pd.to_datetime(ex["day"])
    feat = feat.merge(ex, on=["ticker", "day"], how="left", validate="one_to_one")
    w = feat["pred_q90"] - feat["pred_q10"]
    feat["a_width_rel"] = w / w.groupby(feat["day"]).transform("mean") - 1
    dw = np.log(w.groupby(feat["day"]).mean())
    feat["a_width_day"] = feat["day"].map(dw - dw.shift(1).rolling(60, min_periods=20).mean()).fillna(0.0)
    return feat, sets["reddit"]


def design(feat: pd.DataFrame, base: list[str], cfg: dict) -> np.ndarray:
    cols = base + (EXTRA if cfg["feats"] in ("extra", "unc") else []) + (UNC_CS if cfg["feats"] == "unc" else [])
    if cfg["cs"]:
        X = cs_z(feat, cols)
    else:
        X = feat[cols].fillna(0.0)
    if cfg["feats"] == "unc":
        X = pd.concat([X, feat[UNC_DAY]], axis=1)
    return X.to_numpy("float32")


def target(feat: pd.DataFrame, cfg: dict, beta: float) -> np.ndarray:
    if cfg["target"] == "raw":
        return feat["residual"].to_numpy()
    y = feat["real_ret"] - beta * feat["pred_ret"] if cfg["target"] == "beta" else feat["residual"]
    return (y - y.groupby(feat["day"]).transform("mean")).to_numpy()


def fit_beta(feat: pd.DataFrame, idx: np.ndarray) -> float:
    f = feat.iloc[idx]
    r = f["real_ret"] - f.groupby("day")["real_ret"].transform("mean")
    p = f["pred_ret"] - f.groupby("day")["pred_ret"].transform("mean")
    return float((r * p).sum() / (p * p).sum())


def fit_predict(model: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    seeds = XGB_SEEDS if model == "xgboost" else [0]
    out = []
    for s in seeds:
        m = make_models(s)[model]()
        m.fit(X[tr], y[tr])
        out.append(m.predict(X[te]))
    return np.mean(out, axis=0)


def inner_choose(model, X, y, feat, tr, a_base, purge=3, n_blocks=3):
    """학습 구간 뒤쪽 50%를 3블록 walk-forward로 예측해 λ·w를 고른다."""
    days = feat["day"].to_numpy()
    ud = np.sort(np.unique(days[tr]))
    edges = np.linspace(len(ud) // 2, len(ud), n_blocks + 1).astype(int)
    idx, pred = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        fit_days, val_days = ud[: max(lo - purge, 1)], ud[lo:hi]
        fi, vi = tr[np.isin(days[tr], fit_days)], tr[np.isin(days[tr], val_days)]
        idx.append(vi); pred.append(fit_predict(model, X, y, fi, vi))
    vi, b = np.concatenate(idx), np.concatenate(pred)
    d, real, a = days[vi], feat["real_ret"].to_numpy()[vi], a_base[vi]
    lam = max(LAMS, key=lambda l: mean_ic(d, a + l * b, real))
    w = max(WS, key=lambda k: mean_ic(d, day_rank(d, a) + k * day_rank(d, b), real))
    return lam, w


def summarize(day, final, a_only, real, mask) -> dict:
    f = pd.DataFrame({"day": day[mask], "f": final[mask], "a": a_only[mask], "r": real[mask]})
    icf, ica = daily_ic(f, "f", "r"), daily_ic(f, "a", "r")
    d, lo, hi = block_bootstrap_ci((icf - ica.reindex(icf.index)).to_numpy())
    return {"ic": ic_summary(icf)["ic"], "t": ic_summary(icf)["t"], "d": d, "lo": lo, "hi": hi}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--sources", nargs="+", default=list(SOURCES))
    p.add_argument("--configs", nargs="+", default=list(CONFIGS))
    p.add_argument("--models", nargs="+", default=["ridge", "xgboost"])
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/round1")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, preds, choices = [], None, []
    for src in args.sources:
        feat, base = load(args.model_a, args.news, src)
        folds = walk_forward_folds(feat["day"])
        day, real, a = feat["day"].to_numpy(), feat["real_ret"].to_numpy(), feat["pred_ret"].to_numpy()
        test = np.zeros(len(feat), bool)
        for f in folds:
            test[f.test_idx] = True
        hold = np.zeros(len(feat), bool); hold[folds[-1].test_idx] = True
        masks = {"dev": test & ~hold, "hold": hold, "all": test}
        if preds is None:
            preds = feat[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy()
            r = {"source": "-", "config": "A only", "model": "chronos-2", "blend": "-"}
            for k, m in masks.items():
                s = summarize(day, a, a, real, m); r.update({f"ic_{k}": s["ic"], f"t_{k}": s["t"]})
            rows.append(r)
            print(f"테스트 {int(test.sum())}행 (dev {int(masks['dev'].sum())}, holdout {int(hold.sum())})  "
                  f"A IC dev {r['ic_dev']:.4f} / hold {r['ic_hold']:.4f} / all {r['ic_all']:.4f}", flush=True)

        for cname in args.configs:
            cfg = CONFIGS[cname]
            X = design(feat, base, cfg)
            for model in args.models:
                t0 = time.time()
                b = np.full(len(feat), np.nan)
                fin = {k: np.full(len(feat), np.nan) for k in ("plus", "lam", "rank")}
                for fi, f in enumerate(folds):
                    beta = fit_beta(feat, f.train_idx) if cfg["target"] == "beta" else 1.0
                    y = target(feat, cfg, beta)
                    a_base = beta * a
                    lam, w = inner_choose(model, X, y, feat, f.train_idx, a_base)
                    bt = fit_predict(model, X, y, f.train_idx, f.test_idx)
                    te = f.test_idx
                    b[te] = bt
                    fin["plus"][te] = a_base[te] + bt
                    fin["lam"][te] = a_base[te] + lam * bt
                    fin["rank"][te] = day_rank(day[te], a[te]) + w * day_rank(day[te], bt)
                    choices.append({"source": src, "config": cname, "model": model, "fold": fi, "beta": beta, "lam": lam, "w": w})
                eps_cs = feat["residual"] - feat.groupby("day")["residual"].transform("mean")
                ic_eps = mean_ic(day[test], b[test], eps_cs.to_numpy()[test])
                for blend, fv in fin.items():
                    tag = f"{src}|{cname}|{model}|{blend}"
                    preds[tag] = fv
                    r = {"source": src, "config": cname, "model": model, "blend": blend, "ic_eps_cs": ic_eps}
                    for k, m in masks.items():
                        s = summarize(day, fv, a, real, m)
                        r.update({f"ic_{k}": s["ic"], f"t_{k}": s["t"], f"d_{k}": s["d"], f"lo_{k}": s["lo"], f"hi_{k}": s["hi"]})
                    rows.append(r)
                    print(f"  {tag:30s} dev ΔIC {r['d_dev']:+.4f} [{r['lo_dev']:+.4f},{r['hi_dev']:+.4f}]  "
                          f"hold ΔIC {r['d_hold']:+.4f}  all IC {r['ic_all']:.4f} ΔIC {r['d_all']:+.4f} [{r['lo_all']:+.4f},{r['hi_all']:+.4f}]",
                          flush=True)
                print(f"    ({time.time() - t0:.0f}s, ε_cs IC {ic_eps:+.4f})", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    pd.DataFrame(choices).to_csv(args.out_dir / "choices.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    cand = res[res["config"] != "A only"].sort_values("d_dev", ascending=False)
    best = cand.iloc[0]
    print(f"\ndev 최고: {best['source']}|{best['config']}|{best['model']}|{best['blend']}  dev ΔIC {best['d_dev']:+.4f} "
          f"[{best['lo_dev']:+.4f},{best['hi_dev']:+.4f}] → holdout ΔIC {best['d_hold']:+.4f} [{best['lo_hold']:+.4f},{best['hi_hold']:+.4f}]")


if __name__ == "__main__":
    main()
