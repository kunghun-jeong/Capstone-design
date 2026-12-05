"""모델 B 마무리 라운드: 순위 손실(C2)·모델 앙상블(C4)·감성 출처 앙상블(B5)과 보조 지표(E3).

  python scripts/run_model_b_final_round.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet

사전에 정한 비교(12행):
  피처   single = 기존 Reddit 피처(FinBERT, 2차 실험과 같음)
         ens3   = 언급량 피처 + FinBERT·SocBERT-tweet·SocBERT-mix 세 출처의 감성 피처를 모두 넣음(B5)
  모델   ridge, xgboost(시드 3개 평균)            — 타깃 ε
         xgb_rank  XGBRanker rank:pairwise, 그룹 = 날짜, 라벨 = 그날 ε 순위(0~9)  (C2)
         ens       ridge·xgboost 예측의 날짜별 순위 평균                           (C4)
  결합   plus = A + B̂ (ridge·xgboost만), rank = 순위(A) + w·순위(B̂) (w는 1라운드처럼 학습 구간 내부 walk-forward로 선택)
평가는 1라운드와 같다(dev = 앞 4블록, holdout = 마지막 블록, ΔIC 블록 부트스트랩).
보조 지표(E3, 전체 테스트): 매일 최종 예측 상위 3종목 − 하위 3종목의 3일 수익률. 겹치지 않게 3거래일마다 하나씩 써서
평균(%), 연율 샤프(√(252/3)), 양수 비율을 낸다. 모델 A 단독도 같은 방식으로 낸다.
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

from capstone.models.model_b.experiment import build_features, load_dataset, make_models, walk_forward_folds  # noqa: E402
from run_model_b_round1 import WS, day_rank, mean_ic, summarize  # noqa: E402

SENT_SRC = {
    "finbert": "data/processed/reddit_2021/ticker_day_sentiment.parquet",
    "tweet": "data/processed/reddit_2021_socbert/tweet/ticker_day_sentiment.parquet",
    "mix": "data/processed/reddit_2021_socbert/mix/ticker_day_sentiment.parquet",
}
SENT_COLS = ["sent_mean_z", "mention_x_sent_z", "sent_mean_z_na"]
SEEDS = [0, 1, 2]


def load(model_a: Path, news: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    feat, sets = build_features(load_dataset(model_a, news, REPO_ROOT / SENT_SRC["finbert"]))
    ens = [c for c in sets["reddit"] if c not in SENT_COLS]
    for name, path in SENT_SRC.items():
        f, _ = build_features(load_dataset(model_a, news, REPO_ROOT / path))
        assert (f["day"].to_numpy() == feat["day"].to_numpy()).all() and (f["ticker"].to_numpy() == feat["ticker"].to_numpy()).all()
        for c in SENT_COLS:
            feat[f"{c}__{name}"] = f[c].to_numpy()
            ens.append(f"{c}__{name}")
    return feat, {"single": sets["reddit"], "ens3": ens}


def fit_predict(model: str, X, y, day, tr, te) -> np.ndarray:
    if model == "ens":
        r = fit_predict("ridge", X, y, day, tr, te)
        x = fit_predict("xgboost", X, y, day, tr, te)
        return (day_rank(day[te], r) + day_rank(day[te], x)) / 2
    if model == "ridge":
        m = make_models(0)["ridge"](); m.fit(X[tr], y[tr]); return m.predict(X[te])
    out = []
    for s in SEEDS:
        if model == "xgboost":
            m = make_models(s)["xgboost"](); m.fit(X[tr], y[tr])
        else:
            from xgboost import XGBRanker
            rel = pd.Series(y[tr]).groupby(day[tr]).rank(method="first").to_numpy() - 1
            qid = pd.factorize(day[tr])[0]
            m = XGBRanker(objective="rank:pairwise", n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.7,
                          colsample_bytree=0.8, min_child_weight=5, reg_lambda=10.0, random_state=s, n_jobs=1)
            m.fit(X[tr], rel, qid=qid)
        out.append(m.predict(X[te]))
    return np.mean(out, axis=0)


def inner_w(model, X, y, feat, tr, purge=3, n_blocks=3) -> float:
    day, real, a = feat["day"].to_numpy(), feat["real_ret"].to_numpy(), feat["pred_ret"].to_numpy()
    ud = np.sort(np.unique(day[tr]))
    edges = np.linspace(len(ud) // 2, len(ud), n_blocks + 1).astype(int)
    idx, pred = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        fi = tr[np.isin(day[tr], ud[: max(lo - purge, 1)])]
        vi = tr[np.isin(day[tr], ud[lo:hi])]
        idx.append(vi); pred.append(fit_predict(model, X, y, day, fi, vi))
    vi, b = np.concatenate(idx), np.concatenate(pred)
    d = day[vi]
    return max(WS, key=lambda k: mean_ic(d, day_rank(d, a[vi]) + k * day_rank(d, b), real[vi]))


def long_short(day, score, real, mask, k=3) -> dict:
    f = pd.DataFrame({"day": day[mask], "s": score[mask], "r": real[mask]})
    def one(g):
        g = g.sort_values("s")
        return g["r"].iloc[-k:].mean() - g["r"].iloc[:k].mean()
    ls = f.groupby("day").apply(one, include_groups=False).iloc[::3]
    return {"ls_mean_pct": 100 * ls.mean(), "ls_sharpe": ls.mean() / ls.std() * np.sqrt(252 / 3), "ls_hit": (ls > 0).mean(), "ls_n": len(ls)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/final_round")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feat, fsets = load(args.model_a, args.news)
    folds = walk_forward_folds(feat["day"])
    day, real, a, y = (feat[c].to_numpy() for c in ("day", "real_ret", "pred_ret", "residual"))
    test = np.zeros(len(feat), bool)
    for f in folds:
        test[f.test_idx] = True
    hold = np.zeros(len(feat), bool); hold[folds[-1].test_idx] = True
    masks = {"dev": test & ~hold, "hold": hold, "all": test}

    rows, choices = [], []
    r = {"features": "-", "model": "A only", "blend": "-"}
    for k, m in masks.items():
        s = summarize(day, a, a, real, m); r.update({f"ic_{k}": s["ic"]})
    r.update(long_short(day, a, real, test)); rows.append(r)
    print(f"A 단독  IC dev {r['ic_dev']:.4f} hold {r['ic_hold']:.4f} all {r['ic_all']:.4f}  "
          f"롱숏 {r['ls_mean_pct']:+.3f}%  샤프 {r['ls_sharpe']:+.2f}  양수 {r['ls_hit']:.3f} (n {r['ls_n']})", flush=True)
    preds = feat[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy()

    for fname, cols in fsets.items():
        X = feat[cols].to_numpy("float32")
        for model in ["ridge", "xgboost", "xgb_rank", "ens"]:
            t0 = time.time()
            b = np.full(len(feat), np.nan)
            fin = {"rank": np.full(len(feat), np.nan)}
            if model in ("ridge", "xgboost"):
                fin["plus"] = np.full(len(feat), np.nan)
            for fi, f in enumerate(folds):
                w = inner_w(model, X, y, feat, f.train_idx)
                te = f.test_idx
                b[te] = fit_predict(model, X, y, day, f.train_idx, te)
                fin["rank"][te] = day_rank(day[te], a[te]) + w * day_rank(day[te], b[te])
                if "plus" in fin:
                    fin["plus"][te] = a[te] + b[te]
                choices.append({"features": fname, "model": model, "fold": fi, "w": w})
            ic_b = mean_ic(day[test], b[test], real[test])
            for blend, fv in fin.items():
                tag = f"{fname}|{model}|{blend}"
                preds[tag] = fv
                r = {"features": fname, "model": model, "blend": blend, "ic_b_vs_real": ic_b}
                for k, m in masks.items():
                    s = summarize(day, fv, a, real, m)
                    r.update({f"ic_{k}": s["ic"], f"d_{k}": s["d"], f"lo_{k}": s["lo"], f"hi_{k}": s["hi"]})
                r.update(long_short(day, fv, real, test))
                rows.append(r)
                print(f"  {tag:24s} dev ΔIC {r['d_dev']:+.4f} [{r['lo_dev']:+.4f},{r['hi_dev']:+.4f}]  hold ΔIC {r['d_hold']:+.4f}  "
                      f"all IC {r['ic_all']:.4f} ΔIC {r['d_all']:+.4f} [{r['lo_all']:+.4f},{r['hi_all']:+.4f}]  "
                      f"롱숏 {r['ls_mean_pct']:+.3f}% 샤프 {r['ls_sharpe']:+.2f}", flush=True)
            print(f"    ({time.time() - t0:.0f}s, B̂ 단독 IC {ic_b:+.4f}, w={[c['w'] for c in choices[-5:]]})", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    pd.DataFrame(choices).to_csv(args.out_dir / "choices.csv", index=False)
    preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    cand = res[res["model"] != "A only"].sort_values("d_dev", ascending=False)
    best = cand.iloc[0]
    print(f"\ndev 최고: {best['features']}|{best['model']}|{best['blend']}  dev ΔIC {best['d_dev']:+.4f} → holdout ΔIC {best['d_hold']:+.4f} "
          f"[{best['lo_hold']:+.4f},{best['hi_hold']:+.4f}]")


if __name__ == "__main__":
    main()
