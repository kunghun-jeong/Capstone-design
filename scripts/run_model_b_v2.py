"""모델 B 2차 실험: Reddit 감성 출처(FinBERT / SocBERT 헤드) × 모델(Ridge·XGBoost·MLP·RNN·LSTM·GRU·Prophet).

  python scripts/run_model_b_v2.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet \
      --reddit finbert=data/processed/reddit_2021/ticker_day_sentiment.parquet \
      --reddit socbert_tweet=data/processed/reddit_2021_socbert/tweet/ticker_day_sentiment.parquet \
      [--emb data/processed/reddit_2021_socbert/ticker_day_emb.parquet]

평가는 PR #16(experiment.py)과 같은 walk-forward 5블록·purge 3일·날짜별 Spearman IC(t는 n/3 보정)에
ΔIC(최종 − 모델 A 단독)의 블록 부트스트랩 95% 구간을 더한다. 시드가 있는 모델은 시드별 예측을 평균(앙상블)해서 평가하고,
시드별 최종 IC의 표준편차도 함께 적는다. 뉴스 피처 집합은 Reddit 출처와 무관하므로 한 번만 돌린다.
--emb 를 주면 종목·일 평균 SocBERT 임베딩 → (fold 안) PCA → Ridge 로 ε를 직접 학습하는 행(시장 라벨 헤드)을 더한다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import os

# macOS에서 sklearn·xgboost·torch가 각자 OpenMP를 들고 와 스레드 풀이 충돌(간헐적 segfault)한다 → 단일 스레드로 고정.
# 데이터가 1.4만 행이라 속도 손해는 작다.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402,F401  — sklearn·xgboost보다 먼저 불러온다
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_b.experiment import (  # noqa: E402
    build_features, daily_ic, ic_summary, load_dataset, make_models, walk_forward_folds)
from capstone.models.model_b.seq_models import (  # noqa: E402
    block_bootstrap_ci, fit_predict_prophet, fit_predict_rnn, make_windows)

TAB = ["ridge", "xgboost", "mlp"]
SEQ = ["rnn", "lstm", "gru"]


def fold_predict(model: str, feat, cols, folds, seed, X_seq=None, emb=None, n_pca=32) -> np.ndarray:
    pred = np.full(len(feat), np.nan)
    y, days = feat["residual"].to_numpy(), feat["day"].to_numpy()
    for f in folds:
        if model in TAB:
            m = make_models(seed)[model]()
            m.fit(feat.iloc[f.train_idx][cols].to_numpy("float32"), y[f.train_idx])
            pred[f.test_idx] = m.predict(feat.iloc[f.test_idx][cols].to_numpy("float32"))
        elif model in SEQ:
            pred[f.test_idx] = fit_predict_rnn(model, X_seq, y, days, f.train_idx, f.test_idx, seed=seed)
        elif model == "prophet":
            pred[f.test_idx] = fit_predict_prophet(feat, cols, f.train_idx, f.test_idx)
        elif model == "embpca_ridge":
            from sklearn.decomposition import PCA
            from sklearn.linear_model import RidgeCV
            from sklearn.preprocessing import StandardScaler
            E, has = emb
            tr = f.train_idx[has[f.train_idx]]
            sc = StandardScaler().fit(E[tr]); pca = PCA(n_pca, random_state=seed).fit(sc.transform(E[tr]))
            Z = np.where(has[:, None], pca.transform(sc.transform(E)), 0.0)
            Xa = np.hstack([Z, has[:, None].astype(float), feat[cols].to_numpy("float32")])
            m = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(Xa[f.train_idx], y[f.train_idx])
            pred[f.test_idx] = m.predict(Xa[f.test_idx])
    return pred


def evaluate(t: pd.DataFrame, col: str, ic_a: pd.Series, c_sse: float) -> dict:
    t = t.assign(final=t["pred_ret"] + t[col])
    e, fi = daily_ic(t, col, "residual"), daily_ic(t, "final", "real_ret")
    es, fs = ic_summary(e), ic_summary(fi)
    d, lo, hi = block_bootstrap_ci((fi - ic_a.reindex(fi.index)).to_numpy())
    sse = ((t["residual"] - t[col]) ** 2).sum()
    return {"ic_eps": es["ic"], "t_eps": es["t"], "ic_final": fs["ic"], "t_final": fs["t"], "d_ic": d, "d_lo": lo, "d_hi": hi,
            "r2_vs_const": 1 - sse / c_sse}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--reddit", action="append", required=True, help="이름=경로 (여러 번)")
    p.add_argument("--emb", type=Path, default=None)
    p.add_argument("--models", nargs="+", default=TAB + SEQ + ["prophet"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/v2")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, all_preds = [], None
    for vi, spec in enumerate(args.reddit):
        rname, rpath = spec.split("=", 1)
        df = load_dataset(args.model_a, args.news, Path(rpath))
        feat, sets = build_features(df)
        folds = walk_forward_folds(feat["day"])
        test = np.zeros(len(feat), bool)
        for f in folds:
            test[f.test_idx] = True
        const = np.full(len(feat), np.nan)
        for f in folds:
            const[f.test_idx] = feat["residual"].to_numpy()[f.train_idx].mean()
        c_sse = float(((feat["residual"].to_numpy() - const)[test] ** 2).sum())
        base = feat.loc[test, ["day", "ticker", "real_ret", "pred_ret", "residual"]]
        ic_a = daily_ic(base, "pred_ret", "real_ret")
        if all_preds is None:
            all_preds = feat[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy()
            a = ic_summary(ic_a)
            rows.append({"reddit": "-", "features": "(A only)", "model": "chronos-2", "ic_final": a["ic"], "t_final": a["t"], "d_ic": 0.0})
        print(f"[{rname}] {len(feat)}행, 테스트 {int(test.sum())}행", flush=True)

        set_names = (["news"] if vi == 0 else []) + ["reddit", "both"]
        for sname in set_names:
            cols = sets[sname]
            X_seq = make_windows(feat, cols, args.window) if any(m in SEQ for m in args.models) else None
            for model in args.models:
                t0 = time.time()
                seeds = args.seeds if model in ("xgboost", "mlp", *SEQ) else [args.seeds[0]]
                per_seed = [fold_predict(model, feat, cols, folds, s, X_seq) for s in seeds]
                tag = f"{rname if sname != 'news' else '-'}|{sname}|{model}"
                all_preds[tag] = np.mean(per_seed, axis=0)
                t = base.assign(pred=all_preds.loc[test, tag].to_numpy())
                r = evaluate(t, "pred", ic_a, c_sse)
                sd = [ic_summary(daily_ic(base.assign(final=base["pred_ret"] + ps[test]), "final", "real_ret"))["ic"] for ps in per_seed]
                r.update({"reddit": rname if sname != "news" else "-", "features": sname, "model": model,
                          "ic_final_seed_sd": float(np.std(sd)) if len(sd) > 1 else np.nan, "n_seeds": len(seeds)})
                rows.append(r)
                print(f"  {tag:32s} ε IC {r['ic_eps']:+.4f}  최종 IC {r['ic_final']:.4f}  ΔIC {r['d_ic']:+.4f} "
                      f"[{r['d_lo']:+.4f}, {r['d_hi']:+.4f}]  ({time.time() - t0:.0f}s)", flush=True)

        if args.emb is not None and rname == "finbert":
            e = pd.read_parquet(args.emb)
            e["day"] = pd.to_datetime(e["day"])
            m = feat[["ticker", "day"]].merge(e, on=["ticker", "day"], how="left")
            ecols = [c for c in e.columns if c.startswith("e")]
            E = m[ecols].fillna(0).to_numpy(np.float32); has = m["has_emb"].fillna(False).to_numpy(bool)
            for sname, cols in [("emb", []), ("emb+reddit", sets["reddit"])]:
                tag = f"socbert_emb|{sname}|embpca_ridge"
                all_preds[tag] = fold_predict("embpca_ridge", feat, cols, folds, args.seeds[0], emb=(E, has))
                r = evaluate(base.assign(pred=all_preds.loc[test, tag].to_numpy()), "pred", ic_a, c_sse)
                r.update({"reddit": "socbert_emb", "features": sname, "model": "embpca_ridge", "n_seeds": 1})
                rows.append(r)
                print(f"  {tag:32s} ε IC {r['ic_eps']:+.4f}  최종 IC {r['ic_final']:.4f}  ΔIC {r['d_ic']:+.4f} "
                      f"[{r['d_lo']:+.4f}, {r['d_hi']:+.4f}]", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "results.csv", index=False)
    all_preds.to_parquet(args.out_dir / "predictions.parquet", index=False)
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
