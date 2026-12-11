"""모델 B 시간 흐름 실험 실행기 (S2: 대조군).

  python scripts/run_model_b_temporal.py --model-a exp1_chronos2_H3.csv \
      --news news_full.parquet --reddit reddit_full.parquet --out-dir data/processed/model_b/temporal

입력의 news/reddit parquet은 글 단위 (ticker, day, sent_score) 열만 쓴다(원문 열은 읽지 않는다).
결과 표(results_s2.csv)에는 집계 지표만 있다. 예측 행렬(eps_hat_s2.npz)은 data/ 아래에 두고 커밋하지 않는다.

대조군 (KBS 2021 실험 1의 비교 구조를 따름)
  - lastday       : 당일 특징만 (논문 'M18 시점만' 대응)
  - flatten{k}    : 최근 k일 특징을 펼쳐 한 벡터로 (논문 'Flatten-FFNN' 대응)
  - handcrafted   : 최근 1·3·5·10일 감성, 언급량 급증, 감성 변화
  - ticker        : 티커 원핫만 (텍스트 없이 종목별 평균 ε만 맞추는 효과 확인)
  - *+ticker      : 텍스트 특징 + 티커 원핫. BiLSTM도 티커를 정적 입력으로 받으므로 텍스트 효과는 이것들 및
                    'ticker'와 비교해 판단한다(티커만으로 ΔIC ≈ +0.011이 나온다).
모델: ridge, xgb, mlp(=FFNN 대응). 하이퍼파라미터는 학습 구간 안에서만 고른다.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from capstone.models.model_b import temporal as tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--news", required=True)
    ap.add_argument("--reddit", required=True)
    ap.add_argument("--out-dir", default="data/processed/model_b/temporal")
    ap.add_argument("--start", default="2021-01-04")
    ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--models", default="ridge,xgb,mlp")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--only", default="", help="이 특징 집합만 실행 (쉼표 구분)")
    ap.add_argument("--tag", default="s2")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = tp.load_panel(args.model_a, args.start, args.end)
    cols = ["ticker", "day", "sent_score"]
    sources = {"news": tp.daily_source(pd.read_parquet(args.news, columns=cols), panel),
               "red": tp.daily_source(pd.read_parquet(args.reddit, columns=cols), panel)}
    x, xnames = tp.daily_tensor(sources)
    hc, hcnames = tp.handcrafted(sources)
    d, t = panel.eps.shape
    feats = {"lastday": x, "handcrafted": hc, "ticker": np.broadcast_to(np.eye(t), (d, t, t)).copy()}
    eye = feats["ticker"]
    feats["lastday+ticker"] = np.concatenate([x, eye], axis=-1)       # BiLSTM과 같은 정보(텍스트 + 티커)의 표 모델
    feats["handcrafted+ticker"] = np.concatenate([hc, eye], axis=-1)
    if args.only:
        feats = {k: v for k, v in feats.items() if k in args.only.split(",")}
    for k in (map(int, args.ks.split(",")) if args.ks else []):
        feats[f"flatten{k}"] = tp.sequences(x, k).reshape(d, t, -1)
    folds = tp.walk_forward(d)

    rows, preds = [], {}
    zero = np.where(np.isnan(panel.eps), np.nan, 0.0)
    a_only = tp.evaluate(panel, zero, folds)
    rows.append({"features": "(A only)", "model": "chronos-2", **{k: a_only[k] for k in ("ic_final", "t_final", "n_test_days")}})
    for fname, z in feats.items():
        for m in args.models.split(","):
            t0 = time.time()
            eps_hat = tp.run_method(panel, z, tp.tabular_method(m), folds)
            r = tp.evaluate(panel, eps_hat, folds)
            rows.append({"features": fname, "model": m, "n_feats": z.shape[-1], **r, "sec": round(time.time() - t0, 1)})
            preds[f"{fname}__{m}"] = eps_hat
            print(f"{fname:12s} {m:6s} ic_eps={r['ic_eps']:+.4f} dIC={r['d_ic']:+.4f} [{r['d_lo']:+.4f},{r['d_hi']:+.4f}] "
                  f"r2c={r['r2_vs_const']:+.4f} ({rows[-1]['sec']}s)", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / f"results_{args.tag}.csv", index=False)
    np.savez_compressed(out / f"eps_hat_{args.tag}.npz", **preds)
    (out / f"run_{args.tag}.json").write_text(json.dumps({"args": vars(args), "daily_features": xnames, "handcrafted": hcnames,
                                                  "n_days": int(d), "tickers": panel.tickers.tolist(),
                                                  "folds": [[int(tr.max()) if len(tr) else -1, int(te.min()), int(te.max())] for tr, te in folds]},
                                                 ensure_ascii=False, indent=1))
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
