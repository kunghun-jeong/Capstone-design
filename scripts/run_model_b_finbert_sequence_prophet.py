"""모델 B 실행기: FinBERT 감성 피처 11개로 RNN·LSTM·GRU·Prophet(+ Ridge·XGBoost·MLP 기준선)이 ε를 예측.

  python scripts/run_model_b_finbert_sequence_prophet.py --model-a modelA_full.csv
  python scripts/run_model_b_finbert_sequence_prophet.py --model-a modelA_full.csv --no-search      # 탐색 없이 BASE_HP만
  python scripts/run_model_b_finbert_sequence_prophet.py --model-a modelA_full.csv --models lstm prophet_flat
  python scripts/run_model_b_finbert_sequence_prophet.py --model-a modelA_full.csv --smoke          # 흐름 점검(fold 1개·시드 1개·5 epoch)

계산은 src/capstone/models/model_b/finbert_sequence_prophet.py, 원래 노트북은 notebooks/modelB_finbert_sequence_prophet.ipynb.
입력 기본값은 전처리 파이프라인 산출물이다(뉴스 scripts/score_news_sentiment.py, Reddit scripts/score_reddit_sentiment.py).

출력: <out-dir>/<tag>/ (data/ 아래라 커밋되지 않음. 원문 없음)
  des_input.parquet   DES 입력용. inputs, day, ticker, fold, model, seed, eps_hat, r_hat, lo80, hi80
                      seed −1 = 시드 평균(모든 모델), 0… = 시드별(rnn·lstm·gru만) → 쓸 때는 seed == -1로 거를 것
  final_preds.parquet 최종 예측 수익률(시드 평균만). inputs, day, ticker, fold, model, pred_ret, eps_hat, r_hat(= pred_ret + eps_hat)
  summary.csv         입력×모델 전체 테스트 구간 지표(IC, ΔIC와 95% 구간, R² 등)
  per_fold.csv        fold별 지표
  compare.csv         짝지은 IC 차이(같은 입력의 기준선 대비, 소스 추가, Prophet vs 종목별 평균 ε)
  criteria.csv        사전 등록한 성공 기준 판정
  search_log.csv      입력·모델·fold별 선택 하이퍼파라미터, 검증 IC, 진단(best_epoch, clip_frac, tanh_sat, std_ratio)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_b import finbert_sequence_prophet as fsp  # noqa: E402

SOURCE_CHOICES = {"reddit": ["reddit"], "news": ["news"], "news+reddit": ["news", "reddit"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True, help="모델 A 예측 CSV (date, ticker, real_ret, pred_ret, residual)")
    p.add_argument("--news", type=Path, default=REPO_ROOT / "data/processed/news/news_features.parquet")
    p.add_argument("--reddit", type=Path, default=REPO_ROOT / "data/processed/reddit/ticker_day_sentiment.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/finbert_sequence_prophet")
    p.add_argument("--tag", default=None, help="결과 하위 폴더. 기본: search / nosearch (--smoke면 smoke). 같은 tag면 덮어씀")
    p.add_argument("--sources", nargs="+", choices=list(SOURCE_CHOICES), default=list(SOURCE_CHOICES))
    p.add_argument("--models", nargs="+", choices=fsp.ALL_MODELS, default=fsp.ALL_MODELS,
                   help="이 모델만 학습·평가(기본: 전부). A 단독·종목별 평균 ε는 항상 계산")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--no-search", action="store_true", help="하이퍼파라미터 탐색 없이 BASE_HP(Prophet은 후보 첫 값) 하나만 학습")
    p.add_argument("--smoke", action="store_true", help="흐름 점검: fold 1개·시드 1개·epoch 5·탐색 없음")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()

    cfg = fsp.Config(sources=[SOURCE_CHOICES[s] for s in dict.fromkeys(args.sources)], models=list(dict.fromkeys(args.models)),
                     seeds=args.seeds, search=not args.no_search, smoke=args.smoke, device=args.device)
    tag = args.tag or ("smoke" if cfg.smoke else ("search" if cfg.search else "nosearch"))
    out = args.out_dir / tag
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    panel, feature_sets = fsp.prepare_panel(args.model_a, args.news, args.reddit)
    run = fsp.SequenceProphetRun(panel, feature_sets, cfg)
    print(f"패널 {len(panel)}행, 종목 {panel.ticker.nunique()}개, 거래일 {len(run.days)}일 | 테스트 {len(run.test_rows)}행 | "
          f"입력 {list(run.combos)} | 모델 {cfg.models} | 시드 {cfg.seeds} | 탐색 {cfg.search} | device {run.device} | tag {tag}", flush=True)

    preds = run.run()
    des_input, final = run.prediction_files(preds)
    tables = run.tables(preds)

    des_input.to_parquet(out / "des_input.parquet", index=False)
    final.to_parquet(out / "final_preds.parquet", index=False)
    tables["summary"].to_csv(out / "summary.csv")
    tables["per_fold"].to_csv(out / "per_fold.csv", index=False)
    tables["compare"].to_csv(out / "compare.csv", index=False)
    tables["criteria"].to_csv(out / "criteria.csv")
    run.search_log().to_csv(out / "search_log.csv", index=False)

    # 저장한 두 예측 파일의 시드 평균 ε̂가 같은지 확인
    a = pd.read_parquet(out / "des_input.parquet")
    b = pd.read_parquet(out / "final_preds.parquet")
    key = ["inputs", "model", "day", "ticker"]
    m = a[a.seed == -1].merge(b, on=key, how="outer", validate="one_to_one", suffixes=("_des", "_final"), indicator=True)
    assert (m["_merge"] == "both").all() and np.allclose(m.eps_hat_des, m.eps_hat_final), "두 예측 파일의 시드 평균 eps_hat이 다름"
    for name, d in [("des_input.parquet", a), ("final_preds.parquet", b)]:
        print(f"저장: {out / name} ({len(d)}행)")
    print(f"저장: summary.csv, per_fold.csv, compare.csv, criteria.csv, search_log.csv | {time.time() - t0:.0f}s")

    s = tables["summary"]
    pd.set_option("display.width", 200)
    print(s[["ic_final", "t_final", "d_ic", "d_ic_lo", "d_ic_hi", "r2_vs_const", "n_days"]].round(4).to_string())
    print(f"성공 기준 통과: {int(tables['criteria']['success'].sum())} / {len(tables['criteria'])}")


if __name__ == "__main__":
    main()
