"""모델 B 실행기: 동적 앙상블 선택(DES)으로 시퀀스·Prophet 실험의 ε 예측 모델을 (종목, 날짜)마다 골라 합친다.

  python scripts/run_model_b_finbert_des.py --model-a modelA_full.csv
  python scripts/run_model_b_finbert_des.py --model-a modelA_full.csv --preds data/processed/model_b/finbert_sequence_prophet/nosearch/des_input.parquet
  python scripts/run_model_b_finbert_des.py --model-a modelA_full.csv --no-sensitivity

먼저 scripts/run_model_b_finbert_sequence_prophet.py를 실행해 후보 예측(des_input.parquet)을 만들어야 한다.
계산은 src/capstone/models/model_b/finbert_des.py, 원래 노트북은 notebooks/modelB_dynamic_ensemble.ipynb.
뉴스·Reddit 입력은 시퀀스 실행기와 같은 파일을 써야 한다(이웃 검색 피처 = 후보 모델의 입력 피처).

출력: <out-dir>/<tag>/ (data/ 아래라 커밋되지 않음. 원문 없음. tag 기본값은 --preds의 상위 폴더 이름, 예: search)
  des_preds.parquet  평가 구간의 DES 예측. day, ticker, fold, eps_hat, pred_ret, r_hat(= pred_ret + eps_hat), w_*(모델별 가중치)
  summary.csv        DES·대조군·개별 후보의 평가 구간 지표(IC, ΔIC와 95% 구간, R² 등)
  compare.csv        DES와 각 방법의 IC 차이(95% 구간)
  criteria.csv       사전 등록한 성공 기준 판정(A 단독·단순 평균·무작위 이웃 대비)
  per_fold.csv       fold별 지표
  sensitivity.csv    K·M·후보를 하나씩 바꾼 결과
  picks.csv          후보별 선택 빈도·평균 가중치
  quality.csv        고른 모델과 후보 전체의 평균 상대 오차²
  eps_corr.csv       후보 ε̂ 상관(날짜별 평균 제거, 평가 구간)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_b import finbert_des as fd  # noqa: E402
from capstone.models.model_b import finbert_sequence_prophet as fsp  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True, help="모델 A 예측 CSV (시퀀스 실행 때와 같은 파일)")
    p.add_argument("--preds", type=Path, default=REPO_ROOT / "data/processed/model_b/finbert_sequence_prophet/search/des_input.parquet",
                   help="시퀀스 실행기의 des_input.parquet")
    p.add_argument("--news", type=Path, default=REPO_ROOT / "data/processed/news/news_features.parquet")
    p.add_argument("--reddit", type=Path, default=REPO_ROOT / "data/processed/reddit/ticker_day_sentiment.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/finbert_des")
    p.add_argument("--tag", default=None, help="결과 하위 폴더. 기본: --preds의 상위 폴더 이름. 같은 tag면 덮어씀")
    p.add_argument("--no-sensitivity", action="store_true", help="민감도(K·M·후보 변경) 계산을 건너뜀")
    args = p.parse_args()

    cfg = fd.Config(sensitivity=not args.no_sensitivity)
    tag = args.tag or args.preds.parent.name
    out = args.out_dir / tag
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    panel, feature_sets = fsp.prepare_panel(args.model_a, args.news, args.reddit)
    run = fd.DESRun(panel, feature_sets, pd.read_parquet(args.preds), cfg)
    span = lambda rows: (f"{run.panel['day'].iloc[rows].min():%Y-%m-%d} ~ {run.panel['day'].iloc[rows].max():%Y-%m-%d} "
                         f"({len(set(run.DI[rows]))}일)")
    warm = run.test_rows[run.fold_of[run.test_rows] < cfg.warmup_folds]
    a = run.a_only_ic()
    print(f"패널 {len(panel)}행 | 첫 참조 풀 {span(warm)} | 평가 {span(run.eval_rows)}, {len(run.eval_rows)}행 | "
          f"후보 {len(run.cand)}개 {run.names} | 이웃 검색 피처 {run.Z.shape[1]}개 | K {cfg.K}, M {cfg.M} | tag {tag}", flush=True)
    print(f"A 단독 IC(테스트 {a['n_days']}일 전체) = {a['ic']:.4f}", flush=True)

    diag = run.diagnostics()
    res = run.run()

    res["des"].to_parquet(out / "des_preds.parquet", index=False)
    for name in ["summary", "compare", "criteria", "sensitivity", "picks"]:
        res[name].to_csv(out / f"{name}.csv")
    res["per_fold"].to_csv(out / "per_fold.csv", index=False)
    res["quality"].rename("value").to_csv(out / "quality.csv")
    diag["eps_corr"].to_csv(out / "eps_corr.csv")
    print(f"저장: {out / 'des_preds.parquet'} ({len(res['des'])}행)")
    print(f"저장: summary.csv, compare.csv, criteria.csv, per_fold.csv, sensitivity.csv, picks.csv, quality.csv, eps_corr.csv | "
          f"{time.time() - t0:.0f}s")

    pd.set_option("display.width", 200)
    print(res["summary"][["ic_final", "t_final", "d_ic", "d_ic_lo", "d_ic_hi", "r2_vs_const", "n_days"]].round(4).to_string())
    print(res["criteria"].round(4).to_string())
    print(f"성공 기준 통과: {int(res['criteria']['passed'].sum())} / {len(res['criteria'])}")
    print("선택의 질:", res["quality"].round(6).to_dict())


if __name__ == "__main__":
    main()
