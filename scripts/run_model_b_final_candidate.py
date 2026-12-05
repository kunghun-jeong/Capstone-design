"""모델 B 최종 후보 사전 등록: ft 감성 · 기존 Reddit 피처 · 롤링 504일 XGBoost · A + B̂ 를 새 구간에서 한 번만 검증한다.

  # 새 데이터가 들어온 뒤(본 검증, 한 번만 실행)
  python scripts/run_model_b_final_candidate.py --model-a <모델A CSV> --news <news_features.parquet> \
      --reddit data/processed/reddit_2021_socbert/ft/ticker_day_sentiment.parquet
  # 코드 점검(기존 holdout 구간 재현, 새 증거 아님)
  python scripts/run_model_b_final_candidate.py ... --check

사전 등록(2026-12-05, 새 구간 데이터가 생기기 전에 이 파일을 커밋했다)
  후보는 지금까지 6개 라운드에서 전체 IC가 가장 높았던 조합 하나다(D1의 ft · C1r · XGBoost · plus, 전체 IC 0.0472,
  ΔIC +0.0085 [−0.0075, +0.0244], holdout +0.0170). 고르는 과정에서 여러 조합을 봤으므로 이 수치는 낙관적으로 치우쳐 있다.
  → 이 후보를 바꾸지 않고, 쓰지 않은 구간에서 한 번만 평가한다.

  고정 사양
    감성 출처   미세조정 SocBERT(ft) 점수로 만든 종목·일 감성(scripts/finetune_socbert.py 모델, 재학습 없이 새 글만 채점)
    피처       기존 Reddit 피처 mention_rate_z, sent_mean_z, mention_x_sent_z, log_n_scored, sent_mean_z_na (1라운드 R0)
    타깃       ε = real_ret − pred_ret (모델 A 잔차, 3거래일)
    모델       XGBoost(capstone.models.model_b.experiment.make_models 기본값), 시드 0·1·2 예측 평균
    학습 창    검증 블록 시작 3거래일 전(purge)까지의 최근 504거래일
    결합       최종 = A + B̂ (plus)
    재학습     6개월 블록마다 블록 시작 시점에 한 번
  검증 구간
    1차: 2026-10-01 ~ 2027-03-31 (약 124거래일). 2차(데이터가 있으면): 2027-04-01 ~ 2027-09-30, 1·2차 합산도 보고.
    날짜가 60일 미만이면 판정하지 않는다.
  판정(1차 구간 ΔIC = A + B̂ 의 IC − A 단독 IC, 원형 블록 부트스트랩 95% 구간)
    "개선 확인"        ΔIC 95% 구간 하한 > 0
    "방향 일치(유의 아님)" ΔIC > 0 이지만 구간이 0을 포함
    "재현 안 됨"       ΔIC ≤ 0
  검정력: 124일이면 ΔIC 표준오차가 약 0.017이라 기대 효과(+0.0085 안팎)로는 "개선 확인"이 나올 확률이 낮다.
  따라서 "방향 일치"도 개선의 증거로 쓰지 않고, 보고서에는 점추정과 구간을 그대로 적는다.
  금지: 결과를 본 뒤 사양·구간·판정 기준을 바꾸는 것. 바꿔야 하면 새 사전 등록으로 따로 적는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.models.model_b.experiment import build_features, daily_ic, ic_summary, load_dataset, make_models  # noqa: E402
from capstone.models.model_b.seq_models import block_bootstrap_ci  # noqa: E402

WINDOW, PURGE, SEEDS, MIN_DAYS = 504, 3, [0, 1, 2], 60
BLOCKS = [("1차", "2026-10-01", "2027-03-31"), ("2차", "2027-04-01", "2027-09-30")]
CHECK_BLOCKS = [("점검", "2026-01-22", "2026-09-30")]   # D1 holdout 블록과 같은 구간 → ΔIC +0.0170 재현이 기대값


def fit_block(feat, cols, start, end):
    day = feat["day"]
    ud = np.sort(day.unique())
    lo = int(np.searchsorted(ud, np.datetime64(start)))
    te = np.flatnonzero(day.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy())
    train_days = ud[max(lo - PURGE - WINDOW, 0): max(lo - PURGE, 0)]
    tr = np.flatnonzero(day.isin(train_days).to_numpy())
    if len(te) == 0:
        return te, np.array([]), 0
    X, y = feat[cols].to_numpy("float32"), feat["residual"].to_numpy()
    preds = []
    for s in SEEDS:
        m = make_models(s)["xgboost"](); m.fit(X[tr], y[tr]); preds.append(m.predict(X[te]))
    return te, np.mean(preds, axis=0), len(train_days)


def evaluate(f: pd.DataFrame) -> dict:
    ica, icf = daily_ic(f, "a", "r"), daily_ic(f, "f", "r")
    d, lo, hi = block_bootstrap_ci((icf - ica.reindex(icf.index)).to_numpy())
    verdict = ("판정 안 함(날짜 부족)" if len(icf) < MIN_DAYS else
               "개선 확인" if lo > 0 else "방향 일치(유의 아님)" if d > 0 else "재현 안 됨")
    return {"n_days": int(len(icf)), "ic_a": ic_summary(ica)["ic"], "ic_final": ic_summary(icf)["ic"], "t_final": ic_summary(icf)["t"],
            "d_ic": d, "lo": lo, "hi": hi, "verdict": verdict}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--reddit", type=Path, default=REPO_ROOT / "data/processed/reddit_2021_socbert/ft/ticker_day_sentiment.parquet")
    p.add_argument("--check", action="store_true", help="기존 holdout 구간으로 코드만 점검(새 증거 아님)")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/final_candidate")
    args = p.parse_args()
    blocks = CHECK_BLOCKS if args.check else BLOCKS
    df = load_dataset(args.model_a, args.news, args.reddit, end=blocks[-1][2])
    feat, sets = build_features(df)
    cols = sets["reddit"]
    last = feat["day"].max()
    print(f"데이터 {feat['day'].min().date()} ~ {last.date()}, {len(feat):,}행")

    out, frames = {}, []
    for name, start, end in blocks:
        te, b, n_train = fit_block(feat, cols, start, end)
        if len(te) == 0:
            print(f"[{name}] {start}~{end}: 데이터 없음 — 판정 보류")
            continue
        f = pd.DataFrame({"day": feat["day"].to_numpy()[te], "ticker": feat["ticker"].to_numpy()[te], "a": feat["pred_ret"].to_numpy()[te],
                          "b": b, "r": feat["real_ret"].to_numpy()[te]})
        f["f"] = f["a"] + f["b"]
        frames.append(f.assign(block=name))
        r = evaluate(f); r["train_days"] = n_train; out[name] = r
        print(f"[{name}] {start}~{end} ({r['n_days']}일, 학습 {n_train}일): A IC {r['ic_a']:.4f} → A+B̂ IC {r['ic_final']:.4f} "
              f"ΔIC {r['d_ic']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] → {r['verdict']}")
    if len(frames) > 1:
        r = evaluate(pd.concat(frames)); out["합산"] = r
        print(f"[합산] ({r['n_days']}일): ΔIC {r['d_ic']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] → {r['verdict']}")
    if frames:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tag = "check" if args.check else "result"
        pd.concat(frames).to_parquet(args.out_dir / f"{tag}_predictions.parquet", index=False)
        (args.out_dir / f"{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
