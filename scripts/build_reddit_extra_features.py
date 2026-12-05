"""모델 B 1라운드용 Reddit 추가 피처(종목·일). 감성 출처별로 한 파일씩 만든다.

  python scripts/build_reddit_extra_features.py

입력(모두 로컬, 레포에 올리지 않는 산출물):
  - data/processed/reddit_2021/article_ticker.parquet      글×종목 귀속(attributed_day, is_short, sample_weight)
  - 글 단위 감성 점수: FinBERT  data/interim/reddit_2021/sentiment_scores.parquet
                       SocBERT-mix data/interim/reddit_2021/socbert_heads/scores_mix.parquet
  - 종목·일 감성:      <출처>/ticker_day_sentiment.parquet (sent_mean, sent_pos_share, sent_neg_share, n_scored)
  - 포지션 약지도 라벨: data/interim/reddit_2021/socbert_heads/reddit_weak_{pre,holdout}.parquet (y=2 강세, 0 약세)
    정규식 표지라 학습된 값이 아니다 → 시점 누수 없음.

피처(모두 t일 장 마감까지 정보, 과거 창만 사용):
  변화·놀람  sent_d5      sent_mean − 직전 5거래일 sent_mean 평균
            sent_ewm5    sent_mean 지수평활(halflife 5거래일, 글 없는 날은 건너뜀)
            att_spike    log1p(n_scored) − 직전 20거래일 평균
  의견 분산  sent_std     같은 종목·일 글 감성의 가중 표준편차(글 2개 미만이면 결측)
            sent_disagree 1 − |pos−neg|/(pos+neg)  (강세·약세가 비슷할수록 1)
  포지션     pos_net5     최근 5거래일 (강세 − 약세)/(강세 + 약세 + 2)
            pos_n5       log1p(최근 5거래일 포지션 표현 글 수)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "finbert": ("data/interim/reddit_2021/sentiment_scores.parquet", "data/processed/reddit_2021/ticker_day_sentiment.parquet"),
    "mix": ("data/interim/reddit_2021/socbert_heads/scores_mix.parquet",
            "data/processed/reddit_2021_socbert/mix/ticker_day_sentiment.parquet"),
    "ft": ("data/interim/reddit_2021/socbert_ft/scores_ft.parquet", "data/processed/reddit_2021_socbert/ft/ticker_day_sentiment.parquet"),
}
OUT_DIR = REPO_ROOT / "data/processed/reddit_2021_extra"


def _per_ticker(td: pd.DataFrame, col: str, fn) -> pd.Series:
    return td.groupby("ticker", sort=False)[col].transform(fn)


def main() -> None:
    at = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021/article_ticker.parquet",
                         columns=["article_id", "ticker", "attributed_day", "is_short", "sample_weight"])
    at["w"] = at["sample_weight"].fillna(1.0)
    at = at.rename(columns={"attributed_day": "day"})

    # 포지션 표지(출처 무관)
    wl = pd.concat([pd.read_parquet(REPO_ROOT / f"data/interim/reddit_2021/socbert_heads/reddit_weak_{s}.parquet",
                                    columns=["article_id", "y"]) for s in ("pre", "holdout")])
    pw = at.merge(wl, on="article_id")
    pw["bull"], pw["bear"] = pw["w"] * (pw["y"] == 2), pw["w"] * (pw["y"] == 0)
    pos = pw.groupby(["ticker", "day"])[["bull", "bear"]].sum()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (score_path, td_path) in SOURCES.items():
        td = pd.read_parquet(REPO_ROOT / td_path, columns=["ticker", "day", "n_scored", "sent_mean", "sent_pos_share", "sent_neg_share"])
        td["day"] = pd.to_datetime(td["day"])
        td = td.sort_values(["ticker", "day"]).reset_index(drop=True)

        sc = pd.read_parquet(REPO_ROOT / score_path, columns=["article_id", "sent_score"])
        a = at[~at["is_short"]].merge(sc, on="article_id")
        a["wx"], a["wx2"] = a["w"] * a["sent_score"], a["w"] * a["sent_score"] ** 2
        g = a.groupby(["ticker", "day"]).agg(sw=("w", "sum"), swx=("wx", "sum"), swx2=("wx2", "sum"), n=("w", "size"))
        var = (g["swx2"] / g["sw"] - (g["swx"] / g["sw"]) ** 2).clip(lower=0)
        std = np.sqrt(var).where(g["n"] >= 2)
        td = td.merge(std.rename("sent_std").reset_index(), on=["ticker", "day"], how="left")

        td["sent_d5"] = td["sent_mean"] - _per_ticker(td, "sent_mean", lambda s: s.shift(1).rolling(5, min_periods=2).mean())
        td["sent_ewm5"] = _per_ticker(td, "sent_mean", lambda s: s.ewm(halflife=5, ignore_na=True).mean())
        td["log_n"] = np.log1p(td["n_scored"])
        td["att_spike"] = td["log_n"] - _per_ticker(td, "log_n", lambda s: s.shift(1).rolling(20, min_periods=10).mean())
        p, n = td["sent_pos_share"], td["sent_neg_share"]
        td["sent_disagree"] = (1 - (p - n).abs() / (p + n)).where((p + n) > 0)

        td = td.merge(pos.reset_index(), on=["ticker", "day"], how="left").fillna({"bull": 0.0, "bear": 0.0})
        b5 = _per_ticker(td, "bull", lambda s: s.rolling(5, min_periods=1).sum())
        s5 = _per_ticker(td, "bear", lambda s: s.rolling(5, min_periods=1).sum())
        td["pos_net5"] = (b5 - s5) / (b5 + s5 + 2)
        td["pos_n5"] = np.log1p(b5 + s5)

        cols = ["sent_d5", "sent_ewm5", "att_spike", "sent_std", "sent_disagree", "pos_net5", "pos_n5"]
        out = td[["ticker", "day", *cols]]
        out.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        print(f"[{name}] {len(out)}행  결측률 " + ", ".join(f"{c} {out[c].isna().mean():.3f}" for c in cols))


if __name__ == "__main__":
    main()
