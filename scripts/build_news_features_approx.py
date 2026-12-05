"""공유받은 기사 단위 뉴스 파일(news_full.parquet)로 모델 B 뉴스 피처를 근사 재구성한다.

  python scripts/build_news_features_approx.py --news-full <news_full.parquet>

원본 `news_features.parquet`(scripts/score_news_sentiment.py 산출물)이 없을 때 쓰는 대체 경로다.
news_full 은 (article_id, ticker, day, text, sent_score)만 있어서 원본과 다음이 다르다.
  - is_primary: 원본은 제목에 티커·별칭이 나오는지로 판정한다. 여기서는 text(= 제목 + ". " + 요약)에서
    제목을 근사로 잘라내(첫 ". " 기준, 흔한 약어는 건너뜀) 같은 함수(_mentions)로 판정한다.
  - n_articles: 원본은 노이즈 제외 전 기사 수, 여기서는 감성 점수가 있는(제외 후) 기사 수다.
  - 워밍업: 원본은 2020-10-01부터 베이스라인을 쌓지만 news_full 은 2021-01-04부터라 첫 40거래일 z가 비어 있다
    (모두 walk-forward 학습 전용 구간이라 테스트 지표에는 들어가지 않는다).
z 계산(창 60, 최소 40, robust z 하한 1.0, 감성 std 하한 0.05)은 원본 함수를 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from capstone.data.news_preprocessing.aggregate import aggregate_ticker_day  # noqa: E402
from capstone.data.news_preprocessing.dedup import _mentions  # noqa: E402
from capstone.data.news_preprocessing.sentiment import aggregate_sentiment  # noqa: E402

# 제목 끝 = 첫 ". " (sentiment_text 가 붙인 구분자). U.S. / Inc. / Corp. / 이니셜 같은 약어 뒤는 건너뛴다.
_TITLE_END = re.compile(r"(?<!\bU\.S)(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bvs)(?<!\bLtd)(?<!\bJr)(?<!\bSt)(?<!\bMr)(?<!\bDr)(?<!\b[A-Z])\. ")


def approx_title(text: str) -> str:
    m = _TITLE_END.search(text)
    return text[: m.start()] if m else text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--news-full", type=Path, required=True)
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs/news_preprocessing.yaml")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "data/processed/news_approx/news_features.parquet")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    tickers, aliases = cfg["tickers"], cfg["aliases"]
    window, min_periods, floor = cfg["baseline"]["window"], cfg["baseline"]["min_periods"], cfg["baseline"]["scale_floor"]

    n = pd.read_parquet(args.news_full)
    n["attributed_day"] = pd.to_datetime(n.pop("day"))
    titles = n["text"].map(approx_title)
    n["is_primary"] = [_mentions(t, tk, aliases.get(tk, [])) for t, tk in zip(titles, n["ticker"])]
    start, end = n["attributed_day"].min(), n["attributed_day"].max()
    print(f"기사×종목 {len(n):,}행, 기사 {n['article_id'].nunique():,}건, {start.date()} ~ {end.date()}, is_primary {n['is_primary'].mean():.3f}")

    at = n.assign(n_rows=1, is_broad=False, publisher=n["article_id"].str.split(":").str[0])
    counts = aggregate_ticker_day(at, tickers, start, end, window=window, min_periods=min_periods, scale_floor=floor)
    scored = n.assign(drop_reason=None, p_pos=np.nan, p_neg=np.nan)
    sent = aggregate_sentiment(scored, tickers, start, end, window=window, min_periods=min_periods)
    feats = counts.drop(columns=["article_ids"]).merge(sent, on=["ticker", "day"], how="left", validate="one_to_one")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out, index=False)
    cols = ["n_articles_z", "n_primary_z", "sent_z", "sent_z_primary"]
    print(f"{args.out}: {len(feats)}행, 감성 있는 날 {feats['has_sent'].mean():.3f}")
    print(feats[cols].describe().round(3).to_string())


if __name__ == "__main__":
    main()
