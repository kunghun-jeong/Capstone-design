"""다른 감성 모델의 글 단위 점수로 Reddit 종목·일 감성 피처(ticker_day_sentiment.parquet)를 다시 만든다.

  python scripts/aggregate_reddit_alt_sentiment.py --ext-src <2021 확장 브랜치 체크아웃> \
      --scores <글 단위 점수.parquet> --out <ticker_day_sentiment.parquet>

2021 확장(PR #14, feature/reddit-2021-extension)의 집계 코드·설정을 그대로 써야 FinBERT판과 같은 정의가 된다.
그 브랜치가 main에 없어서 --ext-src 로 체크아웃 경로를 받는다(git worktree add <경로> origin/feature/reddit-2021-extension).
점수 파일은 article_id, sent_score(-1~1), sent_label(positive/negative/neutral) 열이 있으면 된다.
--check 를 주면 기존 FinBERT 점수로 집계해 기존 산출물과 완전히 같은지 먼저 확인한다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def build(ext: Path, scores: pd.DataFrame) -> pd.DataFrame:
    sys.path.insert(0, str(ext / "src"))
    from capstone.data.reddit_preprocessing.config import load_config
    from capstone.data.reddit_preprocessing.pipeline import build_article_ticker
    from capstone.features.sentiment.aggregate import join_with_mentions, sentiment_ticker_day
    from capstone.features.sentiment.config import load_sentiment_config

    cfg = load_config(ext / "configs/reddit_preprocessing.yaml")
    scfg = load_sentiment_config(ext / "configs/reddit_sentiment.yaml")
    rows = pd.read_parquet(REPO_ROOT / cfg.paths["interim"] / "posts_comments.parquet")
    at = build_article_ticker(rows, cfg)[0]
    sent = sentiment_ticker_day(at, scores, cfg, scale_floor=scfg.sentiment_scale_floor, exclude_short=scfg.exclude_short)
    ticker_day = pd.read_parquet(REPO_ROOT / cfg.paths["processed"] / "ticker_day.parquet")
    return join_with_mentions(ticker_day, sent)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ext-src", type=Path, required=True)
    p.add_argument("--scores", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    if args.check:
        fb = pd.read_parquet(REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet")
        new = build(args.ext_src, fb)
        old = pd.read_parquet(REPO_ROOT / "data/processed/reddit_2021/ticker_day_sentiment.parquet")
        num = [c for c in old.columns if pd.api.types.is_numeric_dtype(old[c])]
        same = len(new) == len(old) and all(np.allclose(new[c].astype(float), old[c].astype(float), equal_nan=True) for c in num)
        print(f"FinBERT 재집계 = 기존 산출물: {same} ({len(new)}행, 숫자 열 {len(num)}개)")
        if not same:
            raise SystemExit(1)
        return
    scores = pd.read_parquet(args.scores)
    out = build(args.ext_src, scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"{args.out}: {len(out)}행, sent_mean 결측 {int(out['sent_mean'].isna().sum())}일, "
          f"sent_mean_z 결측 {int(out['sent_mean_z'].isna().sum())}일")


if __name__ == "__main__":
    main()
