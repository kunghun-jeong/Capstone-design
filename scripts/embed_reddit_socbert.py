"""Reddit 글 SocBERT 임베딩(고정 인코더, 평균 풀링) 추출.

  python scripts/embed_reddit_socbert.py                   # 이어서 계산(끊겨도 같은 명령)
  python scripts/embed_reddit_socbert.py --limit 5000      # 속도 점검용

입력은 FinBERT 점수를 매긴 글과 정확히 같은 집합이다(`sentiment_scores.parquet`의 article_id, 1,217,795건).
텍스트는 interim `posts_comments.parquet`의 text_for_sentiment(FinBERT 입력과 동일, z 워밍업용 2020년 글 포함), 최대 512토큰(FinBERT와 동일).
출력: --out-dir/shard_XXXXX.npy (float16, n×768) + shard_XXXXX.ids.parquet(article_id 순서) + _meta.json.
Reddit 원문이 들어간 입력에서 만든 산출물이므로 레포에 올리지 말 것(data/는 gitignore).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = "sarkerlab/SocBERT-base"


def load_texts(scores: Path, posts: Path) -> pd.DataFrame:
    ids = pd.read_parquet(scores, columns=["article_id", "text_sha1"])
    at = pd.read_parquet(posts, columns=["article_id", "text_for_sentiment"]).drop_duplicates("article_id")
    df = ids.merge(at, on="article_id", how="left", validate="one_to_one")
    if df["text_for_sentiment"].isna().any():
        raise ValueError(f"텍스트가 없는 글 {df['text_for_sentiment'].isna().sum()}건")
    # FinBERT 입력과 같은 텍스트인지 표본 확인
    smp = df.sample(min(2000, len(df)), random_state=0)
    sha = smp["text_for_sentiment"].map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    print(f"text_sha1 일치(표본 {len(smp)}): {(sha == smp['text_sha1']).mean():.4f}", flush=True)
    return df.sort_values("article_id").reset_index(drop=True)[["article_id", "text_for_sentiment"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=Path, default=REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet")
    p.add_argument("--posts", type=Path, default=REPO_ROOT / "data/interim/reddit_2021/posts_comments.parquet")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/interim/reddit_2021/socbert_emb")
    p.add_argument("--revision", default=None, help="HF 커밋(기본: 현재 main의 커밋을 _meta.json에 고정)")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--shard-size", type=int, default=50_000)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        revision = meta["revision"]
    else:
        from huggingface_hub import HfApi
        revision = args.revision or HfApi().model_info(MODEL).sha
        meta = {"model": MODEL, "revision": revision, "max_length": args.max_length, "pooling": "mean(last_hidden_state, attention_mask)",
                "dtype": "float16", "shard_size": args.shard_size}
        meta_path.write_text(json.dumps(meta, indent=1))

    df = load_texts(args.scores, args.posts)
    if args.limit:
        df = df.iloc[: args.limit]
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModel.from_pretrained(MODEL, revision=revision).eval().to(device)
    if device != "cpu":
        model = model.half()
    print(f"model={MODEL}@{revision[:10]} device={device} articles={len(df):,}", flush=True)

    n_shards = (len(df) + args.shard_size - 1) // args.shard_size
    t0 = time.time()
    for s in range(n_shards):
        out = args.out_dir / f"shard_{s:05d}.npy"
        if out.exists():
            continue
        part = df.iloc[s * args.shard_size:(s + 1) * args.shard_size]
        texts = part["text_for_sentiment"].tolist()
        order = np.argsort([len(t) for t in texts])
        emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
        with torch.inference_mode():
            for i in range(0, len(texts), args.batch_size):
                idx = order[i:i + args.batch_size]
                enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=args.max_length,
                          return_tensors="pt").to(device)
                h = model(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                emb[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
        if not np.isfinite(emb.astype(np.float32)).all():
            raise ValueError(f"shard {s}: NaN/inf 임베딩")
        part[["article_id"]].to_parquet(args.out_dir / f"shard_{s:05d}.ids.parquet", index=False)
        np.save(out, emb)   # npy를 마지막에 써서, npy가 있으면 그 샤드는 완료로 본다
        el = time.time() - t0
        print(f"shard {s + 1}/{n_shards} 완료 ({el / 60:.1f}분 경과)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
