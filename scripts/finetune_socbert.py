"""D1: SocBERT 미세조정 감성 분류기 → Reddit 전체 글 재채점.

  python scripts/finetune_socbert.py --stage train     # 학습 + 검증(약 30~60분, MPS)
  python scripts/finetune_socbert.py --stage score     # 글 1,217,795건 채점(수 시간, 끊겨도 이어서)

설계(실행 전에 고정):
  - 시작점: sarkerlab/SocBERT-base(고정 인코더 실험과 같은 리비전) + 3클래스 분류 헤드(0 부정, 1 중립, 2 긍정).
  - 학습 가능한 부분: 위쪽 4개 층(8~11) + 분류 헤드. 아래 8개 층과 임베딩은 고정. LoRA 대신 부분 미세조정(추가 의존성 없음).
  - 학습 데이터(mix 헤드와 같은 구성): 금융 트윗 라벨(zeroshot과 겹치는 문장 제거) 20,000건 표본 +
    Reddit 포지션 약지도 라벨 중 2023-04-19 이전 글 전부(라벨 단어는 <mask>로 가림). 이후 글은 학습에 쓰지 않는다.
  - 검증: zeroshot 금융 트윗 검증셋 macro-F1, Reddit 약지도 시간 검증(학습용 Reddit 글 중 마지막 15% 날짜, 학습에서 제외)의
    강세/약세 부호 정확도. 1 epoch, 절반·끝 두 시점 중 Reddit 시간 검증 정확도가 높은 체크포인트를 쓴다.
  - 최대 128토큰, 배치 32, AdamW lr 3e-5, weight decay 0.01, 선형 감쇠(워밍업 6%), 시드 0. 학습은 fp32, 채점은 fp16.
  - 점수: sent_score = P(긍정) − P(부정), sent_label = argmax. 기존 집계 코드에 그대로 넣는다.
  - 모델 B 평가(사전 등록): 새 점수로 종목·일 감성을 기존 집계 코드로 다시 만들고, 감성 출처 "ft"로
    1라운드 R0(ridge·xgboost × plus·lam·rank)와 2라운드 C1r XGBoost를 같은 dev/holdout 틀로 돌린다.
    1차 지표: ft · R0 · XGBoost · plus 의 dev ΔIC, holdout으로 확인. 감성 품질은 Reddit 홀드아웃(2023-04-19 이후)
    부호 정확도를 FinBERT 0.548 · tweet 0.659 · mix 0.607과 비교한다.
산출물(레포에 올리지 않음): data/interim/reddit_2021/socbert_ft/ (model/, report.json, score 샤드, scores_ft.parquet)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

OUT = REPO_ROOT / "data/interim/reddit_2021/socbert_ft"
HEADS = REPO_ROOT / "data/interim/reddit_2021/socbert_heads"
EMB_META = REPO_ROOT / "data/interim/reddit_2021/socbert_emb/_meta.json"
MODEL = "sarkerlab/SocBERT-base"
NAMES = np.array(["negative", "neutral", "positive"])
MAX_LEN, BATCH, LR, N_TWEETS, N_TRAIN_LAYERS = 128, 32, 3e-5, 20_000, 4


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def build_data():
    from capstone.features.sentiment.socbert import mask_label_words
    from socbert_heads import load_tweets, reddit_weak
    tim, zs = load_tweets()
    tim = tim.sample(min(N_TWEETS, len(tim)), random_state=0)
    w = reddit_weak()
    pre = w[w["pre_test"]].copy()
    pre["day"] = pd.to_datetime(pre["attributed_day"])
    ud = np.sort(pre["day"].unique())
    cut = ud[int(len(ud) * 0.85)]
    pre["text"] = pre["text_for_sentiment"].map(lambda t: mask_label_words(t, "<mask>"))
    rtr, rva = pre[pre["day"] < cut], pre[pre["day"] >= cut]
    train = pd.concat([tim[["text", "y"]], rtr[["text", "y"]]]).sample(frac=1, random_state=0).reset_index(drop=True)
    return train, zs, rva[["text", "y"]].reset_index(drop=True)


@np.errstate(all="ignore")
def predict_probs(model, tok, texts, dev, batch=64, half=False) -> np.ndarray:
    import torch
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 3), np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
            logits = model(**enc).logits.float()
            out[idx] = torch.softmax(logits, -1).cpu().numpy()
    return out


def evaluate(model, tok, zs, rva, dev) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    pz = predict_probs(model, tok, zs["text"].tolist(), dev)
    pr = predict_probs(model, tok, rva["text"].tolist(), dev)
    s = pr[:, 2] - pr[:, 0]
    return {"zs_macro_f1": float(f1_score(zs["y"], pz.argmax(1), average="macro")), "zs_acc": float(accuracy_score(zs["y"], pz.argmax(1))),
            "reddit_val_sign_acc": float(((s > 0) == (rva["y"].to_numpy() == 2)).mean()), "n_reddit_val": len(rva)}


def stage_train() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(0); np.random.seed(0)
    rev = json.loads(EMB_META.read_text())["revision"]
    OUT.mkdir(parents=True, exist_ok=True)
    train, zs, rva = build_data()
    print(f"학습 {len(train):,} (분포 {train['y'].value_counts().sort_index().tolist()}), Reddit 시간 검증 {len(rva):,}, zeroshot {len(zs):,}", flush=True)
    dev = device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=rev, num_labels=3, attn_implementation="eager").to(dev)
    n_layers = model.config.num_hidden_layers
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("classifier") or any(f"encoder.layer.{i}." in name for i in range(n_layers - N_TRAIN_LAYERS, n_layers))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = (len(train) + BATCH - 1) // BATCH
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    texts, ys = train["text"].tolist(), torch.tensor(train["y"].to_numpy())
    report, best, t0 = {"revision": rev, "n_train": len(train), "trainable_params": int(sum(p.numel() for p in params))}, None, time.time()
    for step in range(steps):
        model.train()
        sl = slice(step * BATCH, (step + 1) * BATCH)
        enc = tok(texts[sl], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        loss = torch.nn.functional.cross_entropy(model(**enc).logits, ys[sl].to(dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
        if (step + 1) % 200 == 0:
            print(f"  step {step + 1}/{steps} loss {loss.item():.3f} ({(time.time() - t0) / 60:.1f}분)", flush=True)
        if step + 1 in (steps // 2, steps):
            ev = evaluate(model, tok, zs, rva, dev)
            ev["step"] = step + 1
            report[f"eval_step{step + 1}"] = ev
            print(f"  [검증 step {step + 1}] {ev}", flush=True)
            if best is None or ev["reddit_val_sign_acc"] > best:
                best = ev["reddit_val_sign_acc"]
                report["chosen_step"] = step + 1
                model.save_pretrained(OUT / "model"); tok.save_pretrained(OUT / "model")
    report["minutes"] = (time.time() - t0) / 60
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"학습 완료: 선택 step {report['chosen_step']}, {report['minutes']:.0f}분", flush=True)


def stage_score(shard_size: int = 50_000) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from embed_reddit_socbert import load_texts

    dev = device()
    tok = AutoTokenizer.from_pretrained(OUT / "model")
    model = AutoModelForSequenceClassification.from_pretrained(OUT / "model").to(dev).half().eval()
    df = load_texts(REPO_ROOT / "data/interim/reddit_2021/sentiment_scores.parquet",
                    REPO_ROOT / "data/interim/reddit_2021/posts_comments.parquet")
    sd = OUT / "score_shards"; sd.mkdir(parents=True, exist_ok=True)
    n = (len(df) + shard_size - 1) // shard_size
    t0 = time.time()
    for s in range(n):
        path = sd / f"shard_{s:05d}.parquet"
        if path.exists():
            continue
        part = df.iloc[s * shard_size:(s + 1) * shard_size]
        P = predict_probs(model, tok, part["text_for_sentiment"].tolist(), dev, batch=64)
        if not np.isfinite(P).all():
            raise ValueError(f"shard {s}: NaN 확률")
        pd.DataFrame({"article_id": part["article_id"].to_numpy(), "p_neg": P[:, 0], "p_neu": P[:, 1], "p_pos": P[:, 2]}).to_parquet(path, index=False)
        print(f"shard {s + 1}/{n} 완료 ({(time.time() - t0) / 60:.1f}분 경과)", flush=True)
    sc = pd.concat([pd.read_parquet(sd / f"shard_{s:05d}.parquet") for s in range(n)], ignore_index=True)
    assert len(sc) == len(df) and sc["article_id"].is_unique
    sc["sent_score"] = sc["p_pos"] - sc["p_neg"]
    sc["sent_label"] = NAMES[sc[["p_neg", "p_neu", "p_pos"]].to_numpy().argmax(1)]
    sc.to_parquet(OUT / "scores_ft.parquet", index=False)
    hold = pd.read_parquet(HEADS / "reddit_weak_holdout.parquet")[["article_id", "y"]].merge(sc, on="article_id")
    acc = float(((hold["sent_score"] > 0) == (hold["y"] == 2)).mean())
    rep = json.loads((OUT / "report.json").read_text()); rep["reddit_holdout_sign_acc"] = acc; rep["reddit_holdout_n"] = len(hold)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f"채점 완료 {len(sc):,}건, 평균 {sc['sent_score'].mean():.3f}, 분포 {sc['sent_label'].value_counts(normalize=True).round(3).to_dict()}, "
          f"Reddit 홀드아웃 부호 정확도 {acc:.3f} (n {len(hold):,})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["train", "score"], required=True)
    args = p.parse_args()
    stage_train() if args.stage == "train" else stage_score()


if __name__ == "__main__":
    main()
