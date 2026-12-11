"""SocBERT(고정 인코더) 임베딩 + 간단한 감성 분류기.

- 인코더: sarkerlab/SocBERT-base, 마지막 층 평균 풀링(attention mask 가중), 최대 512토큰 — FinBERT 입력 길이와 같다.
  `scripts/embed_reddit_socbert.py`(Reddit 전체)와 같은 방식이라 같은 공간의 벡터가 나온다.
- Reddit 포지션 약지도 라벨: 글쓴이가 밝힌 옵션·포지션 표현("bought calls", "loaded puts", 🚀, 🌈🐻 …)을
  강세/약세 라벨로 쓴다. 분류기가 그 단어만 외우지 않도록 학습 입력에서는 해당 단어를 <mask>로 가린다.
"""
from __future__ import annotations

import re

import numpy as np

MODEL = "sarkerlab/SocBERT-base"

_VERB = r"(?:bought|buying|buy|loaded|loading|holding|hold|grabbed|added|adding|opened|got)"
BULL = re.compile(
    rf"\b{_VERB}\b[^.!?\n]{{0,40}}\bcalls?\b|\bcalls? (?:are |were )?print(?:ing|ed)\b|🚀|\bto the moon\b|\bbuy(?:ing)? the dip\b",
    re.IGNORECASE)
BEAR = re.compile(
    rf"\b{_VERB}\b[^.!?\n]{{0,40}}\bputs?\b|\bputs? (?:are |were )?print(?:ing|ed)\b|🌈\s*🐻|\b(?:shorting|shorted)\b",
    re.IGNORECASE)
# 가릴 단어: 라벨을 만든 핵심 표지만 가린다(동사 bought 등은 남긴다)
_MASK_WORDS = re.compile(r"\bcalls?\b|\bputs?\b|🚀|🌈|🐻|\bmoon\b|\bdip\b|\bshort(?:ing|ed)?\b|\bprint(?:ing|ed)\b", re.IGNORECASE)


def weak_label(text: str) -> int | None:
    """1 = 강세 포지션, 0 = 약세 포지션, None = 표현 없음 또는 둘 다."""
    b, s = bool(BULL.search(text)), bool(BEAR.search(text))
    if b == s:
        return None
    return 1 if b else 0


def mask_label_words(text: str, mask_token: str = "<mask>") -> str:
    return _MASK_WORDS.sub(mask_token, text)


class SocbertEncoder:
    def __init__(self, revision: str, max_length: int = 512, batch_size: int = 64, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
        self.model = AutoModel.from_pretrained(MODEL, revision=revision).eval().to(self.device)
        if self.device != "cpu":
            self.model = self.model.half()
        self.max_length, self.batch_size = max_length, batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        with self._torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i:i + self.batch_size]
                enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
        return out
