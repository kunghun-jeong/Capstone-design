"""KBS 2021 하이브리드 BiLSTM의 ε 예측판 (DFBL·MRBL 대응).

원 논문 구조 (Abuhmed et al., Knowledge-Based Systems 213, 2021)
  모달리티별 BiLSTM 모듈(2층) → 모듈 출력 시퀀스를 이어 붙여 융합 BiLSTM → 정적 배경 데이터(dense)와 결합
  → dense 층 → 32차원 "딥 특징".
  - DFBL: 백본을 최종 과제로 학습한 뒤 고정하고, 딥 특징으로 RF 등 ML 모델을 학습.
  - MRBL: 백본을 여러 회귀 과제(인지점수 7개)로 동시 학습하고, 예측값 + 배경 변수로 해석 가능한 모델을 학습.

여기서의 대응
  - 모달리티 = 소스(뉴스, Reddit). 시점 = 최근 k거래일. 정적 배경 = 티커 원핫(모델 A 출력은 넣지 않는다).
  - DFBL 과제 = ε 회귀. MRBL 과제 = ε, |3일 수익률|, 3일 실현 변동성을 동시에 회귀.
  - 논문과 다르게 2단계 모델은 **교차적합**한다: 학습 구간을 앞(백본 학습)과 purge 뒤 뒷부분(2단계 학습)으로 나눈다.
    논문은 백본을 학습한 데이터로 딥 특징을 뽑아 2단계를 학습했지만, ε처럼 신호가 약하면 과적합이 2단계로 넘어간다.
  - 유닛 수는 논문(128/64/320)보다 작게 시작한다(기본 32/16/32). 신호가 약해 큰 모델은 과적합하기 쉽다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from capstone.models.model_b import temporal as tp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # Colab GPU면 자동 사용


@dataclass
class NetConfig:
    hidden: tuple[int, int] = (32, 16)     # 소스별 BiLSTM 2층 유닛 (논문 128, 64)
    fusion: int = 32                       # 융합 BiLSTM 유닛 (논문 320)
    static_dim: int = 8                    # 정적 배경 dense 출력 (논문 64)
    dense: tuple[int, ...] = (32, 16)      # 딥 특징 직전 dense (논문 64, 32, 32)
    dropout: float = 0.15
    dense_dropout: float = 0.2
    weight_decay: float = 5e-4             # 논문 L2 0.005에 대응
    rnn: str = "lstm"                      # lstm | gru (논문은 BiGRU가 2~3% 낮다고 보고)
    lr: float = 1e-3
    batch: int = 256
    epochs: int = 60
    patience: int = 10


class HybridNet(nn.Module):
    def __init__(self, source_dims: list[int], static_in: int, n_tasks: int, cfg: NetConfig):
        super().__init__()
        rnn = nn.LSTM if cfg.rnn == "lstm" else nn.GRU
        h1, h2 = cfg.hidden
        self.mods = nn.ModuleList()
        for dim in source_dims:
            self.mods.append(nn.ModuleList([rnn(dim, h1, batch_first=True, bidirectional=True),
                                            rnn(2 * h1, h2, batch_first=True, bidirectional=True)]))
        self.drop = nn.Dropout(cfg.dropout)
        self.fuse = rnn(2 * h2 * len(source_dims), cfg.fusion, batch_first=True, bidirectional=True)
        self.static = nn.Sequential(nn.Linear(static_in, 16), nn.ReLU(), nn.Linear(16, cfg.static_dim), nn.ReLU())
        layers, d = [], 2 * cfg.fusion + cfg.static_dim
        for u in cfg.dense:
            layers += [nn.Linear(d, u), nn.ReLU(), nn.Dropout(cfg.dense_dropout)]
            d = u
        self.dense = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_tasks)
        self.deep_dim = d

    def features(self, xs: list[torch.Tensor], s: torch.Tensor) -> torch.Tensor:
        outs = []
        for (l1, l2), x in zip(self.mods, xs):
            y, _ = l1(x)
            y, _ = l2(self.drop(y))
            outs.append(self.drop(y))
        _, h = self.fuse(torch.cat(outs, dim=-1))
        h = h[0] if isinstance(h, tuple) else h            # LSTM은 (h, c)
        z = torch.cat([h[-2], h[-1], self.static(s)], dim=-1)  # 정방향 마지막 + 역방향 마지막
        return self.dense(z)

    def forward(self, xs, s):
        return self.head(self.features(xs, s))


def _flat(a: np.ndarray, days: np.ndarray) -> np.ndarray:
    return a[days].reshape(len(days) * a.shape[1], *a.shape[2:])


@dataclass
class Fitted:
    net: HybridNet
    x_mu: list[np.ndarray]
    x_sd: list[np.ndarray]
    y_mu: np.ndarray
    y_sd: np.ndarray
    history: list = field(default_factory=list)


def _prep(seqs, days, fitted_stats=None):
    xs = [_flat(s, days).astype(np.float32) for s in seqs]
    if fitted_stats is None:
        mu = [x.reshape(-1, x.shape[-1]).mean(0) for x in xs]
        sd = [x.reshape(-1, x.shape[-1]).std(0) + 1e-6 for x in xs]
    else:
        mu, sd = fitted_stats
    return [(x - m) / s for x, m, s in zip(xs, mu, sd)], (mu, sd)


def fit_net(seqs: list[np.ndarray], static: np.ndarray, targets: np.ndarray, fit_days: np.ndarray, val_days: np.ndarray,
            cfg: NetConfig, seed: int) -> Fitted:
    """seqs: 소스별 (D,T,k,F). static: (D,T,S). targets: (D,T,n_tasks), NaN은 손실에서 제외.
    표준화 통계는 fit_days에서만 계산한다. 조기 종료는 val_days 손실 기준."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = DEVICE
    xs, stats = _prep(seqs, fit_days)
    xv, _ = _prep(seqs, val_days, stats)
    y = _flat(targets, fit_days).astype(np.float32)
    y_mu, y_sd = np.nanmean(y, 0), np.nanstd(y, 0) + 1e-9
    yv = (_flat(targets, val_days).astype(np.float32) - y_mu) / y_sd
    y = (y - y_mu) / y_sd
    sf, sv = _flat(static, fit_days).astype(np.float32), _flat(static, val_days).astype(np.float32)
    net = HybridNet([s.shape[-1] for s in seqs], static.shape[-1], targets.shape[-1], cfg)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tx = [torch.from_numpy(a).to(dev) for a in xs]
    ty, ts = torch.from_numpy(y).to(dev), torch.from_numpy(sf).to(dev)
    vx = [torch.from_numpy(a).to(dev) for a in xv]
    vy, vs = torch.from_numpy(yv).to(dev), torch.from_numpy(sv).to(dev)

    def loss_fn(p, t):
        m = ~torch.isnan(t)
        return ((p - torch.nan_to_num(t)) ** 2 * m).sum() / m.sum().clamp(min=1)

    best, best_state, wait, hist = np.inf, None, 0, []
    g = torch.Generator().manual_seed(seed)
    n = len(ty)
    for ep in range(cfg.epochs):
        net.train()
        for idx in torch.randperm(n, generator=g).to(dev).split(cfg.batch):
            opt.zero_grad()
            loss = loss_fn(net([x[idx] for x in tx], ts[idx]), ty[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(net(vx, vs), vy)) if len(vy) else 0.0
        hist.append(vl)
        if vl < best - 1e-5:
            best, best_state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return Fitted(net, stats[0], stats[1], y_mu, y_sd, hist)


@torch.no_grad()
def predict(f: Fitted, seqs, static, days) -> tuple[np.ndarray, np.ndarray]:
    """반환: (예측 (len(days),T,n_tasks) 원 단위, 딥 특징 (len(days),T,deep_dim))."""
    xs, _ = _prep(seqs, days, (f.x_mu, f.x_sd))
    dev = next(f.net.parameters()).device
    x = [torch.from_numpy(a).to(dev) for a in xs]
    s = torch.from_numpy(_flat(static, days).astype(np.float32)).to(dev)
    feats = f.net.features(x, s)
    pred = f.net.head(feats).cpu().numpy() * f.y_sd + f.y_mu
    t = static.shape[1]
    return pred.reshape(len(days), t, -1), feats.cpu().numpy().reshape(len(days), t, -1)


def crossfit_split(train_days: np.ndarray, frac=0.7, purge=tp.PURGE):
    """학습 구간 → (백본 학습용 앞부분, 2단계 학습용 뒷부분). 경계에 purge."""
    cut = int(len(train_days) * frac)
    return train_days[:cut], train_days[cut + purge:]


def market_targets(panel: tp.Panel, horizon=3) -> np.ndarray:
    """MRBL 보조 과제: [ε, |3일 수익률|, t+1..t+3 일간 수익률의 실현 변동성]. 패널 밖으로 나가는 칸은 NaN."""
    c = panel.close
    d = c.shape[0]
    r1 = np.full_like(c, np.nan)
    r1[1:] = c[1:] / c[:-1] - 1                               # r1[t] = t-1 → t 수익률
    vol = np.full_like(c, np.nan)
    for t in range(d - horizon):
        vol[t] = np.sqrt(np.mean(r1[t + 1:t + 1 + horizon] ** 2, axis=0))
    return np.stack([panel.eps, np.abs(panel.real), vol], axis=-1)
