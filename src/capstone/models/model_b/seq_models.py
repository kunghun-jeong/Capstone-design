"""모델 B 시계열 모델: RNN / LSTM / GRU(최근 L거래일 피처 시퀀스 → ε) 와 종목별 Prophet(피처는 추가 회귀변수).

평가 틀은 experiment.py 와 같다(walk-forward 5블록, purge 3거래일). 여기 함수들은 fold 하나의 학습·예측만 맡는다.
누수 방지:
  - 시퀀스는 t 이전·당일(t-L+1 … t) 피처만 쓴다. 피처는 t 장 마감까지 정보라 예측 시점에 알 수 있다.
  - 표준화(피처·타깃)는 학습 행으로만 맞춘다.
  - early stopping 검증은 학습 구간 마지막 15% 날짜, 그 앞 purge 일은 학습에서도 뺀다.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd


def make_windows(feat: pd.DataFrame, cols: list[str], L: int) -> np.ndarray:
    """feat(행 순서 그대로) → (n, L, F) 창. 각 행은 같은 종목의 직전 L-1거래일 + 당일. 앞부분이 모자라면 0으로 채운다."""
    X = np.zeros((len(feat), L, len(cols)), dtype=np.float32)
    for _, g in feat.groupby("ticker", sort=False):
        g = g.sort_values("day")
        v = g[cols].to_numpy(np.float32)
        pad = np.vstack([np.zeros((L - 1, len(cols)), np.float32), v])
        win = np.lib.stride_tricks.sliding_window_view(pad, (L, len(cols)))[:, 0]   # (T, L, F)
        X[g.index.to_numpy()] = win
    return X


class _Net:
    def __init__(self, kind: str, n_in: int, hidden: int, dropout: float):
        import torch.nn as nn

        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = rnn(n_in, hidden, batch_first=True)
                self.drop = nn.Dropout(dropout)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.rnn(x)
                return self.head(self.drop(out[:, -1])).squeeze(-1)

        self.net = Net()


def fit_predict_rnn(kind: str, X: np.ndarray, y: np.ndarray, days: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, *,
                    seed: int, purge: int = 3, hidden: int = 32, dropout: float = 0.2, lr: float = 1e-3, weight_decay: float = 1e-4,
                    epochs: int = 60, patience: int = 6, batch: int = 256) -> np.ndarray:
    import torch

    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(1)
    tr_days = np.sort(np.unique(days[train_idx]))
    cut = int(len(tr_days) * 0.85)
    fit_idx = train_idx[np.isin(days[train_idx], tr_days[: max(cut - purge, 1)])]
    val_idx = train_idx[np.isin(days[train_idx], tr_days[cut:])]

    flat = X[fit_idx].reshape(-1, X.shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    ym, ys = y[fit_idx].mean(), y[fit_idx].std() + 1e-12
    Z = lambda idx: torch.from_numpy((X[idx] - mu) / sd)           # noqa: E731
    Xf, Xv, Xt = Z(fit_idx), Z(val_idx), Z(test_idx)
    yf, yv = torch.from_numpy(((y[fit_idx] - ym) / ys).astype(np.float32)), torch.from_numpy(((y[val_idx] - ym) / ys).astype(np.float32))

    model = _Net(kind, X.shape[2], hidden, dropout).net
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xf), generator=gen)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); loss = loss_fn(model(Xf[b]), yf[b]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), yv).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(Xt).numpy() * ys + ym


def fit_predict_prophet(feat: pd.DataFrame, cols: list[str], train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """종목별 Prophet: y = ε, ds = 예측 시점 거래일, 피처는 add_regressor. 계절성은 끄고(일·주·연) 추세는 완만하게."""
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    pred = np.full(len(test_idx), np.nan)
    tr, te = feat.iloc[train_idx], feat.iloc[test_idx]
    pos = pd.Series(np.arange(len(test_idx)), index=te.index)
    for tk, g in tr.groupby("ticker"):
        gt = te[te["ticker"] == tk]
        if gt.empty:
            continue
        reg = [c for c in cols if g[c].std() > 0]      # 학습 구간에서 상수인 열은 뺀다(Prophet 표준화 오류 방지)
        m = Prophet(growth="linear", changepoint_prior_scale=0.01, yearly_seasonality=False, weekly_seasonality=False,
                    daily_seasonality=False, uncertainty_samples=0)
        for c in reg:
            m.add_regressor(c, prior_scale=0.5, standardize=True)
        m.fit(pd.DataFrame({"ds": g["day"].to_numpy(), "y": g["residual"].to_numpy(), **{c: g[c].to_numpy() for c in reg}}))
        fc = m.predict(pd.DataFrame({"ds": gt["day"].to_numpy(), **{c: gt[c].to_numpy() for c in reg}}))
        pred[pos.loc[gt.index].to_numpy()] = fc["yhat"].to_numpy()
    return pred


def block_bootstrap_ci(x: np.ndarray, block: int = 5, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """평균과 원형 블록 부트스트랩 95% 구간(팀원 노트북 modelB_embedding_v3 과 같은 방식)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x)
    nb = int(np.ceil(m / block)); rng = np.random.default_rng(seed)
    st = rng.integers(0, m, (n, nb)); idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    mu = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))
