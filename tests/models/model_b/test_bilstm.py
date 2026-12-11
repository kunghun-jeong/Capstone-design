import numpy as np
import pytest

torch = pytest.importorskip("torch")
from capstone.models.model_b import bilstm as bl  # noqa: E402
from capstone.models.model_b import temporal as tp  # noqa: E402


def _toy(d=80, t=4, k=5, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=(d, t, 3))
    x2 = rng.normal(size=(d, t, 2))
    # 정답은 최근 k일 첫 특징의 합 → 시퀀스를 봐야 맞출 수 있다
    s1, s2 = tp.sequences(x1, k), tp.sequences(x2, k)
    y = s1[..., 0].sum(-1)[..., None] + rng.normal(scale=0.1, size=(d, t, 1))
    static = np.broadcast_to(np.eye(t), (d, t, t)).copy()
    return [s1, s2], static, y


@pytest.mark.parametrize("rnn", ["lstm", "gru"])
def test_fit_predict_shapes_and_learns(rnn):
    seqs, static, y = _toy()
    cfg = bl.NetConfig(epochs=40, patience=40, rnn=rnn, dropout=0.0, dense_dropout=0.0, weight_decay=0.0, lr=3e-3, batch=64)
    f = bl.fit_net(seqs, static, y, np.arange(60), np.arange(63, 70), cfg, seed=0)
    pred, feats = bl.predict(f, seqs, static, np.arange(70, 80))
    assert pred.shape == (10, 4, 1) and feats.shape == (10, 4, cfg.dense[-1])
    assert np.corrcoef(pred.ravel(), y[70:80].ravel())[0, 1] > 0.5


def test_nan_targets_are_masked():
    seqs, static, y = _toy()
    y = np.concatenate([y, np.full_like(y, np.nan)], axis=-1)
    f = bl.fit_net(seqs, static, y, np.arange(60), np.arange(63, 70), bl.NetConfig(epochs=2), seed=0)
    pred, _ = bl.predict(f, seqs, static, np.arange(70, 80))
    assert np.isfinite(pred[..., 0]).all()


def test_crossfit_split_has_purge():
    a, b = bl.crossfit_split(np.arange(100))
    assert a.max() + 3 < b.min()


def test_market_targets_no_lookback_beyond_horizon():
    d, t = 12, 2
    close = np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, (d, t)), axis=0)
    p = tp.Panel(np.arange(d).astype(str), np.array(["A", "B"]), np.zeros((d, t)), np.zeros((d, t)), np.zeros((d, t)), close)
    m = bl.market_targets(p)
    r1 = close[1:] / close[:-1] - 1
    assert np.isclose(m[4, 0, 2], np.sqrt(np.mean(r1[4:7, 0] ** 2)))   # t+1..t+3 수익률
    assert np.isnan(m[-1, 0, 2])
