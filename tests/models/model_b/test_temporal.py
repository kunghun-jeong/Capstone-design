import numpy as np
import pandas as pd
import pytest

from capstone.models.model_b import temporal as tp


def _sources(d=30, t=3, seed=0):
    rng = np.random.default_rng(seed)
    cnt = rng.integers(0, 4, (d, t)).astype(float)
    fb = np.where(cnt > 0, rng.normal(size=(d, t)), np.nan)
    return {"news": {"cnt": cnt, "fb": fb, "fbcnt": np.where(np.isnan(fb), 0, cnt)}}


def test_sequences_last_position_is_today_and_no_future():
    x = np.arange(10, dtype=float).reshape(10, 1, 1)  # 값 = 날짜 번호
    s = tp.sequences(x, 4)
    assert s.shape == (10, 1, 4, 1)
    assert s[6, 0, -1, 0] == 6 and list(s[6, 0, :, 0]) == [3, 4, 5, 6]
    assert list(s[1, 0, :, 0]) == [0, 0, 0, 1]          # 시작 전은 0
    for d in range(10):
        assert s[d].max() <= d                          # 미래 날짜 없음


def test_handcrafted_uses_only_past_and_surge_excludes_today():
    src = _sources()
    z, names = tp.handcrafted(src)
    z2, _ = tp.handcrafted({"news": {k: v.copy() for k, v in src["news"].items()}})
    # 미래(마지막 날)를 바꿔도 그 이전 날짜의 특징은 그대로여야 한다
    mod = {k: v.copy() for k, v in src["news"].items()}
    mod["cnt"][-1] += 100
    mod["fb"][-1] = 5.0
    mod["fbcnt"][-1] = mod["cnt"][-1]
    z3, _ = tp.handcrafted({"news": mod})
    assert np.allclose(z[:-1], z3[:-1]) and np.allclose(z, z2)
    # 급증 = 당일 log(1+n) − 직전 20일 평균(당일 제외)
    i = names.index("news_surge20")
    logc = np.log1p(src["news"]["cnt"])
    assert np.isclose(z[25, 0, i], logc[25, 0] - logc[5:25, 0].mean())


def test_walk_forward_purge_and_inner_split():
    folds = tp.walk_forward(100, n_folds=5, purge=3)
    for tr, te in folds:
        assert tr.max() < te.min() - 3
    fit, val = tp.inner_split(np.arange(50))
    assert fit.max() + 3 < val.min()


def test_daily_source_aggregates_and_ignores_outside_panel():
    panel = tp.Panel(np.array(["2021-01-04", "2021-01-05"]), np.array(["AMD", "NVDA"]),
                     *[np.zeros((2, 2))] * 4)
    arts = pd.DataFrame({"ticker": ["AMD", "AMD", "NVDA", "XXX", "AMD"],
                         "day": ["2021-01-04", "2021-01-04", "2021-01-05", "2021-01-05", "2020-12-31"],
                         "sent_score": [0.5, np.nan, -1.0, 1.0, 1.0]})
    s = tp.daily_source(arts, panel)
    assert s["cnt"].tolist() == [[2, 0], [0, 1]]
    assert s["fb"][0, 0] == 0.5 and s["fb"][1, 1] == -1.0 and np.isnan(s["fb"][0, 1])


def test_block_bootstrap_interval_contains_mean():
    x = np.random.default_rng(1).normal(0.1, 1, 300)
    m, lo, hi = tp.block_bootstrap(x)
    assert lo < m < hi


@pytest.mark.parametrize("kind", ["ridge"])
def test_tabular_method_shapes(kind):
    rng = np.random.default_rng(0)
    z = rng.normal(size=(60, 4, 3))
    eps = z[..., 0] * 0.1 + rng.normal(scale=0.01, size=(60, 4))
    f = tp.tabular_method(kind)
    out = f(z, eps, np.arange(40), np.arange(45, 60))
    assert out.shape == (15, 4)
    assert np.corrcoef(out.ravel(), eps[45:60].ravel())[0, 1] > 0.5
