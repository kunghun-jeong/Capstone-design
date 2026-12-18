import numpy as np
import pandas as pd
import pytest

from capstone.models.model_b import finbert_des as fd
from capstone.models.model_b import finbert_sequence_prophet as fsp

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
N_DAYS = 140
INPUTS = ["news+reddit|s", "reddit|s", "news|s"]


def _panel(tmp_path, seed=0):
    """합성 입력 3개를 파일로 쓰고 prepare_panel로 피처 패널을 만든다."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=N_DAYS)
    g = pd.DataFrame([(d, t) for d in days for t in TICKERS], columns=["day", "ticker"])
    n = len(g)
    a = g.rename(columns={"day": "date"}).assign(pred_ret=rng.normal(0, 0.02, n), real_ret=rng.normal(0, 0.05, n))
    a["residual"] = a["real_ret"] - a["pred_ret"]
    news = g.assign(has_sent=rng.random(n) > 0.2, n_articles_z=rng.normal(size=n), n_primary_z=rng.normal(size=n),
                    sent_z=rng.normal(size=n), sent_z_primary=rng.normal(size=n))
    news.loc[~news.has_sent, ["sent_z", "sent_z_primary"]] = np.nan
    red = g.assign(n_scored=rng.integers(0, 50, n), mention_rate_z=rng.normal(size=n), sent_mean_z=rng.normal(size=n),
                   mention_x_sent_z=rng.normal(size=n))
    red.loc[red.n_scored == 0, "sent_mean_z"] = np.nan
    paths = tmp_path / "a.csv", tmp_path / "news.parquet", tmp_path / "reddit.parquet"
    a.to_csv(paths[0], index=False); news.to_parquet(paths[1], index=False); red.to_parquet(paths[2], index=False)
    return fsp.prepare_panel(*paths)


def _preds(panel, seed=1, perfect=None):
    """des_input.parquet과 같은 모양의 후보 예측. perfect=(inputs, model)이면 그 후보는 정답 ε를 그대로 낸다."""
    rng = np.random.default_rng(seed)
    days = np.sort(panel["day"].unique())
    di = pd.DatetimeIndex(days).searchsorted(panel["day"])
    fold = np.full(len(panel), -1)
    for k, (_, te) in enumerate(fd.walk_forward_folds(len(days))):
        fold[np.isin(di, te)] = k
    test = panel.assign(fold=fold)[fold >= 0]
    rows = []
    keys = [(fd.NO_INPUT, "A_only"), (fd.NO_INPUT, "ticker_mean")] + [(i, m) for i in INPUTS for m in fd.DES_MODELS]
    for inputs, model in keys:
        if model == "A_only":
            eps = np.zeros(len(test))
        elif (inputs, model) == perfect:
            eps = test["residual"].to_numpy()
        else:
            eps = rng.normal(0, 0.01, len(test))
        rows.append(test[["day", "ticker", "fold"]].assign(inputs=inputs, model=model, seed=-1, eps_hat=eps,
                                                           r_hat=test["pred_ret"].to_numpy() + eps))
    return pd.concat(rows, ignore_index=True)


def _cfg(**kw):
    return fd.Config(**{"K": 20, "n_boot": 50, "placebo_seeds": [0, 1], "sens_K": [10], "sens_M": [1], **kw})


@pytest.fixture
def panel(tmp_path):
    return _panel(tmp_path)


def test_folds_and_ic_match_sequence_module(panel):
    feat, _ = panel
    days = pd.DatetimeIndex(np.sort(feat["day"].unique()))
    di = days.searchsorted(feat["day"])
    ref = fsp.walk_forward_folds(feat["day"])
    for (tr, te), f in zip(fd.walk_forward_folds(len(days)), ref):
        assert np.array_equal(np.flatnonzero(np.isin(di, tr)), np.sort(f.train_idx))
        assert np.array_equal(np.flatnonzero(np.isin(di, te)), np.sort(f.test_idx))
    a = fd.daily_ic(feat["day"].to_numpy(), feat["pred_ret"].to_numpy(), feat["real_ret"].to_numpy())
    b = fsp.daily_ic(feat, "pred_ret", "real_ret")
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_feature_cols(panel):
    _, sets = panel
    assert fd.feature_cols("news+reddit|s", sets) == sets["news"] + sets["reddit"]
    assert fd.feature_cols("reddit|s", sets) == sets["reddit"]


def test_des_predict_weights_and_leakage(panel):
    feat, sets = panel
    run = fd.DESRun(feat, sets, _preds(feat), _cfg(), log=lambda *a: None)
    des, W = run.predict()
    assert np.allclose(W.sum(1), 1) and ((W > 0).sum(1) <= run.cfg.M).all()
    assert np.allclose(des, (W * run.E[run.query]).sum(1))
    run.leakage_check(des)
    # 'all'은 참조 행을 고르지 않으므로 같은 날의 가중치가 모두 같다
    _, Wa = run.predict(neighbor="all")
    d = run.dT[run.query]
    for t in np.unique(d)[:3]:
        assert np.allclose(Wa[d == t], Wa[d == t][0])


def test_des_picks_perfect_candidate(panel):
    feat, sets = panel
    run = fd.DESRun(feat, sets, _preds(feat, perfect=("news+reddit|s", "lstm")), _cfg(), log=lambda *a: None)
    _, W = run.predict()
    assert (W.argmax(1) == run.names.index("lstm")).all()


def test_pool_smaller_than_k_raises(panel):
    feat, sets = panel
    run = fd.DESRun(feat, sets, _preds(feat), _cfg(), log=lambda *a: None)
    with pytest.raises(ValueError, match="참조 풀"):
        run.predict(K=10_000)


def test_preds_validation(panel):
    feat, sets = panel
    P = _preds(feat)
    with pytest.raises(ValueError, match="fold"):
        fd.DESRun(feat, sets, P.assign(fold=np.where(P.fold == 1, 2, P.fold)), _cfg())
    bad = P.copy(); bad.loc[0, "r_hat"] += 1.0
    with pytest.raises(ValueError, match="모델 A"):
        fd.DESRun(feat, sets, bad, _cfg())
    with pytest.raises(ValueError, match="없는 모델"):
        fd.DESRun(feat, sets, P[P.model != "gru"], _cfg())
    # 시드별 행(seed ≥ 0)은 무시한다
    extra = P[P.model == "rnn"].assign(seed=0, eps_hat=99.0)
    run = fd.DESRun(feat, sets, pd.concat([P, extra]), _cfg(), log=lambda *a: None)
    assert np.abs(run.eps[("news+reddit|s", "rnn")]).max() < 1


def test_run_outputs(panel):
    feat, sets = panel
    run = fd.DESRun(feat, sets, _preds(feat), _cfg(), log=lambda *a: None)
    res = run.run()
    assert len(res["des"]) == len(run.eval_rows)
    assert np.allclose(res["des"]["r_hat"], res["des"]["pred_ret"] + res["des"]["eps_hat"])
    assert list(res["criteria"].index) == fd.CRITERIA
    assert res["summary"]["n_days"].nunique() == 1
    assert {"DES (본 방법)", "단순 평균", "A_only", "ticker_mean (참고)"} <= set(res["summary"].index)
    assert set(res["per_fold"]["fold"]) == set(range(1, run.cfg.n_folds))
    assert len(res["sensitivity"]) == 1 + 1 + 1 + 3            # 주결과, K 1개, M 1개, 후보 3종
    assert np.isclose(res["picks"]["선택 빈도"].sum(), run.cfg.M)
    assert 0 < res["quality"]["비율"]
    assert np.isclose(res["summary"].loc["A_only", "d_ic"], 0)
