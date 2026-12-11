"""모델 B 5라운드: 메타휴리스틱(HGS)으로 최적화한 TabNet 조기 융합과 어텐션 마스크 진단.

  python scripts/run_model_b_round5_tabnet.py --model-a modelA_full.csv --news data/processed/news_approx/news_features.parquet
  (--smoke: 아주 작은 예산으로 코드 경로만 확인, 지표는 출력하지 않음)

출발점: Razavi-Termeh, Sadeghi-Niaraki, Sorooshian, Abuhmed, Choi (2024), "Spatial mapping of land susceptibility to dust
emissions using optimization of attentive interpretable tabular learning (TabNet) model", J. Environ. Manage. 358, 120682.
  논문: 먼지 발생 519지점(70/30 무작위 분할), 15개 요인(WOE 변환) → TabNet. 하이퍼파라미터 7개(n_d, n_a, n_steps, gamma,
  n_independent, n_shared, momentum)를 PSO·GWO·HGS(개체 50 × 반복 100, 목적 RMSE)로 찾아 AUC 0.832 → 0.994(HGS) 보고.
  우리에게 옮길 때 바꾼 점: (1) 적합도는 테스트가 아니라 첫 테스트 블록 이전 데이터 안의 내부 walk-forward(purge 3일)로만 잰다.
  (2) 같은 예산의 무작위 탐색을 대조군으로 둔다(논문에는 없음). (3) WOE(라벨을 쓰는 급간 인코딩)는 누수 위험이 있어 쓰지 않는다.
  (4) 예산은 평가 60회(논문 5,000회) — 신호가 약한 데이터에서 큰 예산은 내부 검증 과적합을 부른다.
  (5) 적합도는 RMSE 대신 평가 지표와 같은 내부 IC.

사전 등록(2026-12-10) — 결과를 보기 전에 정했고, 이 파일을 실행 전에 커밋했다.
  실행 전에 확인한 것: 라이브러리 호환성, 1회 학습 시간(4,753행 3.2초), --smoke 실행(지표 미출력).

피처(감성 출처 ft, 모두 t일 장 마감까지 알려진 값)
  A       a_rank(그날 pred_ret 백분위 순위), a_logw = log(q90 − q10), a_width_rel
  PRICE   r_lag3(직전 3일 수익률, 부호 있음), rv20, rv60, last_abs, ae20 (4라운드와 같은 정의)
  REDDIT  mention_rate_z, sent_mean_z, mention_x_sent_z, log_n_scored, sent_mean_z_na, sent_d5, sent_ewm5, att_spike, sent_std,
          sent_disagree, pos_net5, pos_n5, att_spike_na, sent_std_na, sent_disagree_na
  NEWS    n_articles_z, n_primary_z, sent_z, sent_z_primary (+ 결측 지표 4개)
  표준화는 학습 행으로만, ±5로 자른다. PRICE가 결측인 초기 행은 학습에서 뺀다.
과제
  T1 방향(조기 융합): 타깃 = 그날 real_ret 백분위 순위 − 0.5. 점수의 수익률 IC를 A 단독과 비교.
  T2 크기: 타깃 = log(|ε| + 0.001), ε = real_ret − pred_ret. 변동성 IC = Spearman(예측, |ε|).
모델(과제마다)
  default   pytorch-tabnet 기본값(n_d = n_a = 8, n_steps 3, gamma 1.3, n_independent 2, n_shared 2, momentum 0.02)
  random    무작위 탐색 60회로 고른 값
  hgs       HGS 60회(개체 10 × 6세대)로 고른 값. Yang et al.(2021) 원식, l = 0.08, LH = 10,000(논문 표 3과 같음).
            논문 식(15)의 게임 3은 W2·Xb로 적혀 있으나 원 논문(Yang 2021)대로 W1·Xb를 쓴다.
  notext    hgs 값, REDDIT·NEWS 피처 제외
  placebo   hgs 값, REDDIT 피처만 종목마다 날짜를 원형으로 밀어(오프셋 126거래일 이상, 시드 0) 날짜 정렬을 깨뜨린 위약판
  xgboost   같은 피처·타깃의 XGBoost(make_models 기본값)
  탐색 공간(논문의 7개): n_d, n_a ∈ [8, 64], n_steps ∈ [3, 8], gamma ∈ [1, 2], n_independent, n_shared ∈ [1, 5],
  momentum ∈ [0.01, 0.4]. 고정: Adam lr 0.02, lambda_sparse 1e-3, batch 1024, virtual batch 128, 최대 100 epoch, patience 10.
최적화(누수 차단)
  첫 테스트 블록 이전 데이터(2021-01 ~ 2023-04, fold 1의 학습 구간)에서 한 번만 한다. 그 뒤쪽 절반을 3블록 내부 walk-forward
  (purge 3일)로 평가하고, 적합도 = 내부 블록 평균 IC(T1 수익률 IC, T2 변동성 IC). 고른 값을 5개 fold에 고정한다.
  모든 학습의 조기 종료는 그 학습 구간의 마지막 15% 날짜(purge 3일)로 한다. 최종 모델은 fold마다 시드 0·1·2 평균.
마스크: TabNet explain()의 행별 마스크를 행 합이 1이 되도록 정규화하고 피처 그룹별로 더한 "그룹 몫". 시드 평균.
평가: walk-forward 5블록·purge 3일, dev = 앞 4블록, holdout = 마지막 블록. 날짜별 차이의 원형 블록 부트스트랩(블록 5, 2,000회).
1차 질문(4개, 본페로니 → 부트스트랩 98.75% 구간)
  Q1  T1: hgs 수익률 IC − A 단독 IC                    "개선" = dev 98.75% 하한 > 0 이고 holdout > 0
  Q2  T2: hgs 변동성 IC − default 변동성 IC            "최적화 효과 확인" = 같은 기준
  Q3a T1: REDDIT 마스크 몫, hgs − placebo (날짜별 평균 차) "텍스트 사용 확인" = 같은 기준
  Q3b T2: 같은 비교
  미리 적어 둔 예상: Q1 개선 없음, Q2 default보다 나음(random과는 비슷), Q3a 위약과 같음, Q3b 위약보다 큼.
2차(보고만): hgs − random, hgs − xgboost, hgs − notext, 그룹 몫 표, 이벤트 행(2라운드 정의)과 아닌 행의 REDDIT 몫 차,
  REDDIT 몫 상위 20% 행에서 hgs와 notext의 풀링 Spearman, 최적화 수렴 기록과 고른 값.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from capstone.models.model_b.experiment import daily_ic, make_models, walk_forward_folds  # noqa: E402
from run_model_b_round1 import load  # noqa: E402
from run_model_b_round4_vol import prepare  # noqa: E402

PURGE, ES_FRAC, SEEDS, ALPHA = 3, 0.15, [0, 1, 2], 0.05 / 4
GROUPS = {
    "A": ["a_rank", "a_logw", "a_width_rel"],
    "PRICE": ["r_lag3", "rv20", "rv60", "last_abs", "ae20"],
    "REDDIT": ["mention_rate_z", "sent_mean_z", "mention_x_sent_z", "log_n_scored", "sent_mean_z_na", "sent_d5", "sent_ewm5",
               "att_spike", "sent_std", "sent_disagree", "pos_net5", "pos_n5", "att_spike_na", "sent_std_na", "sent_disagree_na"],
    "NEWS": ["n_articles_z", "n_primary_z", "sent_z", "sent_z_primary", "n_articles_z_na", "n_primary_z_na", "sent_z_na", "sent_z_primary_na"],
}
ALL = [c for g in GROUPS.values() for c in g]
NOTEXT = GROUPS["A"] + GROUPS["PRICE"]
DEFAULT = dict(n_d=8, n_a=8, n_steps=3, gamma=1.3, n_independent=2, n_shared=2, momentum=0.02)
SPACE = [("n_d", 8, 64, int), ("n_a", 8, 64, int), ("n_steps", 3, 8, int), ("gamma", 1.0, 2.0, float),
         ("n_independent", 1, 5, int), ("n_shared", 1, 5, int), ("momentum", 0.01, 0.4, float)]
BUDGET, POP = 60, 10
HGS_L, HGS_LH = 0.08, 10_000.0


def decode(u: np.ndarray) -> dict:
    out = {}
    for x, (name, lo, hi, typ) in zip(np.clip(u, 0, 1), SPACE):
        v = lo + x * (hi - lo)
        out[name] = int(round(v)) if typ is int else float(v)
    return out


# ---------------------------------------------------------------- 데이터
def build(model_a: Path, news: Path) -> pd.DataFrame:
    feat, _ = load(model_a, news, "ft")
    f = prepare(feat).sort_values(["ticker", "day"]).reset_index(drop=True)
    f["r_lag3"] = f.groupby("ticker", sort=False)["real_ret"].shift(3)
    for c in ("sent_d5", "sent_ewm5", "pos_net5"):
        f[c] = f[c].fillna(0.0)
    # 위약: REDDIT 피처를 종목마다 원형으로 민다(날짜 정렬만 깨뜨리고 분포·자기상관은 유지)
    rng = np.random.default_rng(0)
    for tk, idx in f.groupby("ticker", sort=False).indices.items():
        k = int(rng.integers(126, len(idx) - 126))
        for c in GROUPS["REDDIT"]:
            f.loc[idx, f"pl_{c}"] = np.roll(f.loc[idx, c].to_numpy(), k)
    f = f.sort_values(["day", "ticker"]).reset_index(drop=True)
    f["a_rank"] = f.groupby("day")["pred_ret"].rank(pct=True)
    f["y1"] = f.groupby("day")["real_ret"].rank(pct=True) - 0.5
    f["abs_e"] = f["residual"].abs()
    f["y2"] = np.log(f["abs_e"] + 1e-3)
    return f


def split_es(day: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ud = np.sort(np.unique(day[idx]))
    cut = int(len(ud) * (1 - ES_FRAC))
    return idx[np.isin(day[idx], ud[: max(cut - PURGE, 1)])], idx[np.isin(day[idx], ud[cut:])]


def fit_tabnet(params: dict, X, y, day, tr, te_list, seed: int, want_mask: bool = False):
    import torch
    from pytorch_tabnet.tab_model import TabNetRegressor
    torch.set_num_threads(1)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = np.clip((X - mu) / sd, -5, 5).astype("float32")
    fi, es = split_es(day, tr)
    m = TabNetRegressor(**params, seed=seed, verbose=0, device_name="cpu", optimizer_params=dict(lr=2e-2))
    import contextlib
    import io
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m.fit(Z[fi], y[fi].reshape(-1, 1), eval_set=[(Z[es], y[es].reshape(-1, 1))], max_epochs=100, patience=10,
              batch_size=1024, virtual_batch_size=128)
    preds = [m.predict(Z[te]).ravel() for te in te_list]
    masks = None
    if want_mask:
        masks = []
        for te in te_list:
            M, _ = m.explain(Z[te])
            s = M.sum(1, keepdims=True)
            masks.append(np.where(s > 0, M / np.where(s > 0, s, 1), np.nan))
    return preds, masks


def mean_ic(day, pred, target) -> float:
    return float(daily_ic(pd.DataFrame({"day": day, "p": pred, "r": target}), "p", "r").mean())


# ---------------------------------------------------------------- 최적화
def inner_blocks(day, tr):
    ud = np.sort(np.unique(day[tr]))
    edges = np.linspace(len(ud) // 2, len(ud), 4).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        yield tr[np.isin(day[tr], ud[: max(lo - PURGE, 1)])], tr[np.isin(day[tr], ud[lo:hi])]


def fitness(params, X, y, day, metric_target, hpo_idx) -> float:
    ics = []
    for fi, vi in inner_blocks(day, hpo_idx):
        p = fit_tabnet(params, X, y, day, fi, [vi], seed=0)[0][0]
        ics.append(mean_ic(day[vi], p, metric_target[vi]))
    return float(np.mean(ics))


def evaluate_pop(U, X, y, day, tgt, hpo_idx, n_jobs):
    from joblib import Parallel, delayed
    return np.array(Parallel(n_jobs=n_jobs)(delayed(fitness)(decode(u), X, y, day, tgt, hpo_idx) for u in U))


def ckpt_load(path: Path):
    import pickle
    return pickle.loads(path.read_bytes()) if path.exists() else None


def ckpt_save(path: Path, obj) -> None:
    import pickle
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    tmp.replace(path)


def run_random(X, y, day, tgt, hpo_idx, budget, n_jobs, seed=0, ckpt: Path | None = None, chunk=POP):
    """무작위 탐색. chunk개씩 평가하고 중간 결과를 저장한다(중단 후 이어서 실행)."""
    U = np.random.default_rng(seed).random((budget, len(SPACE)))
    st = (ckpt_load(ckpt) if ckpt else None) or {"fit": []}
    while len(st["fit"]) < budget:
        lo = len(st["fit"])
        st["fit"] += list(evaluate_pop(U[lo:lo + chunk], X, y, day, tgt, hpo_idx, n_jobs))
        if ckpt:
            ckpt_save(ckpt, st)
        print(f"    random {len(st['fit'])}/{budget}", flush=True)
    fit = np.array(st["fit"])
    log = [dict(method="random", eval=i, fitness=float(fit[i]), **decode(U[i])) for i in range(budget)]
    return decode(U[int(np.argmax(fit))]), float(fit.max()), log


def run_hgs(X, y, day, tgt, hpo_idx, budget, pop, n_jobs, seed=0, ckpt: Path | None = None):
    """Hunger Games Search(Yang et al. 2021), [0,1]^d에서 비용 = −적합도를 최소화. 세대마다 상태를 저장한다."""
    st = ckpt_load(ckpt) if ckpt else None
    d, T = len(SPACE), budget // pop
    if st is None:
        rng = np.random.default_rng(seed)
        U = rng.random((pop, d))
        hungry = np.zeros(pop)
        cost = -evaluate_pop(U, X, y, day, tgt, hpo_idx, n_jobs)
        log = [dict(method="hgs", eval=i, gen=0, fitness=float(-cost[i]), **decode(U[i])) for i in range(pop)]
        best_u, best_c, t0 = U[np.argmin(cost)].copy(), float(cost.min()), 1
    else:
        rng = np.random.default_rng(); rng.bit_generator.state = st["rng"]
        U, hungry, cost, log, best_u, best_c, t0 = st["U"], st["hungry"], st["cost"], st["log"], st["best_u"], st["best_c"], st["t"]

    def save(t_next):
        if ckpt:
            ckpt_save(ckpt, dict(rng=rng.bit_generator.state, U=U, hungry=hungry, cost=cost, log=log, best_u=best_u, best_c=best_c, t=t_next))
        print(f"    hgs 세대 {t_next}/{T}", flush=True)
    if st is None:
        save(1)
    for t in range(t0, T):
        bf, wf = cost.min(), cost.max()
        xb = U[np.argmin(cost)].copy()
        for i in range(pop):
            if cost[i] == bf:
                hungry[i] = 0.0
            else:
                th = (cost[i] - bf) / (wf - bf + 1e-12) * rng.random() * 2 * 1.0
                hungry[i] += HGS_LH * (1 + rng.random()) if th < HGS_LH else th
        sh = hungry.sum() + 1e-12
        shrink = 2 * (1 - t / T)
        newU = U.copy()
        for i in range(pop):
            E = 2 / (np.exp(abs(cost[i] - bf)) + np.exp(-abs(cost[i] - bf)))
            R = 2 * shrink * rng.random(d) - shrink
            w1 = hungry[i] * pop / sh * rng.random(d) if rng.random() < HGS_L else np.ones(d)
            w2 = (1 - np.exp(-abs(hungry[i] - sh))) * rng.random(d) * 2
            if rng.random() < HGS_L:
                newU[i] = U[i] * (1 + rng.standard_normal(d))
            elif rng.random() > E:
                newU[i] = w1 * xb + R * w2 * np.abs(xb - U[i])
            else:
                newU[i] = w1 * xb - R * w2 * np.abs(xb - U[i])
        U = np.clip(newU, 0, 1)
        cost = -evaluate_pop(U, X, y, day, tgt, hpo_idx, n_jobs)
        log += [dict(method="hgs", eval=t * pop + i, gen=t, fitness=float(-cost[i]), **decode(U[i])) for i in range(pop)]
        if cost.min() < best_c:
            best_c, best_u = float(cost.min()), U[np.argmin(cost)].copy()
        save(t + 1)
    return decode(best_u), -best_c, log


# ---------------------------------------------------------------- 최종 학습
def final_tabnet(params, X, y, day, folds, valid, n_jobs, seeds):
    from joblib import Parallel, delayed
    jobs = [(k, s) for k in range(len(folds)) for s in seeds]
    out = Parallel(n_jobs=n_jobs)(delayed(fit_tabnet)(params, X, y, day, folds[k].train_idx[valid[folds[k].train_idx]],
                                                      [folds[k].test_idx], s, True) for k, s in jobs)
    pred, mask = np.full(len(y), np.nan), np.full((len(y), X.shape[1]), np.nan)
    for k in range(len(folds)):
        te = folds[k].test_idx
        rs = [out[j] for j, (kk, _) in enumerate(jobs) if kk == k]
        pred[te] = np.mean([r[0][0] for r in rs], axis=0)
        mask[te] = np.nanmean([r[1][0] for r in rs], axis=0)
    return pred, mask


def final_xgb(X, y, folds, valid, seeds):
    pred = np.full(len(y), np.nan)
    for fo in folds:
        tr = fo.train_idx[valid[fo.train_idx]]
        ps = []
        for s in seeds:
            m = make_models(s)["xgboost"](); m.fit(X[tr], y[tr]); ps.append(m.predict(X[fo.test_idx]))
        pred[fo.test_idx] = np.mean(ps, axis=0)
    return pred


# ---------------------------------------------------------------- 평가
def boot(x, alpha=0.05, block=5, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; m = len(x)
    nb = int(np.ceil(m / block)); rng = np.random.default_rng(seed)
    st = rng.integers(0, m, (n, nb)); idx = ((st[:, :, None] + np.arange(block)) % m).reshape(n, -1)[:, :m]
    mu = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(mu, 100 * alpha / 2)), float(np.percentile(mu, 100 * (1 - alpha / 2)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-a", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/processed/model_b/round5_tabnet")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    budget, pop, seeds = (4, 2, [0]) if args.smoke else (BUDGET, POP, SEEDS)
    out_dir = args.out_dir.with_name(args.out_dir.name + "_smoke") if args.smoke else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    f = build(args.model_a, args.news)
    day = f["day"].to_numpy()
    folds = walk_forward_folds(f["day"])
    if args.smoke:
        folds = folds[:1]
    valid = f[GROUPS["PRICE"]].notna().all(axis=1).to_numpy()
    hpo_idx = walk_forward_folds(f["day"])[0].train_idx
    hpo_idx = hpo_idx[valid[hpo_idx]]
    test = np.zeros(len(f), bool)
    for fo in folds:
        test[fo.test_idx] = True
    hold = np.zeros(len(f), bool)
    if not args.smoke:
        hold[folds[-1].test_idx] = True
    ev_day = pd.Series(f["ev"].to_numpy()).groupby(day).transform("any").to_numpy()
    periods = {"dev": test & ~hold, "hold": hold, "all": test}
    assert valid[test].all()
    print(f"HPO 구간 {pd.Timestamp(day[hpo_idx].min()).date()} ~ {pd.Timestamp(day[hpo_idx].max()).date()} ({len(hpo_idx)}행), "
          f"테스트 {int(test.sum())}행", flush=True)

    X_all = f[ALL].fillna(0.0).to_numpy("float32")
    X_pl = f[GROUPS["A"] + GROUPS["PRICE"] + [f"pl_{c}" for c in GROUPS["REDDIT"]] + GROUPS["NEWS"]].fillna(0.0).to_numpy("float32")
    X_nt = f[NOTEXT].fillna(0.0).to_numpy("float32")
    tasks = {"T1": (f["y1"].to_numpy("float32"), f["real_ret"].to_numpy()), "T2": (f["y2"].to_numpy("float32"), f["abs_e"].to_numpy())}
    gidx = {g: [ALL.index(c) for c in cols] for g, cols in GROUPS.items()}

    # 체크포인트: 단계마다 결과를 저장하고, 다시 실행하면 끝난 단계는 건너뛴다(중단 후 이어서 실행).
    ck = out_dir / "ckpt"
    ck.mkdir(exist_ok=True)

    def cached(name, fn):
        path = ck / f"{name}.pkl"
        got = ckpt_load(path)
        if got is None:
            got = fn()
            ckpt_save(path, got)
        else:
            print(f"    {name}: 저장된 결과 사용", flush=True)
        return got

    hpo_log, chosen, preds, shares = [], {}, f[["day", "ticker", "real_ret", "pred_ret", "residual"]].copy(), {}
    for task, (y, tgt) in tasks.items():
        t0 = time.time()
        r_best, r_fit, r_log = cached(f"{task}_random", lambda: run_random(X_all, y, day, tgt, hpo_idx, budget, args.n_jobs,
                                                                           ckpt=ck / f"{task}_random_progress.pkl"))
        h_best, h_fit, h_log = cached(f"{task}_hgs", lambda: run_hgs(X_all, y, day, tgt, hpo_idx, budget, pop, args.n_jobs,
                                                                     ckpt=ck / f"{task}_hgs_progress.pkl"))
        d_fit = cached(f"{task}_default_fit", lambda: fitness(DEFAULT, X_all, y, day, tgt, hpo_idx))
        hpo_log += [dict(task=task, **r) for r in r_log + h_log] + [dict(task=task, method="default", fitness=d_fit, **DEFAULT)]
        chosen[task] = {"default": DEFAULT, "random": r_best, "hgs": h_best,
                        "inner_fitness": {"default": d_fit, "random": r_fit, "hgs": h_fit}}
        if not args.smoke:
            print(f"[{task}] 최적화 {time.time() - t0:.0f}s  내부 적합도 default {d_fit:.4f} / random {r_fit:.4f} / hgs {h_fit:.4f}", flush=True)
            print(f"      hgs {h_best}\n      random {r_best}", flush=True)

        t0 = time.time()
        runs = {"default": (DEFAULT, X_all), "random": (r_best, X_all), "hgs": (h_best, X_all),
                "notext": (h_best, X_nt), "placebo": (h_best, X_pl)}
        for name, (prm, X) in runs.items():
            pr, mk = cached(f"{task}_final_{name}", lambda: final_tabnet(prm, X, y, day, folds, valid, args.n_jobs, seeds))
            preds[f"{task}|{name}"] = pr
            if name in ("hgs", "placebo", "random", "default"):
                shares[(task, name)] = {g: np.nansum(mk[:, ix], axis=1) for g, ix in gidx.items()}
            print(f"    {task} 최종 {name} 완료", flush=True)
        preds[f"{task}|xgboost"] = cached(f"{task}_final_xgboost", lambda: final_xgb(X_all, y, folds, valid, seeds))
        print(f"[{task}] 최종 학습 {time.time() - t0:.0f}s", flush=True)

    if args.smoke:
        assert all(np.isfinite(preds[c].to_numpy()[test]).all() for c in preds.columns if "|" in c)
        print("smoke OK: 예측·마스크 생성 확인(지표는 출력하지 않음)")
        return

    # ---------------------------------------------------- 지표
    def ic_series(col, task, mask):
        tgt = tasks[task][1]
        return daily_ic(pd.DataFrame({"day": day[mask], "p": preds[col].to_numpy()[mask], "r": tgt[mask]}), "p", "r")

    rows = []
    a_ic = {k: daily_ic(pd.DataFrame({"day": day[m], "p": f["pred_ret"].to_numpy()[m], "r": f["real_ret"].to_numpy()[m]}), "p", "r")
            for k, m in periods.items()}
    for task in tasks:
        for name in ("default", "random", "hgs", "notext", "placebo", "xgboost"):
            r = {"task": task, "model": name}
            for k, m in periods.items():
                s = ic_series(f"{task}|{name}", task, m)
                r[f"ic_{k}"] = float(s.mean())
                refs = {"A": a_ic[k]} if task == "T1" else {}
                if name != "default":
                    refs["default"] = ic_series(f"{task}|default", task, m)
                if name == "hgs":
                    refs.update({ref: ic_series(f"{task}|{ref}", task, m) for ref in ("random", "notext", "placebo", "xgboost")})
                for ref, rs in refs.items():
                    d = (s - rs.reindex(s.index)).to_numpy()
                    r[f"d_{ref}_{k}"], r[f"lo_{ref}_{k}"], r[f"hi_{ref}_{k}"] = boot(d, ALPHA)
                    r[f"lo95_{ref}_{k}"], r[f"hi95_{ref}_{k}"] = boot(d)[1:]
            rows.append(r)
    res = pd.DataFrame(rows)

    share_rows = []
    for (task, name), sh in shares.items():
        r = {"task": task, "model": name}
        for k, m in periods.items():
            for g, v in sh.items():
                r[f"{g}_{k}"] = float(np.nanmean(v[m]))
        share_rows.append(r)
    share_tab = pd.DataFrame(share_rows)

    q3, extra = {}, {}
    for task in tasks:
        real, plac = shares[(task, "hgs")]["REDDIT"], shares[(task, "placebo")]["REDDIT"]
        for k, m in periods.items():
            dd = pd.Series(real[m] - plac[m]).groupby(day[m]).mean().to_numpy()
            q3[(task, k)] = boot(dd, ALPHA) + boot(dd)[1:]
        # 이벤트 행 대 비이벤트 행(같은 날 안에서)
        ev = f["ev"].to_numpy()
        m = test & ev_day
        g = pd.DataFrame({"day": day[m], "s": real[m], "ev": ev[m]})
        dd = (g[g.ev].groupby("day")["s"].mean() - g[~g.ev].groupby("day")["s"].mean()).dropna().to_numpy()
        extra[(task, "event_minus_nonevent_share")] = boot(dd)
        # REDDIT 몫 상위 20% 행에서 hgs와 notext의 풀링 Spearman
        tgt = tasks[task][1] if task == "T2" else (f["real_ret"] - f.groupby("day")["real_ret"].transform("mean")).to_numpy()
        top = test & (real >= np.nanquantile(real[test], 0.8))
        for name in ("hgs", "notext"):
            extra[(task, f"top20_spearman_{name}")] = float(pd.Series(preds[f"{task}|{name}"].to_numpy()[top]).rank()
                                                           .corr(pd.Series(tgt[top]).rank()))

    res.to_csv(out_dir / "results.csv", index=False)
    share_tab.to_csv(out_dir / "mask_shares.csv", index=False)
    pd.DataFrame(hpo_log).to_csv(out_dir / "hpo_log.csv", index=False)
    preds.to_parquet(out_dir / "predictions.parquet", index=False)
    (out_dir / "chosen_params.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False))
    (out_dir / "q3_extra.json").write_text(json.dumps({f"{a}|{b}": v for (a, b), v in {**q3, **extra}.items()}, indent=1))

    print("\n[IC 표] (T1 = 수익률 IC, T2 = 변동성 IC)")
    for _, r in res.iterrows():
        print(f"  {r.task} {r.model:8s} dev {r.ic_dev:.4f}  hold {r.ic_hold:.4f}  all {r.ic_all:.4f}")
    print("\n[마스크 그룹 몫, 전체 테스트]")
    for _, r in share_tab.iterrows():
        print(f"  {r.task} {r.model:8s} " + "  ".join(f"{g} {r[f'{g}_all']:.3f}" for g in GROUPS))

    def line(tag, d, lo, hi, dh, ok):
        return f"  {tag}: dev {d:+.4f} [98.75% {lo:+.4f}, {hi:+.4f}] → holdout {dh:+.4f} → {ok}"
    print("\n[1차 질문]")
    r = res[(res.task == "T1") & (res.model == "hgs")].iloc[0]
    print(line("Q1  T1 hgs − A 수익률 IC", r.d_A_dev, r.lo_A_dev, r.hi_A_dev, r.d_A_hold,
               "개선" if r.lo_A_dev > 0 and r.d_A_hold > 0 else "개선 아님"))
    r = res[(res.task == "T2") & (res.model == "hgs")].iloc[0]
    print(line("Q2  T2 hgs − default 변동성 IC", r.d_default_dev, r.lo_default_dev, r.hi_default_dev, r.d_default_hold,
               "최적화 효과 확인" if r.lo_default_dev > 0 and r.d_default_hold > 0 else "확인 안 됨"))
    for task, tag in (("T1", "Q3a"), ("T2", "Q3b")):
        d, lo, hi, _, _ = q3[(task, "dev")]
        dh = q3[(task, "hold")][0]
        print(line(f"{tag} {task} REDDIT 마스크 몫 hgs − placebo", d, lo, hi, dh,
                   "텍스트 사용 확인" if lo > 0 and dh > 0 else "위약과 구분 안 됨"))
    print("\n[2차]")
    for task in tasks:
        r = res[(res.task == task) & (res.model == "hgs")].iloc[0]
        print(f"  {task} hgs − " + "  ".join(f"{ref} all {r[f'd_{ref}_all']:+.4f} [{r[f'lo95_{ref}_all']:+.4f},{r[f'hi95_{ref}_all']:+.4f}]"
                                          for ref in ("random", "xgboost", "notext")))
        e = extra[(task, "event_minus_nonevent_share")]
        print(f"  {task} 이벤트 행 − 비이벤트 행 REDDIT 몫 {e[0]:+.4f} [{e[1]:+.4f},{e[2]:+.4f}]   "
              f"REDDIT 몫 상위 20% 풀링 Spearman hgs {extra[(task, 'top20_spearman_hgs')]:+.4f} / notext {extra[(task, 'top20_spearman_notext')]:+.4f}")


if __name__ == "__main__":
    main()
