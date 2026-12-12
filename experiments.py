#!/usr/bin/env python
"""Run the experiments of Sec. 5 on the surrogate benchmarks. Every run appends to results/raw/*.csv and is
skipped when already present (resumable).   python experiments.py <exp> [--datasets ..] [--seeds ..]
exp: main | seq | sens_alpha | sens_seq | scal | noniid | lzkv | tables"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from soulmap import data, nn, federated as F, evaluation as Ev, lzkv, analysis as A
from soulmap.config import Cfg
from soulmap.algmp import algmp_masks, apply_reset

RAW = "results/raw"; os.makedirs(RAW, exist_ok=True)
METHODS = ["SISA", "GradDiff", "RandLabel", "FisherForget", "NSPU*", "SoUL*", "SOUL-MAP"]


def done(path, **key):
    if not os.path.exists(path): return False
    df = pd.read_csv(path)
    for k, v in key.items():
        if k not in df: return False
        df = df[df[k].astype(str) == str(v)]
    return len(df) > 0


def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def prepare(name, seed, cfg, shadow=True, gold=False):
    D = data.load(name, "data/surrogate", cfg)
    cl = data.make_clients(D, cfg.K, cfg.beta, seed)
    th0 = nn.init_params(D.dims, cfg.H, D.C, seed)
    ctx = F.Ctx(D, cl, cfg, th0, None, seed)
    t0 = time.perf_counter(); ctx.P_orig = F.fed_train(th0, ctx, "all"); ctx.t_orig = time.perf_counter() - t0
    rng = np.random.default_rng(seed + 1); atk = None; g = None
    if shadow:
        sh = F.fed_train(th0, ctx, "all", clients=[dict(all=D.idx["shadow_in"])])
        atk = Ev.build_shadow_attacker(sh, D, cfg.H, rng)
    if gold:
        t0 = time.perf_counter(); g = F.fed_train(th0, ctx, "r"); ctx.t_gold = time.perf_counter() - t0
    return ctx, atk, rng, g


def row_extra(r, cfg):
    return dict(CO_MB_round=(r["up"] + r["down"]) / max(r["rounds"], 1) / 1e6, time_s=r["time_s"], cpu_pct=r["cpu_pct"],
                rounds=r["rounds"], energy_proxy_mJ=r["time_s"] * cfg.power_w * 1000)


def exp_main(a, cfg):
    path = f"{RAW}/main.csv"
    for name in a.datasets:
        for seed in a.seeds:
            if done(path, dataset=name, seed=seed, method="SOUL-MAP"): continue
            t0 = time.time(); ctx, atk, rng, gold = prepare(name, seed, cfg, gold=True); H = cfg.H; rows = []
            base = dict(dataset=name, seed=seed)
            rows.append({**base, "method": "Original", **Ev.evaluate(ctx.P_orig, ctx.D, H, atk, rng), "time_s": ctx.t_orig})
            rows.append({**base, "method": "Retrain(gold)", **Ev.evaluate(gold, ctx.D, H, atk, rng), "time_s": ctx.t_gold})
            fns = {"SISA": F.sisa, "GradDiff": F.graddiff, "RandLabel": F.randlabel, "FisherForget": F.fisherforget,
                   "NSPU*": F.nspu_surrogate, "SoUL*": F.soul_prune, "SOUL-MAP": F.soulmap}
            for m in METHODS:
                r = F.timed(fns[m], ctx)
                rows.append({**base, "method": m, **Ev.evaluate(r["models"], ctx.D, H, atk, rng), **row_extra(r, cfg)})
            append(path, rows); print(f"main {name} seed={seed} {time.time()-t0:.0f}s", flush=True)


def proof_time(ctx, P_final, cfg):
    """Time to generate the LZKV proof for the suppression step on this model."""
    D = ctx.D; f = D.idx["forget"]
    M = algmp_masks(ctx.P_orig, D.batch(f), D.y[f], ctx.avail, cfg.H, cfg.alpha)
    Pr = nn.copy_params(ctx.P_orig); apply_reset(Pr, M, ctx.theta0); keys = [k for k in M]
    probs = nn.softmax(nn.predict_logits(P_final, D.batch(f), cfg.H)).mean(0)
    t0 = time.perf_counter()
    pi = lzkv.prove(lzkv.flat(ctx.P_orig, keys), lzkv.flat(Pr, keys), lzkv.flat(ctx.theta0, keys), np.concatenate([M[k].ravel() for k in keys]), probs)
    return time.perf_counter() - t0


SEQ_CFGS = {"Full SOUL-MAP": dict(kind="sm"), "w/o ALGMP (random)": dict(kind="sm", mode="random"),
            "w/o ALGMP (magnitude)": dict(kind="sm", mode="magnitude"), "w/o CUMM": dict(kind="sm", use_cumm=False),
            "w/o ALGMP+CUMM": dict(kind="sm", mode="random", use_cumm=False), "SoUL*": dict(kind="soul")}


def run_seq(ctx, atk, rng, spec, cfg, T, tag, base, path_t, path_f, with_proof=False):
    H = cfg.H; D = ctx.D; hist = []
    def cb(t, P, forgotten):
        fi = np.where(forgotten & (np.isin(np.arange(len(D.y)), D.idx["forget"])))[0]
        m = Ev.evaluate(P, D, H, None, rng, fidx=fi)
        hist.append({**base, "config": tag, "t": t + 1, "FA": m["FA"], "MU": m["MU"], "MIAR_avg": m["MIAR_avg"]})
    kw = {k: v for k, v in spec.items() if k != "kind"}
    r = F.timed(F.soulmap if spec["kind"] == "sm" else F.soul_prune, ctx, T=T, on_request=cb, **kw)
    pt = proof_time(ctx, r["models"], cfg) if with_proof else 0.0
    append(path_t, hist)
    last = hist[-1]
    append(path_f, [{**base, "config": tag, "FA": last["FA"], "MU": last["MU"], "FA_T1": hist[0]["FA"], "FA_drop_pp": hist[0]["FA"] - last["FA"],
                     **row_extra(r, cfg), "lzkv_proof_s": pt}])


def exp_seq(a, cfg):
    pt, pf = f"{RAW}/seq_traj.csv", f"{RAW}/seq_final.csv"
    for seed in a.seeds:
        ctx = None
        for tag, spec in SEQ_CFGS.items():
            if done(pf, seed=seed, config=tag): continue
            if ctx is None: ctx, atk, rng, _ = prepare("ToFU", seed, cfg, shadow=False)
            run_seq(ctx, None, rng, spec, cfg, 10, tag, dict(seed=seed), pt, pf, with_proof=(tag == "Full SOUL-MAP"))
            print("seq", seed, tag, flush=True)


def exp_sens_alpha(a, cfg):
    path = f"{RAW}/sens_alpha.csv"
    for seed in a.seeds:
        ctx = None
        for al in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            if done(path, seed=seed, alpha=al): continue
            if ctx is None: ctx, _, rng, _ = prepare("ToFU", seed, cfg, shadow=False)
            r = F.timed(F.soulmap, ctx, alpha=al)
            append(path, [dict(seed=seed, alpha=al, **{k: v for k, v in Ev.evaluate(r["models"], ctx.D, cfg.H, None, rng).items() if k in ("FA", "MU")}, **row_extra(r, cfg))])
        print("sens_alpha", seed, flush=True)


def exp_sens_seq(a, cfg):
    pt, pf = f"{RAW}/sens_seq_traj.csv", f"{RAW}/sens_seq_final.csv"
    for seed in a.seeds:
        ctx = None
        for par, vals in (("gamma", (0.5, 0.7, 0.9, 0.99)), ("lam", (0.001, 0.005, 0.01, 0.05))):
            for v in vals:
                tag = f"{par}={v}"
                if done(pf, seed=seed, config=tag): continue
                if ctx is None: ctx, _, rng, _ = prepare("ToFU", seed, cfg, shadow=False)
                run_seq(ctx, None, rng, dict(kind="sm", **{par: v}), cfg, 10, tag, dict(seed=seed), pt, pf)
        print("sens_seq", seed, flush=True)


def exp_scal(a, cfg):
    path = f"{RAW}/scal.csv"
    for seed in a.seeds:
        for K in (4, 8, 16, 32, 64):
            if done(path, seed=seed, K=K): continue
            c = Cfg(**{**cfg.__dict__, "K": K}); ctx, _, rng, _ = prepare("ToFU", seed, c, shadow=False); rows = []
            for m, fn in (("SOUL-MAP", F.soulmap), ("SoUL*", F.soul_prune)):
                r = F.timed(fn, ctx); e = Ev.evaluate(r["models"], ctx.D, c.H, None, rng)
                rows.append(dict(seed=seed, K=K, method=m, FA=e["FA"], MU=e["MU"], **row_extra(r, c)))
            append(path, rows); print("scal", seed, K, flush=True)


def exp_noniid(a, cfg):
    path = f"{RAW}/noniid.csv"
    for seed in a.seeds:
        for b in (0.1, 0.3, 0.5, 1.0, 5.0):
            if done(path, seed=seed, beta=b): continue
            c = Cfg(**{**cfg.__dict__, "beta": b}); ctx, _, rng, _ = prepare("ToFU", seed, c, shadow=False); rows = []
            for m, fn in (("SOUL-MAP", F.soulmap), ("SoUL*", F.soul_prune)):
                r = F.timed(fn, ctx); e = Ev.evaluate(r["models"], ctx.D, c.H, None, rng)
                rows.append(dict(seed=seed, beta=b, method=m, FA=e["FA"], MU=e["MU"], **row_extra(r, c)))
            append(path, rows); print("noniid", seed, b, flush=True)


def exp_lzkv(a, cfg):
    """Completeness / soundness audit of LZKV on the suppression step; tamper-detection vs corrupted fraction rho."""
    path = f"{RAW}/lzkv.csv"; rows = []; rng = np.random.default_rng(0)
    for name in a.datasets:
        ctx, atk, r_, _ = prepare(name, 42, cfg, shadow=False); D = ctx.D; f = D.idx["forget"]
        M = algmp_masks(ctx.P_orig, D.batch(f), D.y[f], ctx.avail, cfg.H, cfg.alpha)
        Pr = nn.copy_params(ctx.P_orig); apply_reset(Pr, M, ctx.theta0); keys = list(M)
        Wp, Wr, W0 = (lzkv.flat(x, keys) for x in (ctx.P_orig, Pr, ctx.theta0)); mk = np.concatenate([M[k].ravel() for k in keys])
        res = F.soulmap(ctx)
        probs = nn.softmax(nn.predict_logits(res["models"], D.batch(f), cfg.H)).mean(0)
        t0 = time.perf_counter(); pi = lzkv.prove(Wp, Wr, W0, mk, probs); tp = time.perf_counter() - t0
        t0 = time.perf_counter(); ok, why = lzkv.verify(pi, mk); tv = time.perf_counter() - t0
        rows.append(dict(dataset=name, test="honest", rho=0.0, trials=1, accept_rate=float(ok), prove_s=tp, verify_s=tv,
                         proof_bytes=lzkv.proof_size_bytes(pi), n_params=len(Wp), reset_frac=float((mk == 0).mean()), KL_forget_vs_uniform=pi["kl"]))
        for rho in (0.01, 0.05, 0.1, 0.3, 0.5, 1.0):     # prover publishes a W' whose fraction rho of blocks violates S1
            acc = 0; trials = 100
            for _ in range(trials):
                bad = Wr.copy(); nb = len(bad) // 16; sel = rng.choice(nb, max(1, int(rho * nb)), replace=False)
                for b in sel: bad[b * 16:(b + 1) * 16] += 1.0
                p2 = lzkv.prove(Wp, bad, W0, mk, probs); acc += lzkv.verify(p2, mk)[0]
            rows.append(dict(dataset=name, test="tampered", rho=rho, trials=trials, accept_rate=acc / trials,
                             theory_accept_bound=(1 - rho) ** 16))
        print("lzkv", name, flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def exp_tables(a, cfg):
    T = "results/tables"; os.makedirs(T, exist_ok=True)
    m = pd.read_csv(f"{RAW}/main.csv"); order = ["Original", "Retrain(gold)"] + METHODS
    def piv(col, fn):
        g = m.groupby(["method", "dataset"])[col].agg(["mean", "std"]).reset_index()
        P = g.pivot(index="method", columns="dataset", values="mean"); S = g.pivot(index="method", columns="dataset", values="std")
        P = P.reindex([o for o in order if o in P.index]); P["Avg"] = P.mean(axis=1); S = S.reindex(P.index)
        P.round(2).to_csv(f"{T}/{fn}.csv"); S.round(2).to_csv(f"{T}/{fn}_sd.csv")
    piv("FA", "table4_FA"); piv("MU", "table5_MU"); piv("CO_MB_round", "table6_CO_MB_round"); piv("MIAR_avg", "table9_MIAR_avg")
    for k in ("white_box", "black_box", "shadow", "label_only"):
        g = m.groupby("method")[f"MIAR_{k}"].mean(); g.round(2).to_csv(f"{T}/_miar_{k}.csv")
    mm = pd.concat([pd.read_csv(f"{T}/_miar_{k}.csv").set_index("method").rename(columns={f"MIAR_{k}": k}) for k in ("white_box", "black_box", "shadow", "label_only")], axis=1)
    mm["Avg"] = mm.mean(axis=1); mm.reindex([o for o in order if o in mm.index]).round(2).to_csv(f"{T}/table9_MIAR_by_attack.csv")
    for k in ("white_box", "black_box", "shadow", "label_only"): os.remove(f"{T}/_miar_{k}.csv")
    g = m[~m.method.isin(["Original"])].groupby("method")[["time_s", "cpu_pct", "energy_proxy_mJ"]].agg(["mean", "std"])
    g.columns = ["_".join(c) for c in g.columns]; g = g.reindex([o for o in order if o in g.index])
    g["speedup_vs_SISA"] = g.loc["SISA", "time_s_mean"] / g["time_s_mean"]; g.round(3).to_csv(f"{T}/table7_efficiency.csv")
    # significance (Eqs. 22-23): 25 observations per method = 5 seeds x 5 datasets
    rows = []
    for (b, met) in [("SoUL*", "FA"), ("SoUL*", "MU"), ("SoUL*", "CO_MB_round"), ("SISA", "FA"), ("NSPU*", "FA"), ("SoUL*", "energy_proxy_mJ"), ("SoUL*", "MIAR_avg")]:
        x = m[m.method == "SOUL-MAP"].sort_values(["dataset", "seed"])[met].to_numpy(); y = m[m.method == b].sort_values(["dataset", "seed"])[met].to_numpy()
        rows.append(dict(comparison=f"SOUL-MAP vs {b}", metric=met, **A.pooled_t(x, y)))
    pd.DataFrame(rows).to_csv(f"{T}/table13_significance.csv", index=False)
    def agg(path, by, cols, fn):
        if os.path.exists(path):
            d = pd.read_csv(path); d.groupby(by)[cols].mean().round(3).to_csv(f"{T}/{fn}.csv")
    agg(f"{RAW}/sens_alpha.csv", "alpha", ["FA", "MU", "CO_MB_round"], "table10_alpha")
    agg(f"{RAW}/scal.csv", ["method", "K"], ["FA", "MU", "time_s", "CO_MB_round"], "table11_scalability")
    agg(f"{RAW}/noniid.csv", ["method", "beta"], ["FA", "MU", "CO_MB_round"], "table12_noniid")
    if os.path.exists(f"{RAW}/seq_final.csv"):
        d = pd.read_csv(f"{RAW}/seq_final.csv"); d.groupby("config")[["FA", "MU", "CO_MB_round", "time_s", "FA_drop_pp", "lzkv_proof_s"]].mean().round(3).to_csv(f"{T}/table8_ablation_seq_T10.csv")
        t = pd.read_csv(f"{RAW}/seq_traj.csv"); t.groupby(["config", "t"])[["FA", "MU"]].mean().round(3).to_csv(f"{T}/fig8_continual_trajectory.csv")
    if os.path.exists(f"{RAW}/sens_seq_final.csv"):
        d = pd.read_csv(f"{RAW}/sens_seq_final.csv"); d.groupby("config")[["FA", "MU", "FA_drop_pp"]].mean().round(3).to_csv(f"{T}/table10_gamma_lambda_T10.csv")
    rows = [A.theorem2_row(al) for al in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
    pd.DataFrame(rows).to_csv(f"{T}/theorem2_payload_bound.csv", index=False)
    pd.DataFrame([dict(R=R, sigma=s, delta=d, epsilon=A.eps_thm1(R, s, d)) for R in (10, 30) for s in (1, 2, 5, 10, 20) for d in (1e-5,)]).to_csv(f"{T}/theorem1_epsilon.csv", index=False)
    print("tables written to", T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--datasets", nargs="+", default=list(data.SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(Cfg().seeds)); ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args(); cfg = Cfg(scale=a.scale)
    {"main": exp_main, "seq": exp_seq, "sens_alpha": exp_sens_alpha, "sens_seq": exp_sens_seq, "scal": exp_scal,
     "noniid": exp_noniid, "lzkv": exp_lzkv, "tables": exp_tables}[a.exp](a, cfg)
