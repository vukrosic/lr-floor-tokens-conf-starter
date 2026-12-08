"""Best final learning-rate floor against tokens per parameter.

    python3 analysis/floor_analysis.py [--write-grid 12]

Reads runs/index_rows.jsonl (reused floor-0 rows) and runs/new.jsonl. For each width d, step count s and floor f
the loss is the lowest over the peak learning rates tried (each floor gets its own best peak rate). For each (d, s)
the best floor is the grid minimum and a smooth estimate (parabola through the minimum and its two neighbours,
clamped to [0, top of grid]). Writes runs/summary.json, figs/fig1_floor_vs_tpp.png, figs/fig2_cost.png and,
with --write-grid, grid.jsonl (runs of 10 s or less with expected_val_loss).
"""
import argparse, collections, json, math, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
COLORS = {16: "#1b9e77", 32: "#d95f02", 64: "#7570b3", 128: "#e7298a"}


def load():
    rows = []
    for l in open(P("runs", "index_rows.jsonl")):
        r = json.loads(l); k = r["knobs"]
        rows.append(dict(d=k["d"], s=k["steps"], f=float(k.get("min_lr_frac", 0.0)), lr=round(k["lr"], 4),
                         loss=r["val_loss"], params=r["params"], nonemb=None, sec=r.get("wall_s"), src="reused",
                         tag=None, b=8, sched="cos", decay=None))
    for l in open(P("runs", "new.jsonl")):
        r = json.loads(l); c = r["config"]
        if r.get("diverged") or r.get("val_loss") is None:
            continue
        if c["steps"] > 400:   # the 800-step sweep was stopped (runs over 10 s on a loaded laptop): left out
            continue
        rows.append(dict(d=c["d"], s=c["steps"], f=float(c["min_lr_frac"]), lr=round(c["lr"], 4), loss=r["val_loss"],
                         params=r["params"], nonemb=r["nonemb_params"], sec=r["seconds"], src="new", tag=r["tag"],
                         b=c["batch"], sched=c["sched"], decay=c["decay"] if c["sched"] == "wsd" else None))
    # parameter counts per width from new rows (reused rows have an estimated count)
    pc = {}
    for r in rows:
        if r["nonemb"]:
            pc[r["d"]] = (r["params"], r["nonemb"])
    for r in rows:
        r["params"], r["nonemb"] = pc[r["d"]]
    return rows


def smooth_min(fs, ls):
    i = int(np.argmin(ls))
    if i == 0:
        # boundary: parabola through the first three points, vertex clamped at 0
        x, y = np.array(fs[:3]), np.array(ls[:3])
    elif i == len(fs) - 1:
        return fs[-1], "top edge"
    else:
        x, y = np.array(fs[i - 1:i + 2]), np.array(ls[i - 1:i + 2])
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        return fs[i], "grid"
    v = -b / (2 * a)
    v = min(max(v, 0.0), fs[-1])
    return float(v), ("zero" if v == 0.0 else "interior")


def r2(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    return float(1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))), [float(c) for c in coef]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write-grid", type=int, default=0)
    a = ap.parse_args()
    rows = load()
    cell = collections.defaultdict(dict)   # (d, s) -> f -> (loss, lr)
    lrs = collections.defaultdict(set)
    allrows = rows
    rows = [r for r in allrows if r["sched"] == "cos" and r["b"] == 8]
    for r in rows:
        k = (r["d"], r["s"])
        lrs[k].add(r["lr"])
        cur = cell[k].get(r["f"])
        if cur is None or r["loss"] < cur[0]:
            cell[k][r["f"]] = (r["loss"], r["lr"])
    pc = {r["d"]: (r["params"], r["nonemb"]) for r in rows}
    out = []
    for (d, s), fd in sorted(cell.items()):
        fs = sorted(fd)
        if len(fs) < 4:
            continue
        ls = [fd[f][0] for f in fs]
        tokens = s * 8 * 64
        fbest = fs[int(np.argmin(ls))]
        fsm, kind = smooth_min(fs, ls)
        lr_edge = [f for f in fs if fd[f][1] in (min(lrs[(d, s)]), max(lrs[(d, s)]))]
        out.append(dict(d=d, steps=s, tokens=tokens, params=pc[d][0], nonemb=pc[d][1],
                        tpp=tokens / pc[d][1], tpp_total=tokens / pc[d][0],
                        floors=fs, loss=ls, best_lr={str(f): fd[f][1] for f in fs},
                        best_floor_grid=fbest, best_floor=fsm, kind=kind,
                        loss_f0=fd[0.0][0] if 0.0 in fd else None,
                        cost_f01=(fd[0.1][0] - fd[0.0][0]) if 0.1 in fd and 0.0 in fd else None,
                        cost_f0=(fd[0.0][0] - min(ls)) if 0.0 in fd else None,
                        lr_edge_floors=lr_edge))
    # which variable sets the best floor: R^2 of best floor against log TPP (non-embedding), log TPP (total), log steps
    pts = [o for o in out]
    y = [o["best_floor"] for o in pts]
    fits = {}
    for name, key in (("tpp_nonemb", "tpp"), ("tpp_total", "tpp_total"), ("steps", "steps"), ("tokens", "tokens")):
        fits[name] = r2([math.log10(o[key]) for o in pts], y)
    # two-variable fit: floor = a + b log10(steps) + c log10(non-embedding params); tokens per parameter alone needs c = -b
    X = np.array([[1, math.log10(o["steps"]), math.log10(o["nonemb"])] for o in pts]); Y = np.array(y)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ coef
    cov = (res @ res) / max(1, len(Y) - 3) * np.linalg.inv(X.T @ X)
    fit2 = dict(a=float(coef[0]), b_steps=float(coef[1]), c_params=float(coef[2]),
                se_b=float(math.sqrt(cov[1, 1])), se_c=float(math.sqrt(cov[2, 2])),
                r2=float(1 - (res @ res) / ((Y - Y.mean()) @ (Y - Y.mean()))))
    print("two-variable fit", fit2)
    base = baselines(allrows, cell, out, fits)
    bat = batch_test(allrows)
    # pooled over batch 8 and batch 32 cells: is the best floor set by tokens seen or by steps?
    pool = [(o["tokens"], o["steps"], o["best_floor"]) for o in out] + \
           [(b["tokens"], b["steps"], b["best_floor_b32"]) for b in bat if b["best_floor_b32"] is not None]
    pooled = {k: dict(zip(("r2", "coef"), r2([math.log10(p[i]) for p in pool], [p[2] for p in pool])))
              for k, i in (("tokens", 0), ("steps", 1))}
    pooled = {k: dict(r2=v["r2"], slope=v["coef"][0], intercept=v["coef"][1], n=len(pool)) for k, v in pooled.items()}
    print("pooled with batch 32", pooled)
    summary = dict(cells=out, fit2=fit2, baselines=base, batch_test=bat, pooled=pooled, fits={k: dict(r2=v[0], slope=v[1][0], intercept=v[1][1]) for k, v in fits.items()},
                   n_rows=len(allrows), n_new=sum(r["src"] == "new" for r in allrows),
                   n_reused=sum(r["src"] == "reused" for r in allrows),
                   max_seconds=max((r["sec"] or 0) for r in allrows))
    json.dump(summary, open(P("runs", "summary.json"), "w"), indent=1)
    for o in out:
        print(f"d{o['d']:<4d} s{o['steps']:<4d} tpp {o['tpp']:7.2f} (total {o['tpp_total']:5.2f})  best grid {o['best_floor_grid']:<5g} "
              f"smooth {o['best_floor']:.3f} {o['kind']:9s} cost(0.1-0) {o['cost_f01']:+.4f} cost(0-best) {o['cost_f0']:.4f} "
              f"lr-edge {o['lr_edge_floors']}")
    for k, v in summary["fits"].items():
        print(f"fit best floor ~ log10({k}): R2 {v['r2']:.3f} slope {v['slope']:+.3f}")
    for b in base:
        print(f"baseline {b['name']:34s} mean excess {b['mean']:.4f}  cells {b['n']}  " + " ".join(f"{x:.3f}" for x in b['per_cell']))
    for b in bat:
        print("batch test", b)
    plot(out, summary)
    if a.write_grid:
        write_grid(rows, out, a.write_grid)


def baselines(allrows, cell, out, fits):
    # loss above each main cell's best cosine floor (each floor at its own best peak rate)
    wsd = collections.defaultdict(dict)
    for r in allrows:
        if r["sched"] == "wsd" and r["b"] == 8:
            k = (r["d"], r["s"]); nm = "lin0" if r["decay"] > 0.9 else "wsd20"
            wsd[k][nm] = min(wsd[k].get(nm, 9e9), r["loss"])
    st = fits["steps"][1]
    def at(o, f):
        fs = o["floors"]; j = int(np.argmin([abs(x - f) for x in fs]))
        return o["loss"][j]
    defs = [("Cosine to zero (floor 0)", lambda o: at(o, 0.0) if 0.0 in o["floors"] else None),
            ("Linear decay to zero", lambda o: wsd[(o["d"], o["steps"])].get("lin0")),
            ("Cosine to 10% of peak (floor 0.1)", lambda o: at(o, 0.1) if 0.1 in o["floors"] else None),
            ("WSD, 20% linear cooldown to zero", lambda o: wsd[(o["d"], o["steps"])].get("wsd20")),
            ("Constant rate (floor 1.0)", lambda o: at(o, 1.0) if 1.0 in o["floors"] else None),
            ("Floor from the steps fit (this pack)", lambda o: at(o, max(0.0, st[1] + st[0] * math.log10(o["steps"])))),
            ("Best floor per cell (this pack)", lambda o: min(o["loss"]))]
    res = []
    for name, fn in defs:
        per = []
        for o in out:
            v = fn(o)
            per.append(None if v is None else v - min(o["loss"]))
        ok = [x for x in per if x is not None]
        res.append(dict(name=name, mean=float(np.mean(ok)) if ok else float("nan"), n=len(ok),
                        per_cell=[x if x is not None else float("nan") for x in per],
                        cells=[f"d{o['d']}/s{o['steps']}" for o in out]))
    return res


def batch_test(allrows):
    # batch 32 at s steps has the tokens of batch 8 at 4s steps: does the best floor follow steps or tokens?
    g = collections.defaultdict(dict)
    for r in allrows:
        if r["sched"] != "cos":
            continue
        k = (r["d"], r["b"], r["s"])
        if r["loss"] < g[k].get(r["f"], 9e9):
            g[k][r["f"]] = r["loss"]
    out = []
    for (d, b, s), fd in sorted(g.items()):
        if b != 32 or len(fd) < 6:
            continue
        def best(k):
            if k not in g or len(g[k]) < 6:
                return None
            fs = sorted(g[k]); return smooth_min(fs, [g[k][f] for f in fs])[0]
        out.append(dict(d=d, steps=s, tokens=s * b * 64, best_floor_b32=best((d, 32, s)),
                        best_floor_b8_same_steps=best((d, 8, s)), best_floor_b8_same_tokens=best((d, 8, 4 * s))))
    return out


def plot(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    # (a) loss above each cell's best, against floor, for width 32
    cmap = plt.get_cmap("viridis")
    d32 = [o for o in out if o["d"] == 32]
    for i, o in enumerate(d32):
        m = min(o["loss"])
        c = cmap(i / max(1, len(d32) - 1))
        ax[0].plot(o["floors"], [l - m for l in o["loss"]], "o-", ms=3.5, color=c,
                   label=f"{o['steps']} steps, {o['tokens'] / 1e3:.0f}k tokens ({o['tpp']:.2g} tok/param)")
        ax[0].plot([o["best_floor_grid"]], [0], "*", ms=9, color=c)
    ax[0].set_xlabel("final learning rate as a fraction of peak (floor)")
    ax[0].set_ylabel("loss above the best floor (nats)")
    ax[0].set_title("(a) width 32: the best floor falls from 0.5 to 0.1")
    ax[0].set_yscale("symlog", linthresh=0.005)
    ax[0].legend(fontsize=7, frameon=False)
    # (b) best floor vs tokens per non-embedding parameter
    for d in sorted({o["d"] for o in out}):
        oo = sorted([o for o in out if o["d"] == d], key=lambda o: o["tpp"])
        ax[1].plot([o["tpp"] for o in oo], [o["best_floor"] for o in oo], "o-", color=COLORS.get(d), ms=4,
                   label=f"width {d} ({oo[0]['nonemb'] / 1e3:.0f}k params)")
    f = summary["fits"]["tpp_nonemb"]
    xs = np.logspace(math.log10(min(o["tpp"] for o in out)), math.log10(max(o["tpp"] for o in out)), 50)
    ax[1].plot(xs, np.clip(f["intercept"] + f["slope"] * np.log10(xs), 0, None), "k--", lw=1,
               label=f"one line in log T: R² {f['r2']:.2f}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("tokens per non-embedding parameter T")
    ax[1].set_ylabel("best floor")
    ax[1].set_title("(b) against tokens per parameter the widths split")
    ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(P("figs", "fig1_floor_vs_tpp.png"), dpi=150)
    # Figure 2: (a) the same best floors against tokens seen, with the batch-32 cells; (b) gain over floor 0
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for d in sorted({o["d"] for o in out}):
        oo = sorted([o for o in out if o["d"] == d], key=lambda o: o["tokens"])
        ax[0].plot([o["tokens"] for o in oo], [o["best_floor"] for o in oo], "o-", color=COLORS.get(d), ms=4, label=f"width {d}, batch 8")
        ax[1].plot([o["tokens"] for o in oo], [o["cost_f0"] for o in oo], "o-", color=COLORS.get(d), ms=4, label=f"width {d}: best floor")
        ax[1].plot([o["tokens"] for o in oo], [-o["cost_f01"] for o in oo], "s:", color=COLORS.get(d), ms=3, mfc="none")
    bat = [b for b in summary["batch_test"] if b["best_floor_b32"] is not None]
    ax[0].plot([b["tokens"] for b in bat], [b["best_floor_b32"] for b in bat], "ks", mfc="none", ms=6, label="width 16/32, batch 32")
    pl = summary["pooled"]["tokens"]
    xs = np.logspace(math.log10(min(o["tokens"] for o in out)), math.log10(max(o["tokens"] for o in out)), 50)
    ax[0].plot(xs, np.clip(pl["intercept"] + pl["slope"] * np.log10(xs), 0, None), "k--", lw=1,
               label=f"one line in log tokens: R² {pl['r2']:.2f}")
    ax[0].set_xscale("log"); ax[0].set_xlabel("training tokens")
    ax[0].set_ylabel("best floor")
    ax[0].set_title("(a) against tokens seen the widths share one trend")
    ax[0].set_ylim(0.1, 1.38)
    ax[0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
    ax[1].plot([], [], "s:", color="gray", mfc="none", ms=3, label="floor 0.1 (dotted)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("training tokens")
    ax[1].set_ylabel("loss gain over floor 0 (nats)")
    ax[1].set_title("(b) the gain of a floor above 0 shrinks with tokens")
    ax[1].set_ylim(bottom=0)
    ax[1].legend(fontsize=7, frameon=False)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(P("figs", "fig2_tokens.png"), dpi=150)


def write_grid(rows, out, n):
    # floors 0, 0.1, 0.3 at each cell's best rate for floor 0, in 4 cells spread over T, runs of 10 s or less
    new = {(r["d"], r["s"], r["f"], r["lr"]): r for r in rows if r["src"] == "new" and (r["sec"] or 99) <= 10}
    picks = sorted(out, key=lambda o: o["tpp"])
    idx = np.linspace(0, len(picks) - 1, 4).round().astype(int)
    grid = []
    for i in idx:
        o = picks[i]
        lr = o["best_lr"][str(0.0)]
        for f in (0.0, 0.1, 0.3):
            r = new.get((o["d"], o["steps"], f, lr))
            if r is None:
                continue
            args = {"d": o["d"], "layers": 2, "seq": 64, "batch": 8, "steps": o["steps"], "eval_tokens": 16384,
                    "lr": lr, "min_lr_frac": f, "data": "fineweb_v1024"}
            grid.append({"tag": r["tag"], "args": args, "expected_val_loss": r["loss"], "seconds": r["sec"]})
    grid = grid[:n]
    with open(P("grid.jsonl"), "w") as fh:
        for g in grid:
            fh.write(json.dumps(g) + "\n")
    print(f"wrote {len(grid)} rows to grid.jsonl")


if __name__ == "__main__":
    main()
