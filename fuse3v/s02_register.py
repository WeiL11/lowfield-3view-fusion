"""Step 2: find where each view sits relative to the transverse view, and each view's
excitation-slab brightness profile, by making all three views agree with one volume.

Alternates (a) least-squares volume from all views with the current geometry,
(b) Adam on per-view offset (3), per-axis scale (3), slab gain profile (24 knots),
global gain, with the volume fixed. Coarse-to-fine: early rounds only compare low
spatial frequencies, which widens the capture range.
Transverse is the reference: its offsets/scales/global gain are fixed.
Output: out/params.json, out/register_log.json
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import *  # noqa

torch.manual_seed(0)


def kweights(op, k0):
    """Gaussian low-pass weight over a view's k-space (physical cycles/mm)."""
    if k0 is None:
        return torch.ones(32, 136, 136)
    ks = []
    for a in range(3):
        k = torch.arange(-op.nk[a] // 2, op.nk[a] // 2, dtype=torch.float32) / op.fov[a]
        ks.append(k)
    kk = ks[0][:, None, None] ** 2 + ks[1][None, :, None] ** 2 + ks[2][None, None, :] ** 2
    return torch.exp(-kk / k0 ** 2)


def main(pass2=None):
    D = load_all(echo=0)
    if pass2 is None:
        pass2 = "pass2" in sys.argv[1:]
    if pass2 and load_support() is None:
        raise SystemExit("pass2 needs out/support.npy (run the support step first)")
    ops = make_ops(OUTD / "params.json" if pass2 else None, support=pass2)
    ys = {v: torch.tensor(D[v]["Y"].mean(0)) for v in VIEWS}
    w0 = {v: 1.0 / (D[v]["s2"] / 3) for v in VIEWS}
    # trainable params: everything except the reference's geometry and global gain
    for v in VIEWS:
        for n, p in ops[v].named_parameters():
            p.requires_grad_(not (v == "tra" and n in ("t", "logscale", "lg")))
    # initial global gains: match DC (k=0) of each view to a tra-only volume
    if not pass2:
        u = cg_ls(ops, {"tra": ys["tra"]}, {"tra": w0["tra"]}, lam=1e-3 * w0["tra"], iters=20)
        for v in ("sag", "cor"):
            with torch.no_grad():
                pred = ops[v](u)[16, 68, 68]
                ops[v].lg.fill_(float(np.log(abs(complex(ys[v][16, 68, 68])) / abs(complex(pred)))))
    log = []
    u = None
    stages = [(0.03, 4), (0.06, 4), (0.12, 3), (None, 3)]
    if pass2:   # second pass: start from first-pass geometry
        stages = [(0.12, 2), (None, 4)]
    t0 = time.time()
    for k0, rounds in stages:
        Wk = {v: kweights(ops[v], k0) for v in VIEWS}
        ws = {v: w0[v] * Wk[v] for v in VIEWS}
        for r in range(rounds):
            with torch.no_grad():
                pass
            u = cg_ls(ops, ys, ws, lam=1e-4 * float(np.mean(list(w0.values()))), iters=25, u0=u)
            params = [p for v in VIEWS for p in ops[v].parameters() if p.requires_grad]
            opt = torch.optim.Adam([
                {"params": [ops[v].t for v in ("sag", "cor")], "lr": 0.3},
                {"params": [ops[v].logscale for v in ("sag", "cor")], "lr": 2e-3},
                {"params": [ops[v].gk for v in VIEWS], "lr": 0.03},
                {"params": [ops[v].lg for v in ("sag", "cor")], "lr": 0.02},
            ])
            for it in range(40):
                opt.zero_grad()
                tot = 0
                for v in VIEWS:
                    res = ops[v](u) - ys[v]
                    tot = tot + (ws[v] * (res.real ** 2 + res.imag ** 2)).sum()
                n_meas = sum(float(ops[v].mask.sum()) * 136 for v in VIEWS)
                loss = tot / n_meas
                # smooth gain profiles (second differences)
                sm = sum(((ops[v].gk[2:] - 2 * ops[v].gk[1:-1] + ops[v].gk[:-2]) ** 2).sum() for v in VIEWS)
                (loss + 1.0 * sm).backward()
                opt.step()
            st = {v: ops[v].state() for v in VIEWS}
            rec = dict(k0=k0, round=r, loss=float(loss), t=time.time() - t0,
                       sag_t=st["sag"]["t"], cor_t=st["cor"]["t"],
                       sag_scale=np.exp(st["sag"]["logscale"]).tolist(),
                       cor_scale=np.exp(st["cor"]["logscale"]).tolist())
            log.append(rec)
            print(json.dumps(rec), flush=True)
    st = {v: ops[v].state() for v in VIEWS}
    (OUTD).mkdir(exist_ok=True)
    if not pass2:
        (OUTD / "params_pass1.json").write_text(json.dumps(st, indent=1))
    (OUTD / "params.json").write_text(json.dumps(st, indent=1))
    (OUTD / "register_log.json").write_text(json.dumps(log, indent=1))
    # per-view normalised residual with the final volume (1.0 = pure noise)
    with torch.no_grad():
        u = cg_ls(ops, ys, w0, lam=1e-4 * float(np.mean(list(w0.values()))), iters=40, u0=u)
        for v in VIEWS:
            res = ops[v](u) - ys[v]
            m = ops[v].mask.expand(32, 136, 136)
            chi = float((res.abs() ** 2)[m].mean() / (D[v]["s2"] / 3))
            print(v, "residual / noise variance =", round(chi, 3))
    np.save(OUTD / "u_register.npy", u.numpy())


if __name__ == "__main__":
    main()
