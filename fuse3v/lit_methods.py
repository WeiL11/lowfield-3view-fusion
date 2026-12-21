"""Follow-up experiments suggested by the literature survey (INR/survey). Same subjects,
forward model, splits and scoring as methods_g.py; every setting picked on the two
validation subjects only.

  inr_zs      INR (same multi-resolution grid), stopping point chosen PER SUBJECT without
              truth: 15% of each view's measured phase-encode lines are held out; fit on the
              rest, track the held-out k-space error, stop at its minimum (patience 40),
              then refit on all data for that many iterations (ZS-SSL style).     [E1a]
  inr_zs_cap  inr_zs with the grid capacity picked on the validation subjects.       [E1b]
  inr_tv      INR + total-variation penalty, held-out stopping as inr_zs.            [E1c]
  gauss_w     3D Gaussians as before but splatted into a 7x7x7 window with a smooth
              taper (no hard cut-off at +-2 voxels). Separates "truncation" from size.
  gauss_sf    gauss_w + closed-form spectral penalty (GSVR-inspired): a Gaussian's Fourier
              transform is analytic, so the fraction of its energy outside every view's
              measured band (along that view's thick axis) is computed exactly and
              penalised.                                                           [E2]
  gabor       Gaussians times cos(2 pi f.x + phase) (Gabor primitives): spectrum centred
              at +-f, same analytic out-of-band penalty on the shifted lobes.       [E3]
Usage: python gen/lit_methods.py <subject|real> <method> [split ...]
       python gen/lit_methods.py tune <method>
"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage as ndi
G = Path(__file__).resolve().parent
sys.path.insert(0, str(G))
from core import *  # noqa
import s04_methods as M
import methods_g as MG

LIT = G / "lit_settings.json"
VAL = ["val_shapes", "val_brain"]
CAPS = {   # E1b candidates: (levels, F, hidden); c0 = the existing setting
    "c0": ((8, 12, 18, 27, 40, 60, 90, 136), 2, 64),
    "c1": ((8, 12, 18, 27, 40, 60, 90, 136), 4, 64),
    "c2": ((8, 12, 18, 27, 40, 60, 90), 2, 64),
    "c3": ((8, 12, 18, 27, 40, 60), 2, 64),
    "c4": ((8, 12, 18, 27, 40, 60, 90, 136), 4, 128),
}


def lit_settings():
    return json.loads(LIT.read_text()) if LIT.exists() else {}


def nrmse(t, u):
    E = ndi.binary_dilation(t > 0, iterations=2)
    u = u.numpy() if torch.is_tensor(u) else u
    return float(np.linalg.norm((u - t)[E]) / np.linalg.norm(t[E]))


# ------------------------------------------------------------------ primitives (E2, E3)
def quat_R(q):
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


class Prims(torch.nn.Module):
    """Gaussians (gabor=False) or Gabor primitives on the voxel grid. Each primitive is
    splatted into a (2 rad + 1)^3 window and multiplied by a smooth taper that reaches 0
    at rad + 0.5 voxels, so there is no hard edge."""
    def __init__(self, init_vol, support, stride=2, rad=3, gabor=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        idx = np.argwhere(support)
        idx = idx[(idx % stride == 0).all(1)]
        self.n, self.rad, self.gabor = len(idx), rad, gabor
        self.mu = torch.nn.Parameter(torch.tensor(idx, dtype=torch.float32))
        self.logs = torch.nn.Parameter(torch.full((self.n, 3), math.log(0.6 * stride)))
        q = torch.zeros(self.n, 4); q[:, 0] = 1
        self.q = torch.nn.Parameter(q)
        self.a = torch.nn.Parameter(torch.tensor(init_vol[tuple(idx.T)], dtype=torch.float32) * 0.5)
        if gabor:   # small random start: at f = 0 the gradient w.r.t. f vanishes
            self.fr = torch.nn.Parameter(0.05 * torch.randn(self.n, 3, generator=g))
            self.ph = torch.nn.Parameter(torch.zeros(self.n))
        r = torch.arange(-rad, rad + 1)
        off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        self.register_buffer("off", off)

    def scales(self):
        return torch.exp(self.logs).clamp(0.3, 2.5)

    def freqs(self):   # cycles / voxel, |f_i| < 0.5 (grid Nyquist)
        return 0.5 * torch.tanh(self.fr)

    def render(self):
        R, s = quat_R(self.q), self.scales()
        base = self.mu.round().detach()
        vox = base[:, None, :] + self.off[None].float()
        d = vox - self.mu[:, None, :]
        loc = torch.einsum("nkj,nji->nki", d, R) / s[:, None, :]
        r2 = (d ** 2).sum(-1)
        taper = torch.clamp(1 - r2 / (self.rad + 0.5) ** 2, min=0) ** 2
        val = self.a[:, None] * torch.exp(-0.5 * (loc ** 2).sum(-1)) * taper
        if self.gabor:
            val = val * torch.cos(2 * math.pi * (d * self.freqs()[:, None, :]).sum(-1) + self.ph[:, None])
        vi = vox.long()
        ok = ((vi >= 0) & (vi < torch.tensor(GRID, device=vi.device))).all(-1)
        flat = (vi[..., 0] * GRID[1] + vi[..., 1]) * GRID[2] + vi[..., 2]
        ntot = GRID[0] * GRID[1] * GRID[2]
        out = torch.zeros(ntot, device=val.device)
        out = out.index_add(0, flat.clamp(0, ntot - 1).reshape(-1), (val * ok).reshape(-1))
        return out.view(GRID)

    def out_of_band(self, bands, tau=0.02):
        """Closed form. A Gaussian with covariance S = R diag(s^2) R^T has spectrum
        exp(-2 pi^2 k^T S k): along axis a its spectral marginal is normal with std
        sqrt((S^-1)_aa) / (2 pi) (cycles/voxel), centred at f_a for a Gabor lobe. A view
        with thick axis a measures |k_a| <= kb. Fraction outside = P(|N(f_a, sd)| > kb).
        Per primitive the best-covering view counts (soft minimum); energy-weighted mean."""
        R, s = quat_R(self.q), self.scales()
        sinv = (R ** 2 / (s[:, None, :] ** 2)).sum(-1)          # (n, 3): (S^-1)_aa
        sd = torch.sqrt(sinv) / (2 * math.pi)
        f = self.freqs() if self.gabor else torch.zeros_like(sd)
        Phi = lambda x: 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        outs = []
        for a, kb in bands:
            fa, sa = f[:, a].abs(), sd[:, a]
            outs.append(Phi((-kb - fa) / sa) + 1 - Phi((kb - fa) / sa))
        o = torch.stack(outs, 1)
        e = -tau * torch.logsumexp(-o / tau, 1)                  # soft minimum over views
        en = self.a ** 2 * s.prod(1)
        return (en * e).sum() / en.sum().detach()


def bands_for(sub, views):
    """(common-grid axis, measured band in cycles/voxel) of each view's thick direction"""
    return [(sub.ops[v].axes[0], 0.5 * DX / sub.ops[v].dp) for v in views]


# ------------------------------------------------------------------ one fitting loop for all
def holdout_masks(sub, ys, frac, seed):
    """split each view's measured phase-encode lines into fit / held-out (k-space weights)"""
    rng = np.random.default_rng(seed + 7)
    fit, val = {}, {}
    for v in ys:
        m = sub.ops[v].mask.numpy()                     # (32, 136, 1)
        h = (rng.random(m.shape) < frac) & (m > 0)
        fit[v] = torch.tensor(((m > 0) & ~h).astype(np.float32))
        val[v] = torch.tensor(h.astype(np.float32))
    return fit, val


def make_model(sub, kind, cfg, init, scale, seed):
    dev = M.MPS
    if kind.startswith("inr"):
        lv, F, hid = CAPS[cfg.get("cap", "c0")]
        model = M.MultiResGrid(levels=lv, F=F, hidden=hid).to(dev)
        opt = torch.optim.Adam([{"params": model.grids.parameters(), "lr": 1e-2},
                                {"params": model.mlp.parameters(), "lr": 1e-3}])
    else:
        model = Prims(init / scale, sub.support, gabor=(kind == "gabor"), seed=seed).to(dev)
        with torch.no_grad():
            Sm = torch.tensor(sub.support, device=dev)
            r = model.render()
            target = torch.tensor(init / scale, dtype=torch.float32, device=dev)
            model.a.mul_((target[Sm] * r[Sm]).sum() / (r[Sm] ** 2).sum())
        groups = [{"params": [model.a], "lr": 1e-3}, {"params": [model.mu], "lr": 1e-3},
                  {"params": [model.logs, model.q], "lr": 1e-3}]
        if kind == "gabor":
            groups.append({"params": [model.fr, model.ph], "lr": 3e-3})
        opt = torch.optim.Adam(groups)
    return model, opt


def fit(sub, ys, ws, kind, cfg, iters, seed=0, wfit=None, wval=None, stop_at=None,
        patience=None, eval_fn=None, eval_every=None):
    """Adam with a cosine schedule over `iters`. wfit/wval: k-space weights (held-out).
    stop_at: run only that many iterations (same schedule). Returns u, info."""
    torch.manual_seed(seed)
    dev = M.MPS
    init = MG.ls(sub, ys, ws).numpy()
    scale = float(np.percentile(init[sub.support], 99))
    model, opt = make_model(sub, kind, cfg, init, scale, seed)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.1 * opt.param_groups[0]["lr"])
    nmeas = sum(float(sub.ops[v].mask.sum()) * 136 for v in ys)
    idx = np.argwhere(sub.support)
    xyz = torch.tensor((idx - np.array(GRID) / 2) / (np.array(GRID) / 2), dtype=torch.float32, device=dev)
    idx = torch.tensor(idx, device=dev)
    lam_tv = cfg.get("tv", 0.0) * sub.w1
    lam_sb = cfg.get("sb", 0.0)
    bands = bands_for(sub, ys)
    eps_tv = 0.01 * float(np.abs(init).max())

    def volume():
        if kind.startswith("inr"):
            u = torch.zeros(GRID, device=dev)
            return u.index_put((idx[:, 0], idx[:, 1], idx[:, 2]), model(xyz) * scale)
        return model.render() * scale

    best, best_it, best_u, hist, curve = float("inf"), 0, None, [], []
    n_run = stop_at or iters
    for it in range(1, n_run + 1):
        u = volume().to("cpu")
        tot, totv = 0, 0.0
        for v, y in ys.items():
            r = sub.ops[v](u) - y
            e = r.real ** 2 + r.imag ** 2
            if wfit is not None:
                tot = tot + ws[v] * (e * wfit[v]).sum()
                totv += float(ws[v] * (e.detach() * wval[v]).sum())
            else:
                tot = tot + ws[v] * e.sum()
        loss = 0.5 * tot / nmeas
        if lam_tv:
            loss = loss + lam_tv * M.tv(u * sub.S, eps_tv) / nmeas
        if lam_sb:
            loss = loss + lam_sb * model.out_of_band(bands)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if wval is not None:
            hist.append(totv)
            if totv < best:
                best, best_it = totv, it
            elif patience and it - best_it >= patience:
                break
        if eval_fn and it % eval_every == 0:
            with torch.no_grad():
                curve.append(dict(it=it, err=eval_fn(volume().cpu() * sub.S)))
            print(f"  {sub.name} {kind} {cfg} it {it} err {curve[-1]['err']:.4f}", flush=True)
    with torch.no_grad():
        u = volume().cpu() * sub.S
    info = dict(iters_run=it, curve=curve)
    if wval is not None:
        info.update(best_it=best_it, heldout=hist)
    if lam_sb:
        with torch.no_grad():
            info["out_of_band"] = float(model.out_of_band(bands))
    return u, info


def fit_zs(sub, ys, ws, kind, cfg, seed=0, tmax=400, frac=0.15, patience=40):
    """held-out stopping, then refit on all data for best_it iterations (same schedule)"""
    wfit, wval = holdout_masks(sub, ys, frac, seed)
    _, i1 = fit(sub, ys, ws, kind, cfg, tmax, seed=seed, wfit=wfit, wval=wval, patience=patience)
    T = max(i1["best_it"], 5)
    u, i2 = fit(sub, ys, ws, kind, cfg, tmax, seed=seed, stop_at=T)
    return u, dict(chosen_iters=T, heldout=i1["heldout"][::5], phase1_iters=i1["iters_run"])


# ------------------------------------------------------------------ driver
def run(sub, method, split, st):
    ys, ws = sub.split(split)
    kind_in = "full" if len(M.SPLITS[split][1]) == 3 else "rep0"
    seed = 1 if split == "rep1" else 0
    t = time.time()
    if method == "inr_zs":
        u, info = fit_zs(sub, ys, ws, "inr", {"cap": "c0"}, seed=seed)
    elif method == "inr_zs_cap":
        u, info = fit_zs(sub, ys, ws, "inr", {"cap": st["inr_zs_cap"]["cap"]}, seed=seed)
    elif method == "inr_tv":
        f = MG.settings()["by_input"][kind_in]["tv"]["f"]
        cfg = {"cap": "c0", "tv": st["inr_tv"][kind_in]["k"] * f}
        u, info = fit_zs(sub, ys, ws, "inr", cfg, seed=seed)
        info["cfg"] = cfg
    elif method in ("gauss_w", "gauss_sf", "gabor"):
        c = st[method][kind_in]
        kind = "gabor" if method == "gabor" else "gauss"
        u, info = fit(sub, ys, ws, kind, {"sb": c.get("sb", 0.0)}, c["iters"], seed=seed)
        info["cfg"] = c
    else:
        raise SystemExit("unknown method " + method)
    info = dict(info, t=time.time() - t, settings_from="validation subjects only")
    return u, info


# ------------------------------------------------------------------ tuning on validation subjects
def tune(method):
    st = lit_settings()
    subs = {n: MG.Subject(n) for n in VAL}
    rec = st.setdefault(method + "_curve", {})
    if method == "inr_zs_cap":                     # E1b: capacity, held-out stopping
        for cap in CAPS:
            errs = []
            for n, s in subs.items():
                for split in ("full", "rep0"):
                    ys, ws = s.split(split)
                    u, info = fit_zs(s, ys, ws, "inr", {"cap": cap})
                    errs.append(nrmse(s.truth, u))
                    print(method, cap, n, split, round(errs[-1], 4), "iters", info["chosen_iters"], flush=True)
            rec[cap] = errs
        best = min(rec, key=lambda c: np.mean(rec[c]))
        st[method] = {"cap": best, "gain_vs_c0": float(1 - np.mean(rec[best]) / np.mean(rec["c0"]))}
    elif method == "inr_tv":                       # E1c: TV strength (relative to the TV setting)
        out = {}
        for kind, split in (("full", "full"), ("rep0", "rep0")):
            f = MG.settings()["by_input"][kind]["tv"]["f"]
            for k in (0.03, 0.1, 0.3, 1.0):
                errs = []
                for n, s in subs.items():
                    ys, ws = s.split(split)
                    u, _ = fit_zs(s, ys, ws, "inr", {"cap": "c0", "tv": k * f})
                    errs.append(nrmse(s.truth, u))
                rec[f"{kind}_{k}"] = errs
                print(method, kind, k, [round(e, 4) for e in errs], flush=True)
            out[kind] = {"k": min((0.03, 0.1, 0.3, 1.0), key=lambda k: np.mean(rec[f"{kind}_{k}"]))}
        st[method] = out
    else:                                          # primitives: penalty strength + stopping point
        kind = "gabor" if method == "gabor" else "gauss"
        sbs = (0.0,) if method == "gauss_w" else (1.0, 10.0)
        T, every = 400, 50
        out = {}
        for split in ("full", "rep0"):
            best = None
            for sb in sbs:
                curves = []
                for n, s in subs.items():
                    ys, ws = s.split(split)
                    _, info = fit(s, ys, ws, kind, {"sb": sb}, T, eval_fn=lambda u, s=s: nrmse(s.truth, u),
                                  eval_every=every)
                    curves.append([c["err"] for c in info["curve"]])
                m = np.mean(curves, 0)
                its = list(range(every, T + 1, every))
                rec[f"{split}_{sb}"] = dict(its=its, nrmse=m.tolist())
                k = int(np.argmin(m))
                print(method, split, sb, "best", its[k], round(float(m[k]), 4), flush=True)
                if best is None or m[k] < best[0]:
                    best = (float(m[k]), sb, its[k])
            out[split] = {"sb": best[1], "iters": best[2], "val_nrmse": best[0]}
        st[method] = out
    cur = lit_settings()          # the other chain may have written meanwhile: merge, don't overwrite
    cur[method], cur[method + "_curve"] = st[method], rec
    LIT.write_text(json.dumps(cur, indent=1))
    print("chosen", method, st[method], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        for m in sys.argv[2:]:
            tune(m)
        raise SystemExit
    name, method = sys.argv[1], sys.argv[2]
    splits = sys.argv[3:] or (["full", "rep0"] if name != "real" else list(M.SPLITS))
    sub = MG.Subject(name)
    st = lit_settings()
    for split in splits:
        u, info = run(sub, method, split, st)
        sub.save(method if name != "real" else f"g_{method}", split, u, info)
