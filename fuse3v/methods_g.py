"""Reconstruction methods that run on ANY subject (synthetic test subjects or the real
phantom) with settings fixed in advance (picked on the two validation subjects only).

Subject = the three views' raw k-space (3 repeats), the object support, the fitted
geometry. Methods:
  ls_smooth   k-space least squares + smoothness            (classical, per subject)
  tv          k-space least squares + total variation       (classical, per subject)
  pnp         plug-and-play: exact data consistency alternated with the denoiser that
              was trained once on random shapes            (learned prior, physics-exact)
  direct      SynthSR-style network, views' own images -> volume (learned, trained once)
  direct_dc   direct + data-consistency step (output kept close to the network, but
              must reproduce the measured k-space)
  inr_grid    neural field (multi-resolution feature grid + small MLP) fitted to the
              k-space of all views through the exact forward model; early stopping
              (iteration count) is its only setting        (self-supervised, per subject)
  gauss       3D Gaussians splatted onto the grid, same fit (per subject)
  smore / smore_dc  SMORE-style self-supervised SR: per view, a 2D net learns
              thick->thin from the view's own in-plane resolution; views averaged
              (+ data consistency)                         (self-supervised, per subject)
Usage: python gen/methods_g.py <subject|real> <method> [split ...]
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
G = Path(__file__).resolve().parent
sys.path.insert(0, str(G))
from core import *  # noqa
import s04_methods as M
import nets

PARAMS = OUTD / "params.json"
SETTINGS = G / "settings.json"


def fov_mask(op):
    inside = torch.ones(GRID, dtype=torch.bool)
    for a in range(3):
        c, s = op.axes[a], op.signs[a]
        n = GRID[c]
        x = (torch.arange(n, dtype=torch.float64) - n / 2) * DX
        q = s * torch.exp(op.logscale[a]) * x - op.t[a]
        shape = [1, 1, 1]; shape[c] = n
        inside &= (q.abs() <= op.fov[a] / 2).view(shape)
    return inside.float()


class Subject:
    def __init__(self, name):
        self.name = name
        if name == "real":
            D = M.data()
            self.Y = {v: D[v]["Y"] for v in VIEWS}
            self.support = load_support().numpy() > 0
            self.truth = None
            self.out = M.OUT
        else:
            d = np.load(G / "subjects" / f"{name}.npz")
            self.Y = {v: d[f"Y_{v}"] for v in VIEWS}
            self.support = d["support"]
            self.truth = d["truth"]
            self.out = G / "rec" / name
            self.out.mkdir(parents=True, exist_ok=True)
        S = torch.tensor(self.support.astype(np.float32))
        self.S = S
        self.ops = make_ops(PARAMS, support=False)
        self.ops_ns = make_ops(PARAMS, support=False)
        for v in VIEWS:
            self.ops[v].support = S
            self.ops[v].freeze("cpu")
        mask = {v: self.ops[v].mask[:, :, 0].numpy() for v in VIEWS}
        self.s2 = {v: noise_var(self.Y[v], mask[v]) for v in VIEWS}
        self.w1 = float(np.mean([1 / self.s2[v] for v in VIEWS]))
        ys, _ = self.split("full")
        nat = np.mean([native_image(self.ops_ns[v], ys[v]).numpy() for v in VIEWS], 0)
        self.scale = float(np.percentile(nat[self.support], 99))

    def split(self, split):
        views, reps = M.SPLITS[split]
        ys = {v: torch.tensor(self.Y[v][reps].mean(0)) for v in views}
        ws = {v: len(reps) / self.s2[v] for v in views}
        return ys, ws

    def save(self, method, split, u, info):
        u = u.detach().cpu().numpy() if torch.is_tensor(u) else u
        np.save(self.out / f"{method}__{split}.npy", (u * self.support).astype(np.float32))
        (self.out / f"{method}__{split}.json").write_text(json.dumps(info, indent=1))
        print(self.name, method, split, json.dumps({k: v for k, v in info.items() if k != "curve"}), flush=True)


# ------------------------------------------------------------------ classical
def ls(sub, ys, ws, lg=1e3, iters=40):
    return cg_ls(sub.ops, ys, ws, lam=1e-3 * sub.w1, lam_grad=lg * sub.w1, S=sub.S, iters=iters)


def tv(sub, ys, ws, f):
    u0 = ls(sub, ys, ws)
    return M.tv_solve(sub.ops, ys, ws, f * sub.w1, u0)


def dc(sub, ys, ws, f, lam):
    """data consistency around a prior estimate f: min sum w|A u - y|^2 + lam w1 |u - f|^2,
    solved as u = f + d (d from zero by CG): the network may only change what the data
    do not pin down well, and must reproduce what they do."""
    f = torch.as_tensor(f, dtype=torch.float32) * sub.S
    res = {v: y - sub.ops[v](f) for v, y in ys.items()}
    d = cg_ls(sub.ops, res, ws, lam=lam * sub.w1, iters=30)
    return f + d


# ------------------------------------------------------------------ plug-and-play
_NET = {}


def denoiser():
    if "d" not in _NET:
        _NET["d"] = nets.load_denoiser()
    return _NET["d"]


def pnp(sub, ys, ws, lam, s_hi=0.15, s_lo=0.03, K=8, sig_ref=0.1):
    """half-quadratic splitting (DPIR-style): z = D(u, sigma_k); u = argmin data + mu_k |u - z|^2,
    mu_k = lam * w1 * (sig_ref / sigma_k)^2, sigma_k geometric from s_hi to s_lo"""
    net = denoiser()
    u = ls(sub, ys, ws, lg=1e5)
    sig = np.geomspace(s_hi, s_lo, K)
    for k in range(K):
        z = nets.denoise(net, u / sub.scale, float(sig[k])) * sub.scale * sub.S
        mu = lam * (sig_ref / sig[k]) ** 2
        u = dc(sub, ys, ws, z, mu)
    return u


# ------------------------------------------------------------------ direct (SynthSR-style)
_C = {}


def native_noise_factor(v, op):
    """image-domain std of a view's own image per unit k-space noise variance (numerical)"""
    if v not in _C:
        rng = np.random.default_rng(0)
        m = op.mask.numpy()
        n = fft3c(rng.normal(size=(32, 136, 136)) / np.sqrt(32 * 136 * 136)) * m
        img = native_image(op, torch.tensor(n.astype(np.complex64))).numpy()
        inside = fov_mask(op).numpy() > 0
        c = np.array(GRID) // 2
        sl = np.s_[c[0] - 20:c[0] + 20, c[1] - 20:c[1] + 20, c[2] - 20:c[2] + 20]
        _C[v] = float(img[sl][inside[sl]].std())
    return _C[v]


def direct_inputs(sub, split):
    views, reps = M.SPLITS[split]
    ys, _ = sub.split(split)
    imgs, sigs, pres = [], [], []
    for v in VIEWS:
        if v in views:
            op = sub.ops_ns[v]
            pr = fov_mask(op)
            img = native_image(op, ys[v]) / sub.scale
            s = native_noise_factor(v, op) * np.sqrt(sub.s2[v] / len(reps)) / sub.scale
            imgs.append(img * pr); sigs.append(pr * s); pres.append(pr)
        else:
            z = torch.zeros(GRID)
            imgs.append(z); sigs.append(z); pres.append(z)
    return torch.stack(imgs + sigs + pres)[None]


def direct(sub, split):
    if "x" not in _NET:
        _NET["x"] = nets.load_direct()
    inp = direct_inputs(sub, split).to(nets.DEV)
    with torch.no_grad():
        xp, s = nets.pad8(inp)
        out = nets.direct_forward(_NET["x"], xp)[0, 0, :s[0], :s[1], :s[2]].cpu()
    return out * sub.scale * sub.S


# ------------------------------------------------------------------ INR and 3D Gaussians
def field(sub, ys, ws, kind, iters, seed=0, eval_fn=None, eval_every=None):
    """Same recipe as s04_methods.field_train (real data), for any subject: the model is
    rendered on the grid, passed through the exact MRI forward model (CPU; MPS complex
    backward is wrong in torch 2.9) and fitted to every view's k-space, noise-weighted.
    eval_fn(u) is called every eval_every iterations (used only on validation subjects)."""
    import math
    torch.manual_seed(seed)
    dev = M.MPS
    init = ls(sub, ys, ws).numpy()
    nmeas = sum(float(sub.ops[v].mask.sum()) * 136 for v in ys)
    scale = float(np.percentile(init[sub.support], 99))
    idx = np.argwhere(sub.support)
    xyz = torch.tensor((idx - np.array(GRID) / 2) / (np.array(GRID) / 2), dtype=torch.float32, device=dev)
    idx = torch.tensor(idx, device=dev)
    if kind == "inr_grid":
        model = M.MultiResGrid().to(dev)
        opt = torch.optim.Adam([{"params": model.grids.parameters(), "lr": 1e-2},
                                {"params": model.mlp.parameters(), "lr": 1e-3}])
    elif kind == "gauss":
        model = M.Gaussians(init / scale, support=sub.support).to(dev)
        with torch.no_grad():   # overlapping Gaussians add up: rescale amplitudes once
            Sm = torch.tensor(sub.support, device=dev)
            r = model.render()
            target = torch.tensor(init / scale, dtype=torch.float32, device=dev)
            model.a.mul_((target[Sm] * r[Sm]).sum() / (r[Sm] ** 2).sum())
        opt = torch.optim.Adam([{"params": [model.a], "lr": 1e-3}, {"params": [model.mu], "lr": 1e-3},
                                {"params": [model.logs, model.q], "lr": 1e-3}])
    else:
        raise ValueError(kind)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.1 * opt.param_groups[0]["lr"])

    def volume():
        if kind == "gauss":
            return model.render() * scale
        u = torch.zeros(GRID, device=dev)
        return u.index_put((idx[:, 0], idx[:, 1], idx[:, 2]), model(xyz) * scale)
    curve = []
    for it in range(1, iters + 1):
        u = volume().to("cpu")
        tot = 0
        for v, y in ys.items():
            r = sub.ops[v](u) - y
            tot = tot + ws[v] * (r.real ** 2 + r.imag ** 2).sum()
        loss = 0.5 * tot / nmeas
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if eval_fn and it % eval_every == 0:
            with torch.no_grad():
                curve.append(dict(it=it, loss=float(loss), err=eval_fn(volume().cpu() * sub.S)))
            print(f"  {sub.name} {kind} it {it} loss {float(loss):.4f} err {curve[-1]['err']:.4f}", flush=True)
    with torch.no_grad():
        u = volume().cpu() * sub.S
    return u, curve


# ------------------------------------------------------------------ driver
def settings():
    return json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}


def run(sub, method, split, st):
    ys, ws = sub.split(split)
    # settings for this input type (3 repeats averaged vs one repeat), if available
    kind = "full" if len(M.SPLITS[split][1]) == 3 else "rep0"
    st = {**st, **st.get("by_input", {}).get(kind, {})}
    t = time.time()
    info = {}
    if method == "ls":
        u = ls(sub, ys, ws)
    elif method == "ls_smooth":
        u = ls(sub, ys, ws, lg=st["ls_smooth"]["lg"]); info = st["ls_smooth"]
    elif method == "tv":
        u = tv(sub, ys, ws, st["tv"]["f"]); info = st["tv"]
    elif method == "pnp":
        u = pnp(sub, ys, ws, **st["pnp"]); info = st["pnp"]
    elif method == "direct":
        u = direct(sub, split)
    elif method == "direct_dc":
        f = direct(sub, split)
        u = dc(sub, ys, ws, f, st["direct_dc"]["lam"]); info = st["direct_dc"]
    elif method == "n2n":
        # per subject, needs the 3 repeats: plain fusion of each repeat, then a 3D U-Net
        # trained repeat i -> repeat j (same recipe as the real-data n2n)
        assert split == "full", "n2n needs all repeats"
        vols = []
        for r in range(3):
            yr = {v: torch.tensor(sub.Y[v][r]) for v in VIEWS}
            wr = {v: 1.0 / sub.s2[v] for v in VIEWS}
            vols.append(ls(sub, yr, wr).numpy())
        outs, _ = M.n2n_train(vols, sub.support)
        u = torch.tensor(np.mean(outs, 0))
    elif method in ("inr_grid", "gauss"):
        seed = 1 if split == "rep1" else 0   # rep0 / rep1 must not share an initialisation
        u, _ = field(sub, ys, ws, method, st[method]["iters"], seed=seed); info = st[method]
    elif method in ("smore", "smore_dc"):
        import smore
        f = smore.run(sub, split)
        u = f if method == "smore" else dc(sub, ys, ws, f, st["smore_dc"]["lam"])
        info = {} if method == "smore" else st["smore_dc"]
    else:
        raise SystemExit("unknown method " + method)
    info = dict(info, t=time.time() - t, settings_from="validation subjects only")
    return u, info


if __name__ == "__main__":
    name, method = sys.argv[1], sys.argv[2]
    splits = sys.argv[3:] or (["full", "rep0", "rep1"] if name != "real" else list(M.SPLITS))
    sub = Subject(name)
    st = settings()
    for split in splits:
        u, info = run(sub, method, split, st)
        out_name = method if name != "real" else f"g_{method}"
        sub.save(out_name, split, u, info)
