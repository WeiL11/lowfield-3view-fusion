"""Step 4: every reconstruction method, on every data split.

Usage:  python s04_methods.py <method> [split ...]
Writes out/rec/<method>__<split>.npy (float32 volume on the common grid) and
out/rec/<method>__<split>.json (settings, timing, training curve).

Splits (all from the 18 Dec phantom data, echo 1 unless the method says otherwise):
  full      all 3 views, all 3 repeats            -> the picture we show
  rep0/rep1 all 3 views, only repeat 1 / only 2   -> noise (their difference) and
                                                     held-out-repeat error (vs repeat 3)
  lovo_X    two views (all repeats), view X left out -> can it predict the view it
                                                     never saw (super-resolution test)
Hyper-parameters (iterations, regularisation weight) are picked on rep0 only, by the
error against repeat 3, and then frozen for every other split.
"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import *  # noqa

OUT = OUTD / "rec"
OUT.mkdir(parents=True, exist_ok=True)
PARAMS = OUTD / "params.json"
SPLITS = {"full": (VIEWS, [0, 1, 2]), "rep0": (VIEWS, [0]), "rep1": (VIEWS, [1]),
          "lovo_sag": (["tra", "cor"], [0, 1, 2]), "lovo_tra": (["sag", "cor"], [0, 1, 2]),
          "lovo_cor": (["sag", "tra"], [0, 1, 2]), "rep2": (VIEWS, [2])}
MPS = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
_D = {}


def data(echo="e1"):
    if echo not in _D:
        if echo == "e1":
            D = load_all(0)
        else:  # average of both echoes, per repeat
            D1, D2 = load_all(0), load_all(1)
            D = {}
            for v in VIEWS:
                Y = (D1[v]["Y"] + D2[v]["Y"]) / 2
                D[v] = dict(Y=Y, mask=D1[v]["mask"], s2=noise_var(Y, D1[v]["mask"]))
        _D[echo] = D
    return _D[echo]


def split_data(split, echo="e1", device="cpu"):
    D = data(echo)
    views, reps = SPLITS[split]
    ys = {v: torch.tensor(D[v]["Y"][reps].mean(0)).to(device) for v in views}
    ws = {v: len(reps) / D[v]["s2"] for v in views}
    return ys, ws


def heldout_err(u, ops, echo="e1", rep=2):
    """mean over measured k-space of |A u - y_rep|^2 / noise variance, minus 1.
    0 = as good as the truth could be; in units of one repeat's noise variance."""
    D = data(echo)
    tot, n = 0.0, 0
    with torch.no_grad():
        for v in VIEWS:
            y = torch.tensor(D[v]["Y"][rep])
            r = ops[v](u.cpu()) - y
            m = ops[v].mask.cpu().expand(32, 136, 136)
            tot += float((r.abs() ** 2)[m].sum()) / D[v]["s2"]
            n += int(m.sum())
    return tot / n - 1.0


def save(method, split, u, info):
    np.save(OUT / f"{method}__{split}.npy", u.detach().cpu().numpy().astype(np.float32))
    (OUT / f"{method}__{split}.json").write_text(json.dumps(info, indent=1))
    print(method, split, json.dumps({k: v for k, v in info.items() if k != "curve"}), flush=True)


def ops_on(device="cpu"):
    ops = make_ops(PARAMS)
    for op in ops.values():
        op.freeze(device)
    return ops


# ------------------------------------------------------------------ linear methods
LAM_REL = 1e-3   # tiny Tikhonov, only to keep CG stable at the slab edges


def run_single(split, view):
    """the 'before' picture: one view's own image, moved onto the common grid
    (sinc interpolation along its thick partitions, slab brightness divided out),
    background outside the object support set to 0 for display"""
    ops = make_ops(PARAMS, support=False)   # no support inside the operator
    ys, ws = split_data(split)
    t = time.time()
    u = native_image(ops[view], ys[view]) * load_support()
    save(f"single_{view}", split, u, dict(t=time.time() - t))


def run_avg(split):
    ops = ops_on()
    ys, ws = split_data(split)
    t = time.time()
    u = backproject_average(ops, ys, ws)
    save("avg", split, u, dict(t=time.time() - t))


def w1(echo="e1"):
    """single-repeat data weight, averaged over views. Prior weights are expressed
    in these units and do NOT grow with the number of repeats, so a weight picked
    on one repeat is the same prior when all three repeats are used (MAP-consistent)."""
    D = data(echo)
    return float(np.mean([1.0 / D[v]["s2"] for v in VIEWS]))


LS_GRAD_MIN = 1e3   # smallest smoothness weight that keeps the plain fit stable
_PICK = {}


def pick_smooth_lam(echo="e1"):
    """smoothness weight for 'ls_smooth', picked on rep0 by error vs repeat 3"""
    if echo in _PICK:
        return _PICK[echo]
    ops = ops_on()
    S = load_support()
    ys, ws = split_data("rep0", echo)
    curve = []
    for lg in [1e4, 3e4, 1e5, 2e5, 4e5]:
        u = cg_ls(ops, ys, ws, lam=1e-3 * w1(echo), lam_grad=lg * w1(echo), S=S, iters=40)
        e = heldout_err(u, ops, echo)
        curve.append(dict(lam_grad_rel=lg, heldout=e))
        print("  smooth lam_grad_rel", lg, "heldout", round(e, 4), flush=True)
    best = min(curve, key=lambda c: c["heldout"])
    _PICK[echo] = (best["lam_grad_rel"], curve)
    return _PICK[echo]


def ls_solve(ops, ys, ws, lg, echo="e1", iters=40):
    return cg_ls(ops, ys, ws, lam=1e-3 * w1(echo), lam_grad=lg * w1(echo), S=load_support(), iters=iters)


def run_ls(split, echo="e1", name="ls", smooth=False):
    """'ls': k-space least-squares fusion with only a minimal smoothness term
    (1e3 x w1; plus a 1e-3 Tikhonov term, 40 CG steps) -- the closest stable thing
    to the plain linear fusion. Each view must reproduce its own measured k-space.
    'ls_smooth': same, with the smoothness weight tuned on rep0 vs repeat 3."""
    ops = ops_on()
    if smooth:
        lg, curve = pick_smooth_lam(echo)
    else:
        lg, curve = LS_GRAD_MIN, None
    ys, ws = split_data(split, echo)
    t = time.time()
    u = ls_solve(ops, ys, ws, lg, echo)
    save(name, split, u, dict(t=time.time() - t, iters=40, lam_grad_rel=lg, echo=echo, curve=curve))


# ------------------------------------------------------------------ TV (classical)
def tv(u, eps):
    dz = u[1:, :-1, :-1] - u[:-1, :-1, :-1]
    dy = u[:-1, 1:, :-1] - u[:-1, :-1, :-1]
    dx = u[:-1, :-1, 1:] - u[:-1, :-1, :-1]
    return torch.sqrt(dz ** 2 + dy ** 2 + dx ** 2 + eps ** 2).sum()


def tv_solve(ops, ys, ws, lam, u0, iters=80, eps=None):
    eps = eps or 0.01 * float(u0.abs().max())
    u = u0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], lr=1, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    nmeas = sum(float(ops[v].mask.sum()) * 136 for v in ys)

    def closure():
        opt.zero_grad()
        tot = 0
        for v, y in ys.items():
            r = ops[v](u) - y
            tot = tot + ws[v] * (r.real ** 2 + r.imag ** 2).sum()
        loss = 0.5 * tot / nmeas + lam * tv(u * ops["tra"].support, eps) / nmeas
        loss.backward()
        return loss
    opt.step(closure)
    return u.detach()


def run_tv(splits):
    ops = ops_on()
    curve = []
    # pick lambda on rep0 by error vs repeat 3
    ys, ws = split_data("rep0")
    u0 = torch.tensor(np.load(OUT / "ls__rep0.npy"))
    base = w1()
    best = None
    for f in [10, 30, 100, 300, 1000]:
        lam = f * base
        u = tv_solve(ops, ys, ws, lam, u0)
        e = heldout_err(u, ops)
        curve.append(dict(f=f, lam=lam, heldout=e))
        print("  tv f", f, "heldout", round(e, 4), flush=True)
        if best is None or e < best[1]:
            best = (lam, e, f)
    lam = best[0]
    for split in splits:
        ys, ws = split_data(split)
        t = time.time()
        u0 = torch.tensor(np.load(OUT / f"ls__{split}.npy"))
        u = tv_solve(ops, ys, ws, lam, u0)
        save("tv", split, u, dict(t=time.time() - t, lam=lam, f=best[2], curve=curve))


# ------------------------------------------------------------------ NLM (classical denoiser)
def run_nlm(splits):
    from skimage.restoration import denoise_nl_means, estimate_sigma
    S = load_support().numpy() > 0
    zz, yy, xx = [np.where(S.any(axis=tuple(j for j in range(3) if j != a)))[0] for a in range(3)]
    bb = np.s_[zz.min():zz.max() + 1, yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    for split in splits:
        x = np.load(OUT / f"ls__{split}.npy")
        t = time.time()
        crop = x[bb]
        sig = float(estimate_sigma(crop))
        den = denoise_nl_means(crop, patch_size=3, patch_distance=4, h=0.8 * sig, sigma=sig,
                               fast_mode=True)
        out = np.zeros_like(x)
        out[bb] = den
        out *= S
        save("nlm", split, torch.tensor(out), dict(t=time.time() - t, sigma=sig))


# ------------------------------------------------------------------ Noise2Noise CNN
class UNet3(torch.nn.Module):
    def __init__(self, c=16):
        super().__init__()
        C = torch.nn.Conv3d
        A = lambda: torch.nn.LeakyReLU(0.1)
        self.e1 = torch.nn.Sequential(C(1, c, 3, padding=1), A(), C(c, c, 3, padding=1), A())
        self.e2 = torch.nn.Sequential(C(c, 2 * c, 3, padding=1), A(), C(2 * c, 2 * c, 3, padding=1), A())
        self.e3 = torch.nn.Sequential(C(2 * c, 4 * c, 3, padding=1), A(), C(4 * c, 4 * c, 3, padding=1), A())
        self.d2 = torch.nn.Sequential(C(6 * c, 2 * c, 3, padding=1), A(), C(2 * c, 2 * c, 3, padding=1), A())
        self.d1 = torch.nn.Sequential(C(3 * c, c, 3, padding=1), A(), C(c, c, 3, padding=1), A())
        self.out = C(c, 1, 1)

    def forward(self, x):
        p = torch.nn.functional.avg_pool3d
        up = lambda t, ref: torch.nn.functional.interpolate(t, size=ref.shape[2:], mode="trilinear", align_corners=False)
        e1 = self.e1(x)
        e2 = self.e2(p(e1, 2))
        e3 = self.e3(p(e2, 2))
        d2 = self.d2(torch.cat([up(e3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return x + self.out(d1)


def n2n_train(vols, S, iters=800, patch=40, seed=0):
    """vols: list of independent noisy reconstructions of the same object."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = float(np.percentile(np.concatenate([v[S] for v in vols]), 99))
    X = [torch.tensor(v / scale, dtype=torch.float32, device=MPS) for v in vols]
    St = torch.tensor(S, dtype=torch.float32, device=MPS)
    net = UNet3().to(MPS)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    idx = np.argwhere(S)
    pairs = [(a, b) for a in range(len(X)) for b in range(len(X)) if a != b]
    curve = []
    for it in range(iters):
        bi, bt, bm = [], [], []
        for _ in range(4):
            c = idx[rng.integers(len(idx))]
            lo = [int(np.clip(c[d] - patch // 2, 0, GRID[d] - patch)) for d in range(3)]
            sl = np.s_[lo[0]:lo[0] + patch, lo[1]:lo[1] + patch, lo[2]:lo[2] + patch]
            a, b = pairs[rng.integers(len(pairs))]
            bi.append(X[a][sl]); bt.append(X[b][sl]); bm.append(St[sl])
        xi, xt, xm = [torch.stack(t)[:, None] for t in (bi, bt, bm)]
        loss = (((net(xi) - xt) ** 2) * xm).sum() / xm.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0:
            curve.append(dict(it=it, loss=float(loss)))
    net.eval()
    outs = []
    with torch.no_grad():
        for x in X:
            outs.append((net(x[None, None])[0, 0] * St).cpu().numpy() * scale)
    return outs, curve


def run_n2n(splits):
    S = load_support().numpy() > 0
    ops = ops_on()
    for split in splits:
        t = time.time()
        if split in ("rep0", "rep1"):
            vols = []
            for s in ("rep0", "rep1"):
                ys, ws = split_data(s)
                vols.append(ls_solve(ops, ys, ws, LS_GRAD_MIN).numpy())
            outs, curve = n2n_train(vols, S)
            for s, o in zip(("rep0", "rep1"), outs):
                if s in splits:
                    save("n2n", s, torch.tensor(o), dict(t=time.time() - t, curve=curve,
                                                         note="trained on repeat 1 <-> repeat 2 only"))
            continue
        views, _ = SPLITS[split]
        D = data()
        vols = []
        for r in range(3):
            ys = {v: torch.tensor(D[v]["Y"][r]) for v in views}
            ws = {v: 1.0 / D[v]["s2"] for v in views}
            vols.append(ls_solve(ops, ys, ws, LS_GRAD_MIN).numpy())
        outs, curve = n2n_train(vols, S)
        save("n2n", split, torch.tensor(np.mean(outs, 0)), dict(t=time.time() - t, curve=curve))


# ------------------------------------------------------------------ neural fields (INR) and Gaussians
def support_coords(device):
    S = load_support().numpy() > 0
    idx = np.argwhere(S)
    xyz = (idx - np.array(GRID) / 2) / (np.array(GRID) / 2)  # roughly [-1, 1]
    return torch.tensor(idx, device=device), torch.tensor(xyz, dtype=torch.float32, device=device)


class MultiResGrid(torch.nn.Module):
    """Instant-NGP-style encoding without hashing (our grid is small enough to store
    every level densely): L levels of learnable feature grids, trilinear lookup,
    concatenated, then a small MLP."""
    def __init__(self, levels=(8, 12, 18, 27, 40, 60, 90, 136), F=2, hidden=64):
        super().__init__()
        self.levels = levels
        self.grids = torch.nn.ParameterList([torch.nn.Parameter(1e-2 * torch.randn(l ** 3, F)) for l in levels])
        self.mlp = torch.nn.Sequential(torch.nn.Linear(len(levels) * F, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, 1))

    def forward(self, x):  # x in [-1, 1]^3, (N, 3)
        feats = []
        for l, G in zip(self.levels, self.grids):
            p = (x.clamp(-1, 1) + 1) / 2 * (l - 1)
            i0 = p.floor().long().clamp(0, l - 2)
            w = p - i0
            f = 0
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        ii = ((i0[:, 0] + dz) * l + (i0[:, 1] + dy)) * l + (i0[:, 2] + dx)
                        ww = (w[:, 0] if dz else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dx else 1 - w[:, 2])
                        f = f + ww[:, None] * G[ii]
            feats.append(f)
        return self.mlp(torch.cat(feats, 1))[:, 0]


class FourierMLP(torch.nn.Module):
    """Random Fourier features + ReLU MLP (the NeRF / SIREN family)."""
    def __init__(self, nfreq=128, sigma=6.0, hidden=128, depth=3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", sigma * torch.randn(3, nfreq, generator=g))
        layers, d = [], 2 * nfreq + 3
        for _ in range(depth):
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()]
            d = hidden
        layers += [torch.nn.Linear(d, 1)]
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        z = 2 * math.pi * x @ self.B
        return self.mlp(torch.cat([x, torch.sin(z), torch.cos(z)], 1))[:, 0]


class Gaussians(torch.nn.Module):
    """3D Gaussian representation rendered onto the voxel grid (each Gaussian splatted
    into a 5x5x5 neighbourhood; full covariance via rotation + scales). The grid is
    then passed through the same MRI forward model, so the slab PSF is exact."""
    def __init__(self, init_vol, stride=2, device="cpu", support=None):
        super().__init__()
        S = load_support().numpy() > 0 if support is None else support
        idx = np.argwhere(S)
        idx = idx[(idx % stride == 0).all(1)]
        self.n = len(idx)
        amp = init_vol[tuple(idx.T)]
        self.mu = torch.nn.Parameter(torch.tensor(idx, dtype=torch.float32))
        self.logs = torch.nn.Parameter(torch.full((self.n, 3), math.log(0.6 * stride)))
        q = torch.zeros(self.n, 4); q[:, 0] = 1
        self.q = torch.nn.Parameter(q)
        self.a = torch.nn.Parameter(torch.tensor(amp, dtype=torch.float32) * 0.5)
        r = torch.arange(-2, 3)
        off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        self.register_buffer("off", off)

    def render(self):
        q = self.q / self.q.norm(dim=1, keepdim=True)
        w, x, y, z = q.unbind(1)
        R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
        s = torch.exp(self.logs).clamp(0.3, 2.5)
        base = self.mu.round().detach()
        vox = base[:, None, :] + self.off[None].float()            # (n, 125, 3)
        d = vox - self.mu[:, None, :]
        loc = torch.einsum("nkj,nji->nki", d, R) / s[:, None, :]   # rotate into Gaussian frame
        val = self.a[:, None] * torch.exp(-0.5 * (loc ** 2).sum(-1))
        vi = vox.long()
        ok = ((vi >= 0) & (vi < torch.tensor(GRID, device=vi.device))).all(-1)
        flat = (vi[..., 0] * GRID[1] + vi[..., 1]) * GRID[2] + vi[..., 2]
        ntot = GRID[0] * GRID[1] * GRID[2]
        out = torch.zeros(ntot, device=val.device)
        # no boolean indexing here (unreliable on MPS): clamp indices, zero the values
        out = out.index_add(0, flat.clamp(0, ntot - 1).reshape(-1), (val * ok).reshape(-1))
        return out.view(GRID)


def field_train(kind, split, iters, eval_every=None, echo="e1", seed=0, init=None):
    torch.manual_seed(seed)
    dev = MPS
    # the MRI forward model stays on the CPU: on MPS (torch 2.9) the backward pass of
    # complex einsum returns wrong gradients (checked: cosine ~0 vs the CPU gradient)
    ops = ops_cpu()
    ys, ws = split_data(split, echo, device="cpu")
    nmeas = sum(float(ops[v].mask.sum()) * 136 for v in ys)
    idx, xyz = support_coords(dev)
    scale = float(np.percentile(init[load_support().numpy() > 0], 99)) if init is not None else 1.0
    if kind == "inr_grid":
        model = MultiResGrid().to(dev)
        opt = torch.optim.Adam([{"params": model.grids.parameters(), "lr": 1e-2},
                                {"params": model.mlp.parameters(), "lr": 1e-3}])
    elif kind == "inr_fourier":
        model = FourierMLP().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    elif kind == "gauss":
        model = Gaussians(init / scale, device=dev).to(dev)
        with torch.no_grad():   # overlapping Gaussians add up: rescale amplitudes once
            Sm = load_support().to(dev) > 0
            r = model.render()
            target = torch.tensor(init / scale, dtype=torch.float32, device=dev)
            c = (target[Sm] * r[Sm]).sum() / (r[Sm] ** 2).sum()
            model.a.mul_(c)
        opt = torch.optim.Adam([{"params": [model.a], "lr": 1e-3}, {"params": [model.mu], "lr": 1e-3},
                                {"params": [model.logs, model.q], "lr": 1e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.1 * opt.param_groups[0]["lr"])

    def volume():
        if kind == "gauss":
            return model.render() * scale
        u = torch.zeros(GRID, device=dev)
        return u.index_put((idx[:, 0], idx[:, 1], idx[:, 2]), model(xyz) * scale)
    curve = []
    t0 = time.time()
    for it in range(1, iters + 1):
        u = volume().to("cpu")
        tot = 0
        for v, y in ys.items():
            r = ops[v](u) - y
            tot = tot + ws[v] * (r.real ** 2 + r.imag ** 2).sum()
        loss = 0.5 * tot / nmeas
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if eval_every and it % eval_every == 0:
            with torch.no_grad():
                e = heldout_err(volume().cpu(), ops_cpu(), echo)
            curve.append(dict(it=it, loss=float(loss), heldout=e, t=time.time() - t0))
            print(f"  {kind} {split} it {it} loss {float(loss):.4f} heldout {e:.4f} {time.time()-t0:.0f}s", flush=True)
    with torch.no_grad():
        u = volume().cpu()
    return u, curve, time.time() - t0


_OPS_CPU = None


def ops_cpu():
    global _OPS_CPU
    if _OPS_CPU is None:
        _OPS_CPU = ops_on("cpu")
    return _OPS_CPU


SPLIT_SEED = {"rep1": 1}   # rep0 and rep1 must not share an initialisation, otherwise
                           # init-driven structure cancels in their difference (noise estimate)


def run_field(kind, splits, max_iters, eval_every, fixed_iters=None):
    """pick the number of iterations on rep0 (error vs repeat 3), then train every
    split for that many iterations. fixed_iters: reuse an earlier choice."""
    init = {s: np.load(OUT / f"ls__{s}.npy") for s in splits + ["rep0"]}
    if fixed_iters:
        T = fixed_iters
        curve = json.loads((OUT / f"{kind}__full.json").read_text())["curve"]
    else:
        u, curve, tt = field_train(kind, "rep0", max_iters, eval_every, init=init.get("rep0"))
        best = min(curve, key=lambda c: c["heldout"])
        T = best["it"]
        print(kind, "chosen iterations", T, "heldout", round(best["heldout"], 4), flush=True)
    for split in splits:
        u, _, tt = field_train(kind, split, T, init=init.get(split), seed=SPLIT_SEED.get(split, 0))
        save(kind, split, u, dict(t=tt, iters=T, curve=curve, select="iterations chosen on rep0 vs repeat 3"))


if __name__ == "__main__":
    m = sys.argv[1]
    args = sys.argv[2:]
    fixed = None
    if "--iters" in args:
        i = args.index("--iters"); fixed = int(args[i + 1]); args = args[:i] + args[i + 2:]
    splits = args or list(SPLITS)
    if m.startswith("single_"):
        for s in splits:
            run_single(s, m.split("_")[1])
    elif m == "avg":
        for s in splits:
            run_avg(s)
    elif m == "ls":
        for s in splits:
            run_ls(s)
    elif m == "ls_smooth":
        for s in splits:
            run_ls(s, name="ls_smooth", smooth=True)
    elif m == "ls_e12":
        for s in splits:
            run_ls(s, echo="e12", name="ls_e12")
    elif m == "ls_smooth_e12":
        for s in splits:
            run_ls(s, echo="e12", name="ls_smooth_e12", smooth=True)
    elif m == "tv":
        run_tv(splits)
    elif m == "nlm":
        run_nlm(splits)
    elif m == "n2n":
        run_n2n(splits)
    elif m in ("inr_grid", "inr_fourier", "gauss"):
        run_field(m, splits, max_iters=int({"inr_grid": 400, "inr_fourier": 1200, "gauss": 600}[m]),
                  eval_every=int({"inr_grid": 25, "inr_fourier": 100, "gauss": 50}[m]), fixed_iters=fixed)
