"""Shared pieces for the three-view fusion experiments.

Coordinate frame ("common grid"): array u[z, y, x] on a 1.7647 mm isotropic grid,
z = head-foot, y = anterior-posterior, x = left-right, using the transverse view's
own axes as the reference. Grid shape (136, 176, 136): y is extended to 310 mm
because the phantom is longer than the 240 mm in-plane FOV along y and wraps.

Forward model for view v (exact for Fourier encoding, no interpolation):
  data_k[m, n, l] = sum_{z,y,x} u * Mp[m, i_p] * Mph[n, i_ph] * Mrd[l, i_rd]
with, for each logical axis a of the view (partition, phase, read) mapped to a
common axis c with sign s:   q = s * exp(scale_a) * x_c - t_a      (mm)
  M_a[k, i] = exp(-2 pi i k q_i / FOV_a)    (a DFT at the grid positions;
               periodic in FOV_a, so in-plane fold-over is modelled for free)
and on the partition axis also the excitation-slab gain g(x_c) and dx/dp.
Then the elliptical ky-kz sampling mask. Gains and offsets are learnable.
"""
import math, json
from pathlib import Path
import numpy as np
import torch

import os
torch.set_num_threads(int(os.environ.get("NTHREADS", "10")))
H = Path(__file__).resolve().parent
# fuse3v: all inputs/outputs live in a work folder (env FUSE3V_WORK), not next to the code
WORK = Path(os.environ.get("FUSE3V_WORK", H))
CACHE = WORK / "cache"
OUTD = WORK / "out"
DX = 240.0 / 136
GRID = (136, 176, 136)
VIEWS = ["sag", "tra", "cor"]
# logical axes (partition, phase, read) -> (common axis, sign); found by brute-force
# search over all 48 axis assignments (explore_orient*.py), det = +1 for each view
ORIENT = {"tra": ([0, 1, 2], [1, 1, 1]),
          "sag": ([2, 0, 1], [1, -1, -1]),
          "cor": ([1, 0, 2], [1, -1, 1])}
# integer-voxel shifts (common z, y, x) from that search, used only as a start
SHIFT0 = {"tra": [0, 0, 0], "sag": [7, -1, 6], "cor": [7, 15, 0]}   # head phantom 2026-12-18
if (OUTD / "shift0.json").exists():   # fuse3v prepare: found by cross-correlation for this subject
    SHIFT0 = json.loads((OUTD / "shift0.json").read_text())


def ifft3c(k, axes=(-3, -2, -1)):
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k, axes=axes), axes=axes), axes=axes)


def fft3c(x, axes=(-3, -2, -1)):
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(x, axes=axes), axes=axes), axes=axes)


def load_view(v, echo=0, demod_width=(5, 8, 8)):
    """Per-repeat k-space of the phase-demodulated real image.
    Returns dict: Y (3, 32, 136, 136) complex64 (measured entries only, rest 0),
    mask (32, 136) bool, vox (read, phase, part) mm, imag_frac (how much signal the
    demodulation left in the imaginary part), complex images for reference."""
    d = np.load(CACHE / f"{v}.npz")
    k = d["k"][:, echo].astype(np.complex128)  # (rep, kz, ky, kx)
    mask = d["mask"]
    nz, ny, nx = k.shape[1:]
    gz = np.exp(-((np.arange(nz) - nz // 2) / demod_width[0]) ** 2)
    gy = np.exp(-((np.arange(ny) - ny // 2) / demod_width[1]) ** 2)
    gx = np.exp(-((np.arange(nx) - nx // 2) / demod_width[2]) ** 2)
    W = gz[:, None, None] * gy[None, :, None] * gx[None, None, :]
    img = ifft3c(k)
    ph = np.angle(ifft3c(k * W))
    dem = img * np.exp(-1j * ph)
    yr = dem.real
    m3 = mask[:, :, None]
    Y = fft3c(yr) * m3
    obj = np.abs(img).mean(0) > 0.3 * np.percentile(np.abs(img).mean(0), 99)
    imag_frac = float(np.sqrt((dem.imag[:, obj] ** 2).mean() / (dem.real[:, obj] ** 2).mean()))
    return dict(Y=Y.astype(np.complex64), mask=mask, vox=d["vox"], imag_frac=imag_frac,
                mag=np.abs(img).astype(np.float32), real=yr.astype(np.float32))


def noise_var(Y, mask):
    """Per-entry k-space noise variance of ONE repeat, from repeat differences."""
    m = np.broadcast_to(mask[:, :, None], Y.shape[1:])
    vs = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d = (Y[a] - Y[b])[m]
        vs.append(np.mean(np.abs(d) ** 2) / 2)
    return float(np.mean(vs))


class ViewOp(torch.nn.Module):
    def __init__(self, v, dp, nknots=24):
        super().__init__()
        self.v = v
        self.axes, self.signs = ORIENT[v]
        self.dp = float(dp)
        self.fov = [32 * self.dp, 240.0, 240.0]
        self.nk = [32, 136, 136]
        t0 = []
        for a in range(3):
            c, s = self.axes[a], self.signs[a]
            t0.append(-s * SHIFT0[v][c] * DX)
        self.t = torch.nn.Parameter(torch.tensor(t0, dtype=torch.float64))
        self.logscale = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.gk = torch.nn.Parameter(torch.zeros(nknots, dtype=torch.float64))
        self.lg = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        cslab = self.axes[0]
        half = GRID[cslab] * DX / 2
        self.register_buffer("knot_x", torch.linspace(-half, half, nknots, dtype=torch.float64))
        self.mask = None
        self.support = None

    def gain(self, x):
        """excitation-slab gain at common-axis positions x (mm)"""
        kx = self.knot_x
        pos = (x - kx[0]) / (kx[1] - kx[0])
        pos = pos.clamp(0, len(kx) - 1 - 1e-9)
        i0 = pos.floor().long()
        w = pos - i0
        g = self.gk[i0] * (1 - w) + self.gk[(i0 + 1).clamp(max=len(kx) - 1)] * w
        return torch.exp(self.lg + g)

    def mats(self):
        Ms = []
        for a in range(3):
            c, s = self.axes[a], self.signs[a]
            n = GRID[c]
            x = (torch.arange(n, dtype=torch.float64) - n / 2) * DX
            q = s * torch.exp(self.logscale[a]) * x - self.t[a]
            k = torch.arange(-self.nk[a] // 2, self.nk[a] // 2, dtype=torch.float64)
            ph = -2 * math.pi * k[:, None] * q[None, :] / self.fov[a]
            M = torch.polar(torch.ones_like(ph), ph)
            if a == 0:
                M = M * (DX / self.dp) * self.gain(x)[None, :]
            Ms.append(M.to(torch.complex64))
        return Ms

    def forward(self, u, mask=None):
        """u: real (Z, Y, X) -> masked k-space (32, 136, 136) complex64"""
        Ms = self._M if getattr(self, "_M", None) is not None else self.mats()
        L = "zyx"
        if self.support is not None:
            u = u * self.support.to(u.device)
        out = u.to(torch.complex64)
        cur = list(L)
        # contract partition axis first (it shrinks the array the most)
        for a, o in zip((0, 1, 2), ("p", "n", "l")):
            c = self.axes[a]
            src = "".join(cur)
            dst = src.replace(L[c], o)
            out = torch.einsum(f"{src},{o}{L[c]}->{dst}", out, Ms[a])
            cur = list(dst)
        # reorder to (p, n, l)
        perm = [cur.index(ch) for ch in "pnl"]
        out = out.permute(*perm)
        m = self.mask if mask is None else mask
        if m is not None:
            out = out * m.to(out.device)
        return out

    def freeze(self, device="cpu"):
        """cache the (fixed) encoding matrices on a device"""
        with torch.no_grad():
            self._M = [m.to(device) for m in self.mats()]
        self.mask = self.mask.to(device)
        if self.support is not None:
            self.support = self.support.to(device)
        return self

    def state(self):
        return dict(t=self.t.detach().tolist(), logscale=self.logscale.detach().tolist(),
                    gk=self.gk.detach().tolist(), lg=float(self.lg.detach()))

    def load_state(self, st):
        with torch.no_grad():
            self.t.copy_(torch.tensor(st["t"], dtype=torch.float64))
            self.logscale.copy_(torch.tensor(st["logscale"], dtype=torch.float64))
            self.gk.copy_(torch.tensor(st["gk"], dtype=torch.float64))
            self.lg.copy_(torch.tensor(st["lg"], dtype=torch.float64))


def load_support():
    p = OUTD / "support.npy"
    return torch.tensor(np.load(p).astype(np.float32)) if p.exists() else None


def make_ops(params_path=None, support=True):
    ops = {}
    S = load_support() if support else None
    for v in VIEWS:
        d = np.load(CACHE / f"{v}.npz")
        op = ViewOp(v, d["vox"][2])
        op.mask = torch.tensor(d["mask"][:, :, None])
        op.support = S
        ops[v] = op
    if params_path is not None:
        st = json.loads(Path(params_path).read_text())
        for v in VIEWS:
            ops[v].load_state(st[v])
    for op in ops.values():
        for p in op.parameters():
            p.requires_grad_(False)
    return ops


def load_all(echo=0):
    D = {}
    for v in VIEWS:
        d = load_view(v, echo)
        d["s2"] = noise_var(d["Y"], d["mask"])
        D[v] = d
    return D


# ---------------------------------------------------------------- solvers
def data_terms(ops, ys, ws):
    """ys: {v: tensor (32,136,136) complex}, ws: {v: weight}"""
    def f(u):
        tot = 0
        for v, y in ys.items():
            r = ops[v](u) - y
            tot = tot + (ws[v] * (r.real ** 2 + r.imag ** 2)).sum()
        return 0.5 * tot
    return f


def grad_sq(u):
    """sum of squared forward differences (smoothness penalty, does not shrink the mean)"""
    return (((u[1:] - u[:-1]) ** 2).sum() + ((u[:, 1:] - u[:, :-1]) ** 2).sum()
            + ((u[:, :, 1:] - u[:, :, :-1]) ** 2).sum())


@torch.enable_grad()
def cg_ls(ops, ys, ws, lam=0.0, iters=60, u0=None, verbose=False, lam_grad=0.0, S=None):
    """Solve min 0.5 sum w|A u - y|^2 + 0.5 lam |u|^2 by conjugate gradient.
    Starting from 0, unmeasured k-space stays at 0 (minimum-norm solution)."""
    def normal(p):
        p = p.detach().requires_grad_(True)
        tot = 0
        for v in ys:
            r = ops[v](p)
            tot = tot + (ws[v] * (r.real ** 2 + r.imag ** 2)).sum()
        if lam_grad:
            q = p * S if S is not None else p
            tot = tot + lam_grad * grad_sq(q)
        g, = torch.autograd.grad(0.5 * tot, p)
        return g + lam * p.detach()
    # b = A^H W y
    z = torch.zeros(GRID, dtype=torch.float32, requires_grad=True)
    tot = 0
    for v, y in ys.items():
        r = ops[v](z)
        tot = tot + (ws[v] * (r.conj() * y).real).sum()
    b, = torch.autograd.grad(tot, z)
    x = torch.zeros(GRID) if u0 is None else u0.clone()
    r = b - normal(x) if u0 is not None else b.clone()
    p = r.clone()
    rs = (r * r).sum()
    rs0 = rs
    for it in range(iters):
        if float(rs) == 0.0:
            break
        Ap = normal(p)
        Ap = Ap.detach()
        alpha = rs / (p * Ap).sum()
        x = x + alpha * p
        r = r - alpha * Ap
        rn = (r * r).sum()
        if float(rn) == 0.0 or not torch.isfinite(rn):   # converged to float32 precision
            break
        if verbose and it % 10 == 0:
            print(f"  cg {it} rel res {float((rn / rs0).sqrt()):.2e}")
        p = r + (rn / rs) * p
        rs = rn
    return x.detach()


@torch.enable_grad()
def backproject_average(ops, ys, ws):
    """'Just average the views': each view's data spread back onto the grid by the
    adjoint (sinc interpolation along the partition axis, gain included), then
    divided voxel-wise by how much each view covers that voxel. This is the image
    average, not a k-space fit."""
    z = torch.zeros(GRID, requires_grad=True)
    num = 0
    for v, y in ys.items():
        num = num + (ws[v] * (ops[v](z).conj() * y).real).sum()
    bp, = torch.autograd.grad(num, z)
    # normaliser: diagonal of A^H W A (approx: adjoint applied to forward of ones)
    one = torch.ones(GRID, requires_grad=True)
    den = 0
    for v in ys:
        r = ops[v](one)
        den = den + (ws[v] * (r.conj() * ops[v](torch.ones(GRID))).real).sum()
    dd, = torch.autograd.grad(den, one)
    return (bp / dd.clamp(min=1e-3 * dd.max())).detach()


@torch.enable_grad()
def native_image(op, y):
    """One view's own image on the common grid, brightness profile divided out.
    = adjoint (periodic sinc interpolation along each axis) normalised by the same
    adjoint applied to a uniform object that fills only this view's field of view,
    so fold-over partners outside the FOV are not double counted. Zero outside the
    view's FOV. Run with op.support = None."""
    with torch.no_grad():
        inside = torch.ones(GRID, dtype=torch.bool)
        for a in range(3):
            c, s = op.axes[a], op.signs[a]
            n = GRID[c]
            x = (torch.arange(n, dtype=torch.float64) - n / 2) * DX
            q = s * torch.exp(op.logscale[a]) * x - op.t[a]
            ok = (q.abs() <= op.fov[a] / 2)
            shape = [1, 1, 1]; shape[c] = n
            inside &= ok.view(shape)
    fov = inside.float()
    z = torch.zeros(GRID, requires_grad=True)
    num, = torch.autograd.grad((op(z).conj() * y).real.sum(), z)
    one = torch.ones(GRID, requires_grad=True)
    den, = torch.autograd.grad((op(one).conj() * op(fov)).real.sum(), one)
    den = den.detach()
    out = num / den.clamp(min=1e-3 * float(den[inside].max()))
    return (out * fov).detach()
