"""Networks that are trained ONCE on procedurally generated random shapes and then
applied unchanged to any subject (synthetic test subjects, the real phantom).

  denoiser : 3D U-Net D(x, sigma) for Gaussian noise of known level (DRUNet/DPIR style),
             used as the prior inside plug-and-play reconstruction (pnp in methods_g.py).
  direct   : SynthSR-style 3D U-Net: the three views' own images (each blurred along its
             thick partitions, noisy, possibly missing) -> isotropic volume. Training
             inputs are made with the acquisition physics (k-space region each view
             measures, its noise level, slab-gain noise amplification, field-of-view cut,
             small misregistration). Optionally followed by a data-consistency step.

Usage:  python gen/nets.py pool          (make the training-patch pool, CPU)
        python gen/nets.py denoiser      (train, MPS)
        python gen/nets.py direct        (train, MPS)
"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
G = Path(__file__).resolve().parent
sys.path.insert(0, str(G.parent)); sys.path.insert(0, str(G))
from core import DX, VIEWS, ORIENT  # noqa

DEV = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
P = 64              # pool patch size (voxels, 1.76 mm)
DP = {"sag": 5.0, "tra": 5.0, "cor": 7.5}   # partition thickness (mm)


class UNet(torch.nn.Module):
    def __init__(self, cin, c=24, cout=1):
        super().__init__()
        C = torch.nn.Conv3d
        A = lambda: torch.nn.LeakyReLU(0.1)
        blk = lambda i, o: torch.nn.Sequential(C(i, o, 3, padding=1), A(), C(o, o, 3, padding=1), A())
        self.e1, self.e2, self.e3 = blk(cin, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        self.b = blk(4 * c, 4 * c)
        self.d3, self.d2, self.d1 = blk(8 * c, 2 * c), blk(4 * c, c), blk(2 * c, c)
        self.out = C(c, cout, 1)

    def forward(self, x):
        p = lambda t: F.avg_pool3d(t, 2)
        up = lambda t, r: F.interpolate(t, size=r.shape[2:], mode="trilinear", align_corners=False)
        e1 = self.e1(x); e2 = self.e2(p(e1)); e3 = self.e3(p(e2)); b = self.b(p(e3))
        d3 = self.d3(torch.cat([up(b, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1)


def pad8(x):
    """pad the last 3 dims to multiples of 8 (3 poolings)"""
    s = x.shape[-3:]
    pd = []
    for n in reversed(s):
        pd += [0, (-n) % 8]
    return F.pad(x, pd), s


# ------------------------------------------------------------------ training pool
def _one_patch(seed):
    import synth  # training only: not shipped with fuse3v (see the experiments repo)
    rng = np.random.default_rng(seed)
    u2, _ = synth.shapes_volume(rng, (2 * P,) * 3, DX / 2, np.full(3, P * DX / 2), body=rng.random() < 0.35)
    u = synth.down2(u2)
    u = u * synth.bias_field(rng, (P,) * 3, amp=0.3)
    return (u / max(u.max(), 1e-6)).astype(np.float16)


def make_pool(n=700):
    from multiprocessing import Pool
    t = time.time()
    with Pool(8) as pool:
        X = pool.map(_one_patch, range(10_000, 10_000 + n))
    np.save(G / "pool.npy", np.stack(X))
    print("pool", n, "patches", round(time.time() - t), "s")


def augment(x, rng):
    """x: (B,1,P,P,P) torch on DEV -> random flips / axis permutations / contrast"""
    if rng.random() < 0.5:
        x = x.flip(2)
    if rng.random() < 0.5:
        x = x.flip(3)
    if rng.random() < 0.5:
        x = x.flip(4)
    perm = rng.permutation(3)
    x = x.permute(0, 1, *(perm + 2))
    g = torch.tensor(rng.uniform(0.6, 1.6, (x.shape[0], 1, 1, 1, 1)), dtype=torch.float32, device=x.device)
    x = x.clamp(min=0) ** g
    s = torch.tensor(rng.uniform(0.5, 1.2, (x.shape[0], 1, 1, 1, 1)), dtype=torch.float32, device=x.device)
    return x * s


def batch(pool, rng, B, crop):
    idx = rng.integers(len(pool), size=B)
    lo = rng.integers(0, P - crop + 1, size=3)
    x = torch.tensor(pool[idx][:, None, lo[0]:lo[0] + crop, lo[1]:lo[1] + crop, lo[2]:lo[2] + crop].astype(np.float32),
                     device=DEV)
    return augment(x, rng)


# ------------------------------------------------------------------ denoiser
def train_denoiser(iters=3000, B=4, crop=48, seed=0):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    pool = np.load(G / "pool.npy")
    net = UNet(2, 24).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time(); log = []
    for it in range(iters):
        x = batch(pool, rng, B, crop)
        sig = torch.tensor(rng.uniform(0, 0.3, (B, 1, 1, 1, 1)), dtype=torch.float32, device=DEV)
        y = x + sig * torch.randn_like(x)
        out = y + net(torch.cat([y, sig.expand_as(y)], 1))
        loss = (out - x).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 200 == 0 or it == iters - 1:
            log.append(dict(it=it, loss=float(loss), t=time.time() - t0)); print(log[-1], flush=True)
    torch.save(net.state_dict(), G / "denoiser.pt")
    (G / "denoiser_log.json").write_text(json.dumps(log))


def denoise(net, x, sigma):
    """x: numpy/torch volume in normalised units (bright tissue ~1); sigma: float"""
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=torch.float32, device=DEV)[None, None]
        xp, s = pad8(xt)
        out = xp + net(torch.cat([xp, torch.full_like(xp, sigma)], 1))
        return out[0, 0, :s[0], :s[1], :s[2]].cpu()


def load_denoiser():
    net = UNet(2, 24).to(DEV); net.load_state_dict(torch.load(G / "denoiser.pt", map_location=DEV)); net.eval()
    return net


# ------------------------------------------------------------------ direct (SynthSR-style)
def view_mask(v, shape):
    """k-space region (common frame, centred) that view v measures: ellipse in
    (partition, phase) with semi-axes 1/(2 dp) and the grid Nyquist; read axis full"""
    ax, _ = ORIENT[v]
    cp, cph = ax[0], ax[1]
    k = [np.fft.fftshift(np.fft.fftfreq(n, d=DX)) for n in shape]
    K = np.meshgrid(*k, indexing="ij")
    return ((K[cp] * 2 * DP[v]) ** 2 + (K[cph] * 2 * DX) ** 2) <= 1.0


NATIVE_SIGMA = None   # per-view noise std of ONE repeat in a view's own image, normalised units (set by calibrate)


def simulate_views(x, rng, sig1):
    """x: (B,1,n,n,n) truth (normalised). Returns inputs (B, 9, n,n,n):
    3 view images, 3 noise-level maps, 3 presence maps."""
    B = x.shape[0]; shape = x.shape[2:]
    X = torch.fft.fftshift(torch.fft.fftn(x, dim=(2, 3, 4)), dim=(2, 3, 4))
    imgs, sigs, pres = [], [], []
    drop = [None] * B
    for b in range(B):
        if rng.random() < 0.3:
            drop[b] = rng.integers(3)
    for i, v in enumerate(VIEWS):
        m = torch.tensor(view_mask(v, shape), device=x.device)
        # small misregistration: phase ramp (<= 0.3 voxel)
        k = [torch.fft.fftshift(torch.fft.fftfreq(n, device=x.device)) for n in shape]
        Kz, Ky, Kx = torch.meshgrid(*k, indexing="ij")
        sh = torch.tensor(rng.uniform(-0.3, 0.3, (B, 3)), dtype=torch.float32, device=x.device)
        ramp = torch.exp(-2j * math.pi * (sh[:, 0, None, None, None] * Kz + sh[:, 1, None, None, None] * Ky
                                          + sh[:, 2, None, None, None] * Kx))[:, None]
        img = torch.fft.ifftn(torch.fft.ifftshift(X * m * ramp, dim=(2, 3, 4)), dim=(2, 3, 4)).real
        # noise: same k-space region, level = one repeat / sqrt(nrep), amplified where the slab gain is low
        nrep = torch.tensor(rng.integers(1, 4, B), dtype=torch.float32, device=x.device)
        lev = torch.tensor(sig1[v] * rng.uniform(0.6, 1.6, B), dtype=torch.float32, device=x.device) / nrep.sqrt()
        w = torch.randn_like(x)
        n = torch.fft.ifftn(torch.fft.ifftshift(torch.fft.fftshift(torch.fft.fftn(w, dim=(2, 3, 4)), dim=(2, 3, 4)) * m,
                                                dim=(2, 3, 4)), dim=(2, 3, 4)).real
        n = n / n.std(dim=(2, 3, 4), keepdim=True)
        cp = ORIENT[v][0][0]
        prof = torch.tensor(1 / rng.uniform(0.6, 1.0), dtype=torch.float32)  # max amplification at the slab edge
        pos = torch.linspace(-1, 1, shape[cp], device=x.device)
        amp = 1 + (float(prof) - 1) * pos.abs() ** 4
        sh_ = [1, 1, 1, 1, 1]; sh_[2 + cp] = shape[cp]
        n = n * amp.view(sh_)
        img = img + lev.view(B, 1, 1, 1, 1) * n
        pr = torch.ones_like(x)
        # field-of-view cut for some samples: no data beyond a plane
        for b in range(B):
            if rng.random() < 0.15:
                ax = rng.integers(3); c = rng.integers(shape[ax] // 4, 3 * shape[ax] // 4)
                sl = [b, 0, slice(None), slice(None), slice(None)]; sl[2 + ax] = slice(c, None) if rng.random() < .5 else slice(0, c)
                pr[tuple(sl)] = 0
            if drop[b] == i:
                pr[b] = 0
        imgs.append(img * pr); sigs.append(lev.view(B, 1, 1, 1, 1).expand_as(x) * pr); pres.append(pr)
    return torch.cat(imgs + sigs + pres, 1)


def direct_forward(net, inp):
    """residual to the mean of the views that are present"""
    imgs, pres = inp[:, 0:3], inp[:, 6:9]
    base = (imgs * pres).sum(1, keepdim=True) / pres.sum(1, keepdim=True).clamp(min=1)
    return base + net(inp)


def train_direct(iters=2500, B=3, crop=56, seed=0):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    pool = np.load(G / "pool.npy")
    sig1 = json.loads((G / "native_sigma.json").read_text())
    net = UNet(9, 24).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time(); log = []
    for it in range(iters):
        x = batch(pool, rng, B, crop)
        inp = simulate_views(x, rng, sig1)
        out = direct_forward(net, inp)
        e = 6
        loss = (out - x)[..., e:-e, e:-e, e:-e].abs().mean()     # ignore the periodic-FFT border
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 200 == 0 or it == iters - 1:
            log.append(dict(it=it, loss=float(loss), t=time.time() - t0)); print(log[-1], flush=True)
    torch.save(net.state_dict(), G / "direct.pt")
    (G / "direct_log.json").write_text(json.dumps(log))


def load_direct():
    net = UNet(9, 24).to(DEV); net.load_state_dict(torch.load(G / "direct.pt", map_location=DEV)); net.eval()
    return net


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pool":
        make_pool()
    elif cmd == "denoiser":
        train_denoiser()
    elif cmd == "direct":
        train_direct()
