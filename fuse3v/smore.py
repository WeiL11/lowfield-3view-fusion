"""SMORE-style self-supervised super-resolution (Zhao et al. 2021; ECLARE, Remedios et al.
2023), adapted to our Fourier-encoded thick partitions.

Per subject and per view, no external data:
  1. the view's own image has 1.76 mm in-plane and 5 / 7.5 mm along its partition axis;
  2. take its in-plane slices, make them thick along one in-plane axis exactly the way the
     scanner makes the partition axis thick (keep only the k-space ellipse the view
     measures: partition semi-axis 1/(2 dp), phase semi-axis = grid Nyquist);
  3. train a small 2D network thick -> thin on those pairs;
  4. apply it to the planes that contain the partition axis (both of them, averaged).
The three super-resolved views are then averaged where each is inside its field of view.
The slice profile is known here (Fourier partitions), so ECLARE's profile estimation is not needed.
"""
import sys, json, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
G = Path(__file__).resolve().parent
sys.path.insert(0, str(G.parent)); sys.path.insert(0, str(G))
from core import *  # noqa
import nets

DEV = nets.DEV


class Net2D(torch.nn.Module):
    def __init__(self, c=48, depth=8):
        super().__init__()
        L = [torch.nn.Conv2d(1, c, 3, padding=1), torch.nn.ReLU()]
        for _ in range(depth - 2):
            L += [torch.nn.Conv2d(c, c, 3, padding=1), torch.nn.ReLU()]
        L += [torch.nn.Conv2d(c, 1, 3, padding=1)]
        self.f = torch.nn.Sequential(*L)

    def forward(self, x):
        return x + self.f(x)


def degrade(x, dp):
    """x: (B,1,n1,n2) slices; make axis n1 thick like a partition axis (ellipse in k1,k2)"""
    n1, n2 = x.shape[2:]
    k1 = torch.fft.fftfreq(n1, d=DX, device=x.device)
    k2 = torch.fft.fftfreq(n2, d=DX, device=x.device)
    K1, K2 = torch.meshgrid(k1, k2, indexing="ij")
    m = ((K1 * 2 * dp) ** 2 + (K2 * 2 * DX) ** 2) <= 1.0
    return torch.fft.ifft2(torch.fft.fft2(x) * m).real


def sr_view(img, pres, v, iters=800, seed=0):
    """img: (Z,Y,X) native image of view v (normalised), pres: its field-of-view mask"""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    cp = ORIENT[v][0][0]
    dp = nets.DP[v]
    others = [a for a in range(3) if a != cp]
    vol = torch.tensor(img, dtype=torch.float32, device=DEV)
    # training slices: planes perpendicular to the partition axis (full in-plane resolution)
    sl = vol.permute(cp, *others)                     # (n_cp, n_a, n_b)
    prs = torch.tensor(pres, device=DEV).permute(cp, *others)
    good = [i for i in range(sl.shape[0]) if float(prs[i].mean()) > 0.5 and float(sl[i].abs().mean()) > 0.05]
    net = Net2D().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    p = 64
    for it in range(iters):
        xs = []
        for _ in range(16):
            s = sl[good[rng.integers(len(good))]]
            if rng.random() < 0.5:
                s = s.T
            a = rng.integers(0, s.shape[0] - p + 1); b = rng.integers(0, s.shape[1] - p + 1)
            t = s[a:a + p, b:b + p]
            if rng.random() < 0.5:
                t = t.flip(0)
            xs.append(t)
        x = torch.stack(xs)[:, None]
        # degrade on a larger context would be cleaner; periodic FFT on the patch is fine for 64 px
        lr = degrade(x, dp)
        loss = (net(lr) - x).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    outs = []
    with torch.no_grad():
        for ax in others:   # planes that contain the partition axis: (cp, ax), stacked over the third axis
            third = [a for a in range(3) if a not in (cp, ax)][0]
            planes = vol.permute(third, cp, ax)[:, None]      # (n_third, 1, n_cp, n_ax)
            res = torch.cat([net(planes[i:i + 16]) for i in range(0, planes.shape[0], 16)])[:, 0]
            inv = np.argsort([third, cp, ax])
            outs.append(res.permute(*inv).cpu())
    return torch.stack(outs).mean(0).numpy()


def run(sub, split):
    from methods_g import fov_mask
    import s04_methods as M
    views, reps = M.SPLITS[split]
    ys, _ = sub.split(split)
    num = np.zeros(GRID, np.float32); den = np.zeros(GRID, np.float32)
    for v in views:
        key = sub.out / f"_smore_view_{v}_{''.join(map(str, reps))}.npy"
        pres = fov_mask(sub.ops_ns[v]).numpy()
        if key.exists():
            sr = np.load(key)
        else:
            img = (native_image(sub.ops_ns[v], ys[v]) / sub.scale).numpy() * pres
            t = time.time()
            sr = sr_view(img, pres, v)
            np.save(key, sr.astype(np.float32))
            print("  smore", sub.name, v, reps, round(time.time() - t), "s", flush=True)
        num += sr * pres; den += pres
    return torch.tensor(num / np.maximum(den, 1) * sub.scale)
