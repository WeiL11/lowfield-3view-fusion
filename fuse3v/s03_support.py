"""Step 3: object support (where the phantom is).
Each view alone is spread back onto the grid (normalised back-projection; along a
view's fold-over directions it puts a copy at every alias position). The phantom
is bright in all three; a fold-over copy is bright in only some. So: smooth each,
take the voxel-wise minimum over views, threshold at 5% of its 99.5th percentile,
keep the largest piece, fill holes, dilate 5 voxels (9 mm). Everything outside is
fixed to zero in all later reconstructions, which also removes the fold-over
ambiguity outside each view's field of view."""
import sys
import numpy as np
from scipy import ndimage as ndi
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
from core import *  # noqa

def main():
    D = load_all()
    ops = make_ops(OUTD / "params.json", support=False)
    maps = []
    for v in VIEWS:
        y = torch.tensor(D[v]["Y"].mean(0))
        b = backproject_average(ops, {v: y}, {v: 1.0}).numpy()
        b = ndi.gaussian_filter(np.clip(b, 0, None), 2.0)
        maps.append(b / np.percentile(b, 99.5))
    s = np.min(maps, axis=0)
    m = s > 0.05
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_fill_holes(m)
    m = ndi.binary_dilation(m, iterations=5)
    np.save(OUTD / "support.npy", m)
    ext = []
    for a in range(3):
        idx = np.where(m.any(axis=tuple(j for j in range(3) if j != a)))[0]
        ext.append(round((idx.max() - idx.min() + 1) * DX, 1))
    print("support voxels", int(m.sum()), "fraction", round(float(m.mean()), 3), "extent z,y,x mm", ext)


if __name__ == "__main__":
    main()
