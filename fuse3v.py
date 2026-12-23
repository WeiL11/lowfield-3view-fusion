#!/usr/bin/env python3
"""fuse3v: fuse three orthogonal thick-slice MRI scans (sagittal, transverse, coronal) into one
1.76 mm isotropic 3D volume, with any of 13 methods, straight from raw k-space.

  python fuse3v.py prepare --work W --mrd-dir DIR --sag NAME --tra NAME --cor NAME [--loader-dir DIR]
  python fuse3v.py prepare --work W --npz-sag a.npz --npz-tra b.npz --npz-cor c.npz
  python fuse3v.py run     --work W --method tv [--method inr_tv ...|--method all] [--reps all|0|1|2]
  python fuse3v.py list
  python fuse3v.py auto DATA_DIR --out OUT_DIR [method ...]      (what the Docker image runs)

auto     does everything: finds the three views in DATA_DIR from the orientation stored in the
         .mrd files, prepares once (reused next time), reconstructs (default method: tv).
prepare  reads the three views' k-space, finds where each view sits relative to the transverse
         one (cross-correlation start, then a k-space fit of offsets, axis scales and slab
         brightness profiles) and the object support. Takes a few minutes; done once per subject.
run      reconstructs with the chosen method(s) and writes W/results/<method>__<reps>.nii.gz
         (+ .json with settings and timing). Settings were picked once on synthetic validation
         subjects (see the experiments repo) and are not tuned on your data.
"""
import argparse, json, os, sys, time, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "fuse3v"

METHODS = {
    # name: (module, short description)
    "ls_smooth":  ("g", "k-space least squares + smoothness (classical)"),
    "tv":         ("g", "k-space least squares + total variation (classical; fast, recommended)"),
    "n2n":        ("g", "Noise2Noise: 3D U-Net trained per subject repeat i -> repeat j (needs all 3 repeats)"),
    "smore_dc":   ("g", "SMORE-style self-supervised 2D SR per view, averaged, + data consistency"),
    "pnp":        ("g", "plug-and-play: learned denoiser alternated with exact data consistency"),
    "direct":     ("g", "SynthSR-style 3D U-Net from the views' own images (no data consistency)"),
    "direct_dc":  ("g", "SynthSR-style net + data consistency"),
    "inr_grid":   ("g", "INR (multi-resolution grid + MLP) fitted to all views' k-space"),
    "gauss":      ("g", "3D Gaussians fitted to all views' k-space"),
    "inr_zs_cap": ("lit", "INR, smaller grid, stopping chosen on held-out k-space lines"),
    "inr_tv":     ("lit", "INR + TV, held-out stopping (best on synthetic data; ~7 min)"),
    "gauss_sf":   ("lit", "3D Gaussians + closed-form spectral penalty"),
    "gabor":      ("lit", "Gabor primitives + spectral penalty"),
}
REFS = {f"single_{v}": f"reference: the {v} scan alone on the common grid (as scanned)" for v in ("sag", "tra", "cor")}


def setup(work):
    work = Path(work).resolve()
    os.environ.setdefault("NTHREADS", str(min(10, os.cpu_count() or 1)))
    (work / "cache").mkdir(parents=True, exist_ok=True)
    (work / "out").mkdir(parents=True, exist_ok=True)
    os.environ["FUSE3V_WORK"] = str(work)
    sys.path.insert(0, str(PKG))
    return work


# ------------------------------------------------------------------ prepare
def load_mrd(work, a):
    loader = Path(a.loader_dir or a.mrd_dir).resolve()
    sys.path.insert(0, str(loader))
    try:
        from mrd_loader import load_series
    except ImportError:
        raise SystemExit(f"mrd_loader.py not found in {loader}; pass --loader-dir")
    import numpy as np
    for v, name in (("sag", a.sag), ("tra", a.tra), ("cor", a.cor)):
        t = time.time()
        s = load_series(str(Path(a.mrd_dir).resolve()), name)
        g = s.geometry
        np.savez(work / "cache" / f"{v}.npz", k=s.primary.astype(np.complex64), mask=s.mask.astype(bool),
                 vox=np.array(g["voxel_mm_read_phase_part"], float), shift=s.partition_shift)
        meta = {k: (x.tolist() if isinstance(x, np.ndarray) else x) for k, x in g.items()}
        (work / "cache" / f"{v}_geometry.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"  {v}: {name} k-space {s.primary.shape} vox {g['voxel_mm_read_phase_part']} ({time.time()-t:.0f} s)", flush=True)


def import_npz(work, a):
    import numpy as np
    for v, p in (("sag", a.npz_sag), ("tra", a.npz_tra), ("cor", a.npz_cor)):
        d = np.load(p)
        for key in ("k", "mask", "vox"):
            if key not in d:
                raise SystemExit(f"{p}: missing array '{key}' (see README, input format)")
        np.savez(work / "cache" / f"{v}.npz", k=d["k"].astype(np.complex64), mask=d["mask"].astype(bool),
                 vox=np.asarray(d["vox"], float))
        print(f"  {v}: {p} k-space {d['k'].shape}", flush=True)


def check_shapes(work):
    import numpy as np
    for v in ("sag", "tra", "cor"):
        d = np.load(work / "cache" / f"{v}.npz")
        k, m = d["k"], d["mask"]
        if k.ndim != 5 or k.shape[0] != 3 or k.shape[2:] != (32, 136, 136) or m.shape != (32, 136):
            raise SystemExit(f"{v}: k-space shape {k.shape}, mask {m.shape}. This version needs "
                             "(3 repeats, echoes, 32, 136, 136) and mask (32, 136): the 136x136x32 SPGR protocol.")


def init_shift(work):
    """integer-voxel start for each view's offset, by cross-correlating its magnitude image
    (zoomed to 1.76 mm, axes mapped with the protocol's known orientation) with the transverse one"""
    import numpy as np
    from scipy import ndimage as ndi
    N, dx = 136, 240 / 136

    def img(v):
        d = np.load(work / "cache" / f"{v}.npz")
        k = d["k"]
        im = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(k, axes=(-3, -2, -1)), axes=(-3, -2, -1)), axes=(-3, -2, -1))
        return np.abs(im.mean(0)[0]), d["vox"]

    def to_iso(m, vox):
        z = ndi.zoom(m, (vox[2] / dx, 1, 1), order=1)
        out = np.zeros((N, m.shape[1], m.shape[2]), np.float32)
        n = z.shape[0]
        if n <= N:
            s = (N - n) // 2; out[s:s + n] = z
        else:
            s = (n - N) // 2; out = z[s:s + N]
        return out
    tra, vt = img("tra")
    T = ndi.gaussian_filter(to_iso(tra, vt), 3)
    b = (T - T.mean()) / T.std()
    known = {"sag": ([2, 0, 1], (1, 1, 0)), "cor": ([1, 0, 2], (1, 0, 0))}   # core.ORIENT, as found for this protocol
    res = {"tra": [0, 0, 0]}
    for v, (dest, flips) in known.items():
        m, vv = img(v)
        X = np.moveaxis(to_iso(m, vv), [0, 1, 2], dest)
        for ax, f in enumerate(flips):
            if f:
                X = np.flip(X, ax)
        X = ndi.gaussian_filter(np.ascontiguousarray(X), 3)
        a = (X - X.mean()) / X.std()
        cc = np.real(np.fft.ifftn(np.fft.fftn(a) * np.conj(np.fft.fftn(b)))) / a.size
        i = np.unravel_index(cc.argmax(), cc.shape)
        res[v] = [int(((ii + N // 2) % N) - N // 2) for ii in i]
        print(f"  {v}: start shift (z, y, x voxels) {res[v]}, correlation {cc.max():.2f}"
              + ("  <- low: check the views overlap / orientation" if cc.max() < 0.5 else ""), flush=True)
    (work / "out" / "shift0.json").write_text(json.dumps(res))


def prepare(a):
    work = setup(a.work)
    t0 = time.time()
    print("1/4 reading k-space", flush=True)
    if a.npz_sag:
        import_npz(work, a)
    elif a.mrd_dir:
        load_mrd(work, a)
    else:
        raise SystemExit("give --mrd-dir with --sag/--tra/--cor, or --npz-sag/--npz-tra/--npz-cor")
    check_shapes(work)
    if a.geometry:   # reuse a saved registration + support (e.g. reference/phantom_2026-12-18)
        import numpy as np
        g = Path(a.geometry)
        shutil.copy(g / "params.json", work / "out" / "params.json")
        np.save(work / "out" / "support.npy", np.load(g / "support.npz")["support"])
        print(f"geometry taken from {g} (registration skipped)", flush=True)
        return
    print("2/4 start position of each view", flush=True)
    init_shift(work)
    import s02_register, s03_support   # import after shift0.json exists (core reads it at import)
    print("3/4 registration, pass 1 (offsets, scales, slab profiles)", flush=True)
    s02_register.main(pass2=False)
    print("    object support", flush=True)
    s03_support.main()
    print("4/4 registration, pass 2 (with support)", flush=True)
    s02_register.main(pass2=True)
    print(f"prepared in {time.time()-t0:.0f} s -> {work}", flush=True)


# ------------------------------------------------------------------ run
def save_nifti(path, u):
    import numpy as np, nibabel as nib
    from core import DX
    d = np.transpose(np.asarray(u, np.float32), (2, 1, 0))          # u[z, y, x] -> [x, y, z]
    aff = np.diag([DX, DX, DX, 1.0]); aff[:3, 3] = -(np.array(d.shape) - 1) / 2 * DX
    img = nib.Nifti1Image(d, aff); img.header.set_xyzt_units("mm")
    nib.save(img, str(path))


def run(a):
    work = setup(a.work)
    if not (work / "out" / "params.json").exists() or not (work / "out" / "support.npy").exists():
        raise SystemExit(f"{work} is not prepared: run `fuse3v.py prepare` first")
    import numpy as np, torch
    import methods_g as MG, lit_methods as LM
    from core import native_image
    methods = list(METHODS) if "all" in a.method else a.method
    for m in methods:
        if m not in METHODS and m not in REFS:
            raise SystemExit(f"unknown method {m}; see `fuse3v.py list`")
    split = "full" if a.reps == "all" else f"rep{a.reps}"
    res = Path(a.out_dir).resolve() if a.out_dir else work / "results"
    res.mkdir(parents=True, exist_ok=True)
    sub = MG.Subject("real")
    for m in methods:
        t = time.time()
        if m in REFS:
            ys, _ = sub.split(split)
            u = native_image(sub.ops_ns[m.split("_")[1]], ys[m.split("_")[1]]) * sub.S
            info = {}
        elif m == "n2n" and split != "full":
            print(f"skip n2n: it needs all 3 repeats (--reps all)", flush=True)
            continue
        elif METHODS[m][0] == "g":
            u, info = MG.run(sub, m, split, MG.settings())
        else:
            u, info = LM.run(sub, m, split, LM.lit_settings())
        u = (u.detach().cpu().numpy() if torch.is_tensor(u) else np.asarray(u)) * sub.support
        name = f"{m}__{'reps' + a.reps if a.reps != 'all' else 'all3reps'}"
        save_nifti(res / f"{name}.nii.gz", u)
        info = {k: x for k, x in dict(info, method=m, reps=a.reps, seconds=round(time.time() - t, 1)).items() if k != "curve"}
        (res / f"{name}.json").write_text(json.dumps(info, indent=1, default=str))
        print(f"{m}: {res / (name + '.nii.gz')} ({time.time()-t:.0f} s)", flush=True)


# ------------------------------------------------------------------ auto
VIEW_CODE = {1: "tra", 2: "cor", 3: "sag"}      # second number of MULTI_ORIENTATION in the .mrd protocol


def find_views(data, loader, given):
    """{view: series name} for the three views in a folder, from the protocol stored in each file.
    Several scans of one view: the one with the thickest slab is used (the 2026-12-18 coronal was
    rescanned with a larger slab because the first one wrapped); if that ties, ask the user."""
    sys.path.insert(0, str(loader))
    from mrd_loader import find_series, read_mrd
    found = {"sag": [], "tra": [], "cor": []}
    for name in find_series(str(data)):
        first = data / f"{name}001.mrd"
        if not first.exists():
            continue
        p = read_mrd(str(first))[2]
        o = p.get("MULTI_ORIENTATION")
        v = VIEW_CODE.get(o[1] if isinstance(o, list) and len(o) > 1 else None)
        if v:
            found[v].append((float(p.get("fov_sl", 0)), name))
    out = {}
    for v, c in found.items():
        if given[v]:
            out[v] = given[v]
            continue
        if not c:
            raise SystemExit(f"No {v} scan found in the data folder. Three views are needed: sagittal, transverse, coronal.\n"
                             f"Found: { {k: [n for _, n in x] for k, x in found.items()} }")
        c.sort(reverse=True)
        if len(c) > 1 and c[0][0] == c[1][0]:
            raise SystemExit(f"Several {v} scans fit: {[n for _, n in c]}. Choose one by adding  --{v} NAME")
        out[v] = c[0][1]
        skipped = [n for _, n in c[1:]]
        print(f"  {v}: {out[v]}" + (f"   (not used: {', '.join(skipped)}, thinner slab)" if skipped else ""), flush=True)
    return out


class Quiet:
    """stdout that keeps the per-step numbers (JSON lines) in a log file and off the screen"""
    def __init__(self, log):
        self.log, self.buf, self.screen = open(log, "a"), "", sys.stdout

    def write(self, s):
        self.log.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if '{"' not in line:
                self.screen.write(line + "\n")
        return len(s)

    def flush(self):
        self.log.flush(); self.screen.flush()


def auto(a):
    if a.methods == ["list"]:
        return list_methods()
    methods = a.methods or ["tv"]
    bad = [m for m in methods if m != "all" and m not in METHODS and m not in REFS]
    if bad:
        raise SystemExit(f"Unknown method: {', '.join(bad)}\nChoose from: {', '.join(METHODS)}, all")
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    if not data.is_dir() or not any(data.glob("*.mrd")):
        raise SystemExit("No .mrd files in the data folder. Check the folder path (it must hold the raw scanner files, not DICOM / NIfTI).")
    loader = next((d for d in (data, ROOT) if (d / "mrd_loader.py").exists()), None)
    if loader is None:
        raise SystemExit("mrd_loader.py not found. Put a copy in the data folder, next to the .mrd files.")
    print("Finding the three views", flush=True)
    given = {v: getattr(a, v) for v in ("sag", "tra", "cor")}
    names = find_views(data, loader, given)
    for v, n in names.items():
        if not any(data.glob(f"{n}[0-9][0-9][0-9].mrd")):
            raise SystemExit(f"--{v} {n}: no files {n}001.mrd ... in the data folder")
    files = sorted(f for n in names.values() for f in data.glob(f"{n}[0-9][0-9][0-9].mrd"))
    stamp = {"views": names, "geometry": a.geometry, "files": {f.name: [f.stat().st_size, int(f.stat().st_mtime)] for f in files}}
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    sys.stdout = Quiet(work / "log.txt")
    done = work / "prepared.json"             # written only after prepare finished
    if done.exists() and json.loads(done.read_text()) == stamp:
        print("Already prepared: reusing the alignment from last time", flush=True)
    else:
        done.unlink(missing_ok=True)
        print("Preparing (about 3-5 minutes, only the first time)", flush=True)
        prepare(argparse.Namespace(work=work, mrd_dir=str(data), loader_dir=str(loader), npz_sag=None,
                                   geometry=a.geometry, **names))
        done.write_text(json.dumps(stamp, indent=1))
    print(f"Reconstructing: {', '.join(methods)}", flush=True)
    run(argparse.Namespace(work=work, method=methods, reps=a.reps, out_dir=str(out)))
    print("Done. The .nii.gz files are in your results folder.", flush=True)


def list_methods():
    for k, (_, d) in {**METHODS, **{k: (None, v) for k, v in REFS.items()}}.items():
        print(f"  {k:12s} {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare", help="read the three views, register them, find the object")
    p.add_argument("--work", required=True, help="work folder for this subject (created)")
    p.add_argument("--mrd-dir", help="folder with the MR Solutions .mrd files")
    p.add_argument("--loader-dir", help="folder with mrd_loader.py (default: --mrd-dir)")
    p.add_argument("--sag"); p.add_argument("--tra"); p.add_argument("--cor")
    p.add_argument("--npz-sag"); p.add_argument("--npz-tra"); p.add_argument("--npz-cor")
    p.add_argument("--geometry", help="folder with params.json + support.npz to reuse instead of registering")
    r = sp.add_parser("run", help="reconstruct with one or more methods")
    r.add_argument("--work", required=True)
    r.add_argument("--method", action="append", required=True, help="method name, repeatable, or 'all'")
    r.add_argument("--reps", default="all", choices=["all", "0", "1", "2"], help="all 3 repeats averaged, or one repeat")
    r.add_argument("--out-dir", help="default: <work>/results")
    sp.add_parser("list", help="list the methods")
    u = sp.add_parser("auto", help="everything in one go: find the views, prepare, reconstruct")
    u.add_argument("data", help="folder with the .mrd files")
    u.add_argument("methods", nargs="*", help="method names (default tv), 'all', or 'list'")
    u.add_argument("--out", required=True, help="results folder")
    u.add_argument("--sag"); u.add_argument("--tra"); u.add_argument("--cor")
    u.add_argument("--reps", default="all", choices=["all", "0", "1", "2"])
    u.add_argument("--geometry", help="reuse a saved alignment (reference/phantom_2026-12-18)")
    a = ap.parse_args()
    if a.cmd == "list":
        list_methods()
    elif a.cmd == "auto":
        auto(a)
    elif a.cmd == "prepare":
        prepare(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
