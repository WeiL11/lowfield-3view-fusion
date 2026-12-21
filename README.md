# lowfield-3view-fusion (`fuse3v`)

Fuse three orthogonal thick-slice 3D MRI scans (sagittal, transverse, coronal) into one
1.76 mm isotropic volume, straight from raw k-space, with any of 13 reconstruction methods.
Built for the ~49 mT MR Solutions head-phantom data of 2026-12-18 (136 × 136 × 32 SPGR,
3 repeats). The experiments, synthetic test subjects and method comparison live in the
companion repo `inr-mri-sr-experiments`.

## Install

Python ≥ 3.10 with `numpy scipy torch nibabel` (tested: torch 2.9, macOS M4; the network part
uses Apple MPS if present, otherwise CPU; a CUDA GPU is not used yet).

```bash
pip install numpy scipy torch nibabel
```

## Use

```bash
# 1. once per subject (3.2 min on M4): read the three views, register them, find the object
python fuse3v.py prepare --work runs/phantom \
    --mrd-dir /path/to/12182026 \
    --sag spgr_nominal_sag --tra spgr_nominal_transverse --cor spgr_nominal_coronal_largerFOV

# 2. reconstruct: one method, several, or all
python fuse3v.py run --work runs/phantom --method tv
python fuse3v.py run --work runs/phantom --method inr_tv --method tv
python fuse3v.py run --work runs/phantom --method all
python fuse3v.py run --work runs/phantom --method tv --reps 0     # one repeat only

python fuse3v.py list    # all methods
```

Output: `runs/phantom/results/<method>__all3reps.nii.gz` (or `__reps0` …), float32,
1.76 mm isotropic, 136 × 176 × 136 (x L–R, y A–P, z head–foot, transverse-scan axes),
plus a `.json` with the settings and run time.

### Input

* **MR Solutions `.mrd` files** (as above). Reading them needs the scanner loader
  `mrd_loader.py` that sits in the data folder (not included here); `--mrd-dir` is searched for
  it, or give `--loader-dir`. EDITER noise cancellation and the partition-wrap fix are done
  by that loader.
* **or one `.npz` per view** (`--npz-sag a.npz --npz-tra b.npz --npz-cor c.npz`) with
  `k` complex (3 repeats, echoes, 32, 136, 136) k-space, `mask` bool (32, 136) acquired
  phase-encode lines, `vox` (read, phase, partition) voxel size in mm.

Not supported: magnitude images (DICOM / NIfTI) — every method fits the measured k-space.
This version expects the 136 × 136 × 32 protocol with 3 repeats and the view orientations of
the 2026-12-18 session (`core.ORIENT`); a different protocol needs those constants changed.

## Methods

| name | what it is | time (M4, 3 repeats) |
|---|---|---|
| `tv` | k-space least squares over all views + total variation — **fast, recommended** | 13 s |
| `inr_tv` | INR (multi-resolution grid + MLP) + TV, stopping chosen on held-out k-space lines — best on synthetic data | 5.8 min |
| `ls_smooth` | k-space least squares + smoothness | 5 s |
| `n2n` | Noise2Noise 3D U-Net trained per subject, repeat i → j (needs 3 repeats) | 4.0 min |
| `smore_dc` | SMORE-style self-supervised 2D SR per view, averaged, + data consistency | 1.7 min |
| `pnp` | plug-and-play: learned denoiser (`fuse3v/denoiser.pt`) alternated with exact data consistency | 51 s |
| `direct` | SynthSR-style 3D U-Net (`fuse3v/direct.pt`) from the views' own images, no data consistency | 2 s |
| `direct_dc` | `direct` + data consistency | 6 s |
| `inr_grid` | INR fitted to all views' k-space, fixed step count | 34 s |
| `inr_zs_cap` | INR, smaller grid, held-out stopping | 4.5 min |
| `gauss` | 3D Gaussians fitted to all views' k-space | 2.8 min |
| `gauss_sf` | 3D Gaussians + closed-form spectral penalty | 4.6 min |
| `gabor` | Gabor primitives + spectral penalty | 5.1 min |
| `single_sag/tra/cor` | reference: one scan alone on the common grid ("as scanned") | <1 s |

All settings (regularisation weights, step counts) were picked once on two synthetic
validation subjects and are frozen; they are chosen automatically for 3-repeat vs 1-repeat
input. The two networks were trained once on random synthetic shapes.

The math is in `docs/formulas_en.png` (full) and `docs/simple_en.png` (one page).

## Reproduction test

Tested 2026-12-21 on the head phantom (all 3 repeats), M4 MacBook, torch 2.9: every method's
output compared with the result saved during the original experiments
(relative difference = ‖new − saved‖ / ‖saved‖).

| method | A. same registration as the experiments (`--geometry reference/phantom_2026-12-18`) | B. full pipeline from raw data (registration redone) |
|---|---|---|
| tv, ls_smooth, pnp, direct, direct_dc, smore_dc, inr_grid, gauss, gauss_sf, gabor, single_tra | 0.00% (identical) | 2.2–6.3% |
| inr_tv | 0.10% | 4.5% |
| inr_zs_cap | 0.53% | 5.9% |
| n2n | 1.0% (network training is not bit-reproducible on MPS) | 7.3% |

A shows the code reproduces the experiments. B's 2–7% (correlation ≥ 0.997 for every method)
comes from the registration being re-estimated: offsets differ by ≤ 0.02 mm and the object mask
by 0.8% of its voxels. To reproduce the experiments' outputs exactly, prepare with:

```bash
python fuse3v.py prepare --work runs/phantom --mrd-dir /path/to/12182026 \
    --sag spgr_nominal_sag --tra spgr_nominal_transverse --cor spgr_nominal_coronal_largerFOV \
    --geometry reference/phantom_2026-12-18
```

## Layout

```
fuse3v.py            command-line tool (prepare / run / list)
fuse3v/core.py       forward model per view (ViewOp), solvers
fuse3v/s02_register.py, s03_support.py   registration and object support
fuse3v/s04_methods.py, methods_g.py, lit_methods.py, smore.py, nets.py   methods
fuse3v/*.json        frozen settings;  fuse3v/*.pt  trained networks (5.7 MB each)
reference/phantom_2026-12-18/   registration + object mask used in the experiments
docs/                the math as images (formulas_*.png full, simple_*.png one page; zh + en)
```
