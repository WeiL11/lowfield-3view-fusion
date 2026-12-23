# lowfield-3view-fusion (`fuse3v`)

Three thick-slice low-field MRI scans in (sagittal, transverse, coronal), one sharp 1.76 mm
isotropic volume out.

## Quick start

**1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/)** and open it. Nothing else to install.

**2. Download this repo:** green **Code** button → **Download ZIP**, then unzip.

**3. Give it your data folder** (the one with the `.mrd` files and `mrd_loader.py`):

| | |
|---|---|
| Windows | drag the data folder onto **`run.bat`** |
| Mac / Linux | in Terminal, in this folder: `sh run.sh /path/to/data` |

The first run takes about 5–10 minutes (it builds the program and aligns the three scans).
After that, about 20 seconds.

**Your result:** `results/<data folder name>/tv__all3reps.nii.gz`. Open it in ITK-SNAP,
3D Slicer or FSLeyes.

The program finds which scan is sagittal, transverse and coronal by itself, and never changes
your data folder.

## Try another method

Add the method name at the end. `tv` is the default and the one to start with.

```bash
sh run.sh /path/to/data inr_tv
```

On Windows, open Command Prompt in this folder and type `run.bat D:\path\to\data inr_tv`.
All methods are listed [below](#methods); `all` runs every one.

## What data works

* Raw MR Solutions `.mrd` files from the 136 × 136 × 32 SPGR protocol, 3 repeats, all three views
  in one folder. DICOM / NIfTI images do not work: every method fits the raw k-space.
* `mrd_loader.py` (the scanner's reader) must be in the data folder. It is not part of this repo.

## If something goes wrong

| message | what to do |
|---|---|
| `Docker is not running` | open Docker Desktop, wait until it says "running", try again |
| `mrd_loader.py not found` | copy `mrd_loader.py` into the data folder |
| `No ... scan found` | one of the three views is missing from the folder |
| `Several ... scans fit` | you have two scans of one view: add e.g. `--cor NAME` (file name without `001.mrd`) |
| stops with `Killed` | Docker Desktop → Settings → Resources: give it more memory (tested with 8 GB) |

If one view was scanned twice with different slab sizes, the thicker slab is used and the
program tells you which one it skipped.

---

# Details

## Methods

| name | what it is |
|---|---|
| `tv` | k-space least squares over all views + total variation — **fast, recommended** |
| `inr_tv` | INR (multi-resolution grid + MLP) + TV, stopping chosen on held-out k-space lines — best on synthetic data |
| `ls_smooth` | k-space least squares + smoothness |
| `n2n` | Noise2Noise 3D U-Net trained per subject, repeat i → j (needs 3 repeats) |
| `smore_dc` | SMORE-style self-supervised 2D SR per view, averaged, + data consistency |
| `pnp` | plug-and-play: learned denoiser (`fuse3v/denoiser.pt`) alternated with exact data consistency |
| `direct` | SynthSR-style 3D U-Net (`fuse3v/direct.pt`) from the views' own images, no data consistency |
| `direct_dc` | `direct` + data consistency |
| `inr_grid` | INR fitted to all views' k-space, fixed step count |
| `inr_zs_cap` | INR, smaller grid, held-out stopping |
| `gauss` | 3D Gaussians fitted to all views' k-space |
| `gauss_sf` | 3D Gaussians + closed-form spectral penalty |
| `gabor` | Gabor primitives + spectral penalty |
| `single_sag/tra/cor` | reference: one scan alone on the common grid ("as scanned") |

All settings (regularisation weights, step counts) were picked once on two synthetic
validation subjects and are frozen; they are chosen automatically for 3-repeat vs 1-repeat
input. The two networks were trained once on random synthetic shapes.

The math is in `docs/formulas_en.png` (full) and `docs/simple_en.png` (one page).

## Without Docker

Python ≥ 3.10 with `pip install -r requirements.txt` (numpy, scipy, torch, nibabel).

```bash
python fuse3v.py auto /path/to/data --out results/mydata tv     # same as the Docker version
```

Or step by step:

```bash
python fuse3v.py prepare --work runs/phantom --mrd-dir /path/to/12182026 \
    --sag spgr_nominal_sag --tra spgr_nominal_transverse --cor spgr_nominal_coronal_largerFOV
python fuse3v.py run --work runs/phantom --method tv
```

`--reps 0` (or 1, 2) uses a single repeat. `prepare` also accepts one `.npz` per view
(`--npz-sag/-tra/-cor`) with `k` complex (3 repeats, echoes, 32, 136, 136), `mask` bool (32, 136)
and `vox` (read, phase, partition) in mm; **this input has not been tested yet**.
Output axes: x L–R, y A–P, z head–foot (transverse-scan axes), float32.
A different protocol or view orientation needs the constants in `fuse3v/core.py` changed.

## Reproduction results

Every method was run on the 2026-12-18 head phantom (all 3 repeats) and compared with the result
saved during the original experiments, using the same alignment
(`--geometry reference/phantom_2026-12-18`).
Difference = ‖new − saved‖ / ‖saved‖; 0.00% means below 0.005%.

| Method | Difference | Time |
|---|---|---|
| `tv` | 0.00% | 13 s |
| `ls_smooth` | 0.00% | 5 s |
| `pnp` | 0.00% | 51 s |
| `direct` | 0.00% | 2 s |
| `direct_dc` | 0.00% | 6 s |
| `smore_dc` | 0.00% | 1.7 min |
| `inr_grid` | 0.00% | 34 s |
| `gauss` | 0.00% | 2.8 min |
| `gauss_sf` | 0.00% | 4.6 min |
| `gabor` | 0.00% | 5.1 min |
| `inr_tv` | 0.10% | 5.8 min |
| `inr_zs_cap` | 0.53% | 4.5 min |
| `n2n` | 1.0% | 4.0 min |

Measured 2026-12-21 running directly on an M4 MacBook (no Docker, torch 2.9, Apple GPU for the
networks). The small differences in the last three most likely come from network training on that
GPU, which is not bit-for-bit repeatable.

If the alignment is redone from the raw data (the default), results differ from the saved ones by
2–7% depending on the method (correlation ≥ 0.997 for all): the estimated offsets move by
≤ 0.02 mm and the object mask by 0.8% of its voxels.

### In Docker

Same comparison, run in Docker on the M4 Mac. Docker uses the CPU only, so methods that train a
network or fit Gaussians are slower. The times are upper bounds: several tests shared the computer.

| Method | Difference | Time |
|---|---|---|
| `tv` | 0.01% | 15 s |
| `ls_smooth` | 0.00% | 12 s |
| `pnp` | 0.00% | 3.2 min |
| `direct` | 0.00% | 19 s |
| `direct_dc` | 0.00% | 24 s |
| `smore_dc` | 0.35% | 70 min |
| `inr_grid` | 0.00% | 2.8 min |
| `gauss` | 0.00% | 8.1 min |
| `gauss_sf` | 0.00% | 16 min |
| `gabor` | 0.02% | 11 min |
| `inr_tv` | 0.05% | 29 min |
| `inr_zs_cap` | 0.25% | 22 min |
| `n2n` | not checked yet | over 1 hour |

On a Mac, run `smore_dc` and `n2n` [without Docker](#without-docker). `all` includes both.

The Intel/AMD version of the image (what a Windows PC uses) was tested with `tv` in emulation:
0.02%. `run.bat` itself has not been tried on a Windows computer yet.

## Layout

```
Dockerfile, run.sh, run.bat   the one-step version
fuse3v.py            command-line tool (auto / prepare / run / list)
fuse3v/core.py       forward model per view (ViewOp), solvers
fuse3v/s02_register.py, s03_support.py   registration and object support
fuse3v/s04_methods.py, methods_g.py, lit_methods.py, smore.py, nets.py   methods
fuse3v/*.json        frozen settings;  fuse3v/*.pt  trained networks (5.7 MB each)
reference/phantom_2026-12-18/   registration + object mask used in the experiments
docs/                the math as images (formulas_*.png full, simple_*.png one page)
```
