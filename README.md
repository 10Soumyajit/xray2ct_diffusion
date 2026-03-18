# Uncertainty-aware 3D CT Reconstruction (Chest)

This repository starts with a **dataset preparation pipeline** for chest CT to synthetic biplanar X-ray (PA/LAT) pairs.

## Project description

This project focuses on reconstructing a 3D chest CT volume from two synthetic X-ray projections (PA and LAT), with emphasis on uncertainty-aware modeling and interactive 3D visualization.

The end-to-end workflow includes:
- CT preprocessing from DICOM to normalized 3D volumes
- DRR generation (PA/LAT) from each CT
- Training and evaluation of three model tracks:
	- deterministic baseline (`baseline_unet`)
	- probabilistic baseline (`uncertainty_unet`)
	- conditional diffusion baseline (`diffusion_unet`)
- Quantitative comparison using MAE, PSNR, SSIM, anatomy-proxy Dice, and uncertainty calibration metrics
- Qualitative analysis with per-case figure panels
- Real-time interactive 3D viewer for reconstructed CT volumes

Main goal:
Produce visually and quantitatively credible 3D CT reconstructions where lung structures can be inspected in an interactive 3D view.

## What is included
- Dataset governance and curation templates
- Reproducible folder scaffold
- Manifest/split metadata templates
- QC checklist + thresholds
- Runnable scripts to initialize structure and validate manifests

## Quick start (Windows PowerShell)

```powershell
uv run python scripts\init_dataset.py
uv run python scripts\create_sample_manifest.py
uv run python scripts\validate_dataset.py --manifest data\index\manifest.csv
uv run python -m unittest discover -s tests -p "test_*.py"
```

## CT preprocessing

```powershell
uv run --with pydicom --with scipy python scripts\prepare_ct_jobs.py
uv run --with pydicom --with scipy python scripts\run_ct_preprocess.py --limit 5
```

## DRR generation (PA/LAT)

```powershell
uv run --with numpy --with scipy python scripts\run_drr_generation.py --limit 10 --progress-every 5
uv run --with numpy --with scipy python scripts\run_drr_generation.py --progress-every 25
```

## Train loader preview

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\preview_train_batch.py --split train --batch-size 2
```

## Baseline training script

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe -m pip install -r requirements.txt
D:/xray2ct_diffusion/.venv/Scripts/python.exe -m pip install torch torchvision torchaudio
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_unet_baseline.py --check-only --split train --batch-size 2
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_unet_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --num-workers 0 --cpu
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_unet_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --resume --cpu
```

Use `--cpu` for CPU-only runs, or remove `--cpu` to use CUDA when available.
Training writes [artifacts/baseline_unet_last.pt](artifacts/baseline_unet_last.pt), [artifacts/baseline_unet_best.pt](artifacts/baseline_unet_best.pt), and [artifacts/baseline_metrics.csv](artifacts/baseline_metrics.csv).

## Plot training curves

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\plot_baseline_metrics.py --metrics-csv artifacts\baseline_metrics.csv --out-dir artifacts
```

## Test evaluation

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\evaluate_baseline.py --checkpoint artifacts\baseline_unet_best.pt --split test --batch-size 1 --patch-size 64 --num-workers 0
```

Baseline evaluation writes SSIM and anatomy-proxy Dice fields (`dice_lung_proxy`, `dice_liver_proxy`, `dice_bone_proxy`) to the per-case and summary CSV outputs.
Threshold presets are available via `--threshold-profile baseline|uncertainty|diffusion` (baseline defaults to `baseline`).

## Uncertainty-aware baseline (Gaussian NLL)

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_uncertainty_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --num-workers 0 --cpu
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_uncertainty_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --resume --cpu
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\evaluate_uncertainty_baseline.py --checkpoint artifacts\uncertainty_unet_best.pt --split test --batch-size 1 --patch-size 64 --num-workers 0
```

Uncertainty evaluation includes the same reconstruction/anatomy metrics (`SSIM` + proxy Dice) in addition to NLL and uncertainty calibration terms.
By default it uses `--threshold-profile uncertainty`, which applies calibrated proxy thresholds (`bone_low=0.64`). You can override any threshold explicitly, e.g. `--bone-low 0.72`.

Model variants:
- `--model-variant v2` (default): improved depth-aware uncertainty network
- `--model-variant v1`: legacy baseline architecture for backward compatibility

Example retrain with improved architecture:

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_uncertainty_baseline.py --model-variant v2 --epochs 30 --batch-size 1 --patch-size 64 --num-workers 0 --lr 3e-4 --logvar-max 0.5 --warmup-epochs 5 --nll-weight-warmup 0.0 --l1-weight-warmup 1.0 --sigma-reg-weight-warmup 0.0 --nll-weight 0.2 --l1-weight 0.5 --sigma-reg-weight 0.05 --best-metric mae --metrics-csv artifacts\uncertainty_v2_metrics.csv --ckpt-last artifacts\uncertainty_unet_v2_last.pt --ckpt-best artifacts\uncertainty_unet_v2_best.pt

D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\evaluate_uncertainty_baseline.py --checkpoint artifacts\uncertainty_unet_v2_best.pt --split test --batch-size 1 --patch-size 64 --num-workers 0
```

These settings use a two-stage schedule (L1 warmup, then NLL-regularized finetune) to reduce mean-collapse in probabilistic training.

## Plot uncertainty calibration

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\plot_uncertainty_metrics.py --summary-csv artifacts\test_uncertainty_metrics.csv --per-case-csv artifacts\test_uncertainty_metrics_per_case.csv --out-dir artifacts
```

This command writes [artifacts/uncertainty_calibration_coverage.png](artifacts/uncertainty_calibration_coverage.png) and [artifacts/uncertainty_coverage_histograms.png](artifacts/uncertainty_coverage_histograms.png).

Uncertainty runs write [artifacts/uncertainty_unet_last.pt](artifacts/uncertainty_unet_last.pt), [artifacts/uncertainty_unet_best.pt](artifacts/uncertainty_unet_best.pt), [artifacts/uncertainty_metrics.csv](artifacts/uncertainty_metrics.csv), [artifacts/test_uncertainty_metrics.csv](artifacts/test_uncertainty_metrics.csv), and [artifacts/test_uncertainty_metrics_per_case.csv](artifacts/test_uncertainty_metrics_per_case.csv).

## Diffusion baseline (conditional DDPM/DDIM)

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_diffusion_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --timesteps 200 --val-sample-steps 20 --num-workers 0 --cpu
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\train_diffusion_baseline.py --epochs 1 --batch-size 1 --limit 20 --val-limit 8 --patch-size 64 --timesteps 200 --val-sample-steps 20 --resume --cpu
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\evaluate_diffusion_baseline.py --checkpoint artifacts\diffusion_unet_best.pt --split test --batch-size 1 --patch-size 64 --num-workers 0 --sample-steps 30
```

Diffusion evaluation also exports `mean_ssim`, `mean_dice_lung_proxy`, `mean_dice_liver_proxy`, and `mean_dice_bone_proxy` for direct literature-aligned comparison.
It defaults to `--threshold-profile diffusion` and also supports manual threshold overrides.

Diffusion runs write [artifacts/diffusion_unet_last.pt](artifacts/diffusion_unet_last.pt), [artifacts/diffusion_unet_best.pt](artifacts/diffusion_unet_best.pt), [artifacts/diffusion_metrics.csv](artifacts/diffusion_metrics.csv), [artifacts/test_diffusion_metrics.csv](artifacts/test_diffusion_metrics.csv), and [artifacts/test_diffusion_metrics_per_case.csv](artifacts/test_diffusion_metrics_per_case.csv).

## Config-driven experiment profiles (one command)

Profiles live in [configs/experiments](configs/experiments):
- [configs/experiments/quick.yaml](configs/experiments/quick.yaml): smoke runs
- [configs/experiments/full.yaml](configs/experiments/full.yaml): thesis-scale runs

Use one command per model/profile:

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile quick --model baseline --phase train-eval
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile quick --model uncertainty --phase train-eval
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile quick --model diffusion --phase train-eval

D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile full --model baseline --phase train-eval
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile full --model uncertainty --phase train-eval
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_experiment.py --profile full --model diffusion --phase train-eval
```

Useful flags:
- `--phase train|eval|train-eval`
- `--resume`
- `--cpu`
- `--dry-run` (print generated commands only)
- `--python D:/xray2ct_diffusion/.venv/Scripts/python.exe`

## One-command full evaluation + comparison

Run all three evaluators (baseline, uncertainty, diffusion) and rebuild consolidated comparison in one command:

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\run_full_evaluation.py --split test --batch-size 1 --patch-size 64 --num-workers 0 --diffusion-sample-steps 30
```

Useful flags:
- `--limit 10` (quick smoke)
- `--cpu`
- `--dry-run`
- `--baseline-checkpoint`, `--uncertainty-checkpoint`, `--diffusion-checkpoint`

## Next step
After dataset prep is validated, you can plug in model training modules (`UNet`, diffusion, uncertainty).

## Qualitative figure export (fixed test cases)

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\export_qualitative_figures.py --split test --num-cases 10 --patch-size 64 --diffusion-sample-steps 30 --out-dir artifacts\qualitative_test10 --metrics-csv artifacts\qualitative_test10\qualitative_metrics.csv
```

This writes per-case figure panels to [artifacts/qualitative_test10](artifacts/qualitative_test10) and a summary CSV at [artifacts/qualitative_test10/qualitative_metrics.csv](artifacts/qualitative_test10/qualitative_metrics.csv).

## 3D view of reconstructed CT (main output)

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\export_3d_reconstruction_view.py --split test --case-index 0 --model diffusion --patch-size 64 --diffusion-sample-steps 30 --out-dir artifacts\reconstruction_3d
```

This writes:
- 3D visualization PNG (GT vs reconstruction + error views)
- reconstructed volume `.npy`
- GT volume `.npy`
- text metrics summary

Output folder: [artifacts/reconstruction_3d](artifacts/reconstruction_3d)

## 3D review pack (no HTML)

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\launch_interactive_3d_view.py --split test --case-index 0 --model diffusion --patch-size 64 --diffusion-sample-steps 40 --smooth-sigma 0.9 --slice-step 2 --turntable-frames 48 --fps 10 --out-dir artifacts\reconstruction_3d_review
```

This creates a non-HTML review bundle for each case:
- one 6-panel PNG overview (`*_panel.png`)
- one rotating turntable MIP GIF (`*_turntable_mip.gif`)
- axial/coronal/sagittal slice-scroll GIFs
- reconstructed, GT, and error volumes (`*.npy`)
- text summary with MAE/PSNR/SSIM

## Napari desktop viewer (non-HTML interactive)

Install desktop viewer dependencies once:

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe -m pip install napari pyqt5
```

If you use model inference mode (`--manifest --model ...`), run with a torch-enabled environment.
In this repository that is typically `.venv311`:

```powershell
D:/xray2ct_diffusion/.venv311/Scripts/python.exe -m pip install napari pyqt5
```

Open existing reconstructed volumes:

```powershell
D:/xray2ct_diffusion/.venv/Scripts/python.exe scripts\launch_napari_ct_viewer.py --recon-npy artifacts\reconstruction_3d\case001_recon.npy --gt-npy artifacts\reconstruction_3d\case001_gt.npy --name case001
```

Run model inference and open the selected case directly in Napari:

```powershell
D:/xray2ct_diffusion/.venv311/Scripts/python.exe scripts\launch_napari_ct_viewer.py --manifest data\real_paired\index\manifest_real_paired.csv --split ext --case-index 0 --model uncertainty --checkpoint artifacts\uncertainty_unet_v3_real_finetune_best.pt --patch-size 64 --refine-uncertainty --save-out-dir artifacts\napari_cases
```

Layers shown in Napari:
- `GT` (if available)
- `Reconstruction`
- `AbsError` (if GT is available)

