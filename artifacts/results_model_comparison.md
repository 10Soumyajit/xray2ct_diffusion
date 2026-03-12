| model | n_cases | mean_mae | mean_psnr | mean_ssim | mean_dice_lung_proxy | mean_dice_liver_proxy | mean_dice_bone_proxy | mean_nll | mean_sigma | cov_1sigma | cov_2sigma | checkpoint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_unet | 105 | 0.213543 | 10.287821 | 0.307988 | 0.327917 | 0.136436 | 0.686760 |  |  |  |  | artifacts/baseline_unet_best.pt |
| uncertainty_unet | 105 | 0.237221 | 9.722003 | 0.306950 | 0.252413 | 0.138105 | 0.796725 | 0.293555 | 1.298867 | 1.000000 | 1.000000 | artifacts\uncertainty_unet_v2_best.pt |
| diffusion_unet | 105 | 0.366516 | 7.023216 | 0.024787 | 0.230388 | 0.204680 | 0.385949 |  |  |  |  | artifacts/diffusion_unet_best.pt |
