| model | n_cases | mean_mae | mean_psnr | mean_ssim | mean_dice_lung_proxy | mean_dice_liver_proxy | mean_dice_bone_proxy | mean_nll | mean_sigma | cov_1sigma | cov_2sigma | checkpoint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_unet | 1 | 0.262065 | 9.326971 | 0.297777 | 0.314988 | 0.115536 | 0.750571 |  |  |  |  | artifacts\baseline_unet_best.pt |
| uncertainty_unet | 1 | 0.294469 | 9.607179 | 0.241254 | 0.289993 | 0.173861 | 0.000000 | -0.590865 | 0.299342 | 0.558998 | 0.932030 | artifacts\uncertainty_unet_best.pt |
| diffusion_unet | 1 | 0.397173 | 6.481711 | 0.029324 | 0.211518 | 0.137974 | 0.310505 |  |  |  |  | artifacts\diffusion_unet_best.pt |
