| split | model | n_cases | mae | psnr | ssim | nll |
|---|---|---:|---:|---:|---:|---:|
| test | uncertainty_v2_refine | 40 | 0.343991 | 8.057346 | 0.085324 | -0.345826 |
| test | uncertainty_v3_refine | 40 | 0.191679 | 11.802189 | 0.538808 | -0.907988 |
| ext | uncertainty_v2_refine | 29 | 0.334401 | 8.300252 | 0.059794 | -0.338716 |
| ext | uncertainty_v3_refine | 29 | 0.196376 | 11.581628 | 0.519332 | -0.855326 |

| split | delta_mae_v3_minus_v2 | delta_psnr_v3_minus_v2 | delta_ssim_v3_minus_v2 | delta_nll_v3_minus_v2 |
|---|---:|---:|---:|---:|
| test | -0.152312 | 3.744844 | 0.453484 | -0.562162 |
| ext | -0.138025 | 3.281377 | 0.459538 | -0.516610 |
