# Real Paired Data

Place real paired chest DX/CR and CT data here.

## Structure

- `raw/dicom/`
  - Original DICOM files (keep untouched)
- `index/`
  - Manifests and split CSV/JSON files
- `processed/ct/`
  - Preprocessed CT volumes used for training/evaluation
- `processed/xray/`
  - Preprocessed X-ray images used for training/evaluation

## Notes

- Keep patient IDs pseudonymized.
- Do not commit protected raw clinical data to git.
- Store only metadata/manifests in version control when allowed.

## Build Paired Manifest

- Script: `scripts/build_real_paired_manifest.py`
- Default behavior:
  - reads X-ray metadata from `raw/dicom/manifest-1773309764310/metadata.csv`
  - attempts to find CT in the same metadata unless `--ct-metadata` is provided
  - writes outputs to `index/paired_manifest.csv`, `index/paired_manifest_summary.txt`, and `index/splits/`

Example:

```powershell
python scripts/build_real_paired_manifest.py `
  --xray-metadata data/real_paired/raw/dicom/manifest-1773309764310/metadata.csv `
  --ct-metadata data/real_paired/raw/dicom/manifest-CT/metadata.csv
```
