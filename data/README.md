# Data Directory

This folder contains metadata, split definitions, quality-control outputs, and processed derivatives used by the X-ray to CT reconstruction pipeline.

## Dataset Summary

This project uses chest CT data and derived synthetic biplanar X-ray projections (PA/LAT) for research and model development.

Typical data flow:
1. Raw source data (restricted medical imaging)
2. Interim preprocessing artifacts
3. Processed model-ready volumes and projections
4. Index/split files for reproducible train/val/test experiments

## Folder Structure

- `raw/`: original source files (restricted)
- `interim/`: temporary preprocessing outputs
- `processed/`: normalized/cropped arrays used by training/evaluation
- `index/`: manifest and indexing files
- `splits/`: train/val/test split definitions
- `qc/`: quality-control reports and checks

## Access and Distribution Policy

Medical imaging data in this project is NOT public in this repository.

We do not upload patient-related or source medical data to Git for ethical, legal, and privacy reasons, including:
- patient confidentiality and risk of re-identification
- institutional review and data-use restrictions
- licensing/terms of the original medical datasets

If you want to reproduce results, obtain the dataset directly from the official data provider(s) under their terms, approvals, and governance requirements, then run the project preprocessing scripts locally.

## Git Policy

Only lightweight metadata, manifests, and documentation should be committed.
Do not commit raw scans, identifiable medical files, or large derived arrays.
