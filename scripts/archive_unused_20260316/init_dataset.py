from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIRECTORIES = [
    "data/raw/lidc_dicoms",
    "data/raw/nsclc_dicoms",
    "data/interim/nifti",
    "data/processed/ct_1p5mm",
    "data/processed/drr_pa_lat_256",
    "data/splits",
    "data/qc/previews",
    "data/index",
]


def main() -> None:
    for rel in DIRECTORIES:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    print("Dataset directory scaffold created.")


if __name__ == "__main__":
    main()
