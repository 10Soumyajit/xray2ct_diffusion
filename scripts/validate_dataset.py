import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_tools.validate import validate_manifest, validate_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset manifest and split coverage")
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest.csv")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)

    ok_manifest, manifest_msgs = validate_manifest(manifest_path)
    ok_splits, split_msgs = validate_splits(manifest_path)

    print("\nManifest validation")
    print("PASS" if ok_manifest else "FAIL")
    for msg in manifest_msgs:
        print(f"- {msg}")

    print("\nSplit validation")
    print("PASS" if ok_splits else "FAIL")
    for msg in split_msgs:
        print(f"- {msg}")

    if not (ok_manifest and ok_splits):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
