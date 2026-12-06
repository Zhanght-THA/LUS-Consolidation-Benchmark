"""Validate the released Audit_data tracks without changing their membership."""
import argparse
import json
from pathlib import Path

from PIL import Image


def validate_track(root, size, spec):
    if root.name != spec["directory"]:
        raise ValueError(f"Expected {spec['directory']}, got {root}")
    seen = set()
    for split, count in spec["counts"].items():
        folder = root / split
        images = {p.name for p in (folder / "images").glob("*.png")}
        masks = {p.name for p in (folder / "masks").glob("*.png")}
        if images != masks or len(images) != count:
            raise ValueError(f"{folder}: expected {count} same-name pairs; found {len(images)} images, {len(masks)} masks, {len(images ^ masks)} unmatched")
        patients = {name.split("_", 1)[0] for name in images}
        if len(patients) != spec["patients"][split] or patients & seen:
            raise ValueError(f"{folder}: patient partition differs from published counts or overlaps another split")
        seen.update(patients)
        for name in sorted(images):
            with Image.open(folder / "images" / name) as image:
                if image.size != (size, size):
                    raise ValueError(f"{folder}/images/{name}: wrong dimensions")
            path = folder / "masks" / name
            with Image.open(path) as mask:
                if mask.mode != "L" or mask.size != (size, size) or mask.getextrema()[1] > 1:
                    raise ValueError(f"{path}: expected {size}x{size} grayscale mask with labels 0 and 1")
        print(f"{folder}: {len(images)} paired images, {len(patients)} patients", flush=True)
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent directory of Size_512 and Size_224")
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / "configs/dataset_manifest.json").read_text())
    groups = [validate_track(args.root / spec["directory"], int(size), spec)
              for size, spec in manifest["sizes"].items()]
    if groups[0] != groups[1]:
        raise ValueError("Patient membership differs across tracks")


if __name__ == "__main__":
    main()
