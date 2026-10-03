import argparse
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image


def choose_level(slide: openslide.OpenSlide, target_magnification: float) -> int:
    objective = float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, target_magnification))
    target_downsample = objective / target_magnification
    downsamples = np.asarray(slide.level_downsamples, dtype=float)
    return int(np.argmin(np.abs(downsamples - target_downsample)))


def tissue_mask(slide: openslide.OpenSlide, max_size: int = 2048) -> tuple[np.ndarray, tuple[int, int]]:
    w, h = slide.dimensions
    scale = min(max_size / max(w, h), 1.0)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    thumb = np.asarray(slide.get_thumbnail(size).convert("RGB"))
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask > 0, size


def patch_tissue_ratio(mask: np.ndarray, thumb_size: tuple[int, int], slide_size: tuple[int, int], x0: int, y0: int, level0_size: int) -> float:
    sw, sh = slide_size
    tw, th = thumb_size
    x1 = int(x0 / sw * tw)
    y1 = int(y0 / sh * th)
    x2 = int(min(sw, x0 + level0_size) / sw * tw)
    y2 = int(min(sh, y0 + level0_size) / sh * th)
    region = mask[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    return float(region.mean()) if region.size else 0.0


def process_slide(path: Path, output_root: Path, patch_size: int, target_magnification: float, min_tissue_ratio: float) -> int:
    slide = openslide.OpenSlide(str(path))
    level = choose_level(slide, target_magnification)
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    mask, thumb_size = tissue_mask(slide)
    out_dir = output_root / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    level0_patch_size = int(round(patch_size * downsample))
    for y in range(0, level_h - patch_size + 1, patch_size):
        for x in range(0, level_w - patch_size + 1, patch_size):
            x0 = int(round(x * downsample))
            y0 = int(round(y * downsample))
            ratio = patch_tissue_ratio(mask, thumb_size, slide.dimensions, x0, y0, level0_patch_size)
            if ratio < min_tissue_ratio:
                continue
            patch = slide.read_region((x0, y0), level, (patch_size, patch_size)).convert("RGB")
            patch.save(out_dir / f"{x0}_{y0}.png")
            count += 1
    slide.close()
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--magnification", type=float, default=10.0)
    parser.add_argument("--min-tissue-ratio", type=float, default=0.5)
    parser.add_argument("--extensions", nargs="+", default=[".svs", ".tif", ".tiff", ".ndpi", ".mrxs"])
    args = parser.parse_args()
    wsi_dir = Path(args.wsi_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in wsi_dir.rglob("*") if p.suffix.lower() in set(args.extensions))
    for path in files:
        count = process_slide(path, output_dir, args.patch_size, args.magnification, args.min_tissue_ratio)
        print(f"{path.name}\t{count}")


if __name__ == "__main__":
    main()
