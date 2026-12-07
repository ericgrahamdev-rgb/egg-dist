#!/usr/bin/env python3
"""
Keep only the egg in black-on-white egg silhouette images.

The script removes the horizontal line and every black region that touches
the image border (corners, frames, vignettes, etc.). It uses no hand-picked
coordinates and no ellipse fitting, so the egg keeps its real shape.

How it works
------------
1. Threshold the image (Otsu), so black objects become foreground.
2. Apply a morphological opening with a round kernel. Thin parts such as the
   horizontal line disappear, while the thick, rounded egg stays as it is.
   The kernel starts small and grows until the egg comes loose from the line,
   so lines of different thickness are handled automatically.
3. Find connected regions. A region touching the image border (corners,
   frame, what is left of the line) is discarded. Of the rest, the largest
   solid, roughly convex region near the centre is the egg.
4. Open again with a kernel scaled to the egg's own size. This removes the
   small stubs of line left where the line met the egg, while every curve
   of the egg gentler than the kernel is kept exactly.
5. Fill any holes inside the egg and write the result.

Usage
-----
    # one image
    python isolate_egg.py egg.jpg out_dir

    # a whole folder (jpg/png/bmp/tif)
    python isolate_egg.py input_dir out_dir

    # also save the binary mask, a crop and a debug overlay
    python isolate_egg.py input_dir out_dir --mask --crop --debug

    # white egg on black background
    python isolate_egg.py input_dir out_dir --white-egg

Requires: opencv-python, numpy
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Kernel diameters to try, as fractions of the image's shorter side.
# Small first, so the egg's outline is kept as faithfully as possible.
KERNEL_FRACTIONS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08,
                    0.10, 0.12, 0.15, 0.18)

MIN_AREA_FRACTION = 0.01   # egg must cover at least 1% of the image
MIN_SOLIDITY = 0.85        # area / convex-hull area; an egg is close to 1


def binarize(gray, white_egg=False):
    """Return a mask where the objects (egg, line, corners) are 255."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mode = cv2.THRESH_BINARY if white_egg else cv2.THRESH_BINARY_INV
    _, fg = cv2.threshold(blur, 0, 255, mode + cv2.THRESH_OTSU)
    return fg


def fill_holes(mask):
    """Fill every hole inside the outer contour(s) of a mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def region_candidates(opened, allow_border):
    """Yield (score, mask) for each region that could be the egg."""
    h, w = opened.shape
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, 8)
    img_area = h * w
    cx_img, cy_img = w / 2.0, h / 2.0
    diag = np.hypot(w, h)

    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_AREA_FRACTION * img_area:
            continue

        touches = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
        if touches and not allow_border:
            continue

        region = np.where(labels == i, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        hull_area = cv2.contourArea(cv2.convexHull(max(contours,
                                                       key=cv2.contourArea)))
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < MIN_SOLIDITY:
            continue

        # Prefer big, solid regions near the centre of the image.
        cx, cy = centroids[i]
        centre_penalty = np.hypot(cx - cx_img, cy - cy_img) / diag
        score = area * solidity * (1.0 - centre_penalty)
        yield score, region


def disk(diameter):
    d = max(3, int(round(diameter)) | 1)                    # odd size
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def locate_egg(fg):
    """Step 1: grow the kernel until the egg comes loose from the line.

    Returns (rough_egg_mask, kernel_diameter) or (None, None).
    """
    short_side = min(fg.shape)
    # First pass: the egg must be free of the border.
    # Second pass (fallback): allow an egg that touches the border,
    # e.g. if an image is cropped tightly.
    for allow_border in (False, True):
        for frac in KERNEL_FRACTIONS:
            k = max(3, int(round(frac * short_side)) | 1)
            opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, disk(k))
            best = max(region_candidates(opened, allow_border),
                       key=lambda c: c[0], default=None)
            if best is not None:
                return best[1], k
    return None, None


def refine_egg(fg, rough, k_sep):
    """Step 2: remove the stubs of line left where the line met the egg.

    The first opening only needs a kernel just wider than the line, which
    leaves small stubs at the junctions. A second opening with a kernel
    scaled to the egg itself removes them while keeping the egg's real
    outline (any curve gentler than the kernel is preserved exactly).
    """
    dist = cv2.distanceTransform(rough, cv2.DIST_L2, 5)
    egg_radius = float(dist.max())            # radius of largest inner circle
    # Kernel diameter = the egg's inner radius (tested as the best trade-off:
    # bigger starts to blunt the pointed end, smaller leaves line stubs),
    # but always clearly wider than the line.
    k_final = max(1.5 * k_sep, egg_radius)
    k_final = min(k_final, 1.2 * egg_radius)

    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, disk(k_final))
    n, labels = cv2.connectedComponents(opened, connectivity=8)
    if n <= 1:
        return rough
    # Keep the region that overlaps the rough egg the most.
    overlap = np.bincount(labels[rough > 0].ravel(), minlength=n)
    overlap[0] = 0
    best = int(overlap.argmax())
    if overlap[best] == 0:
        return rough
    return np.where(labels == best, 255, 0).astype(np.uint8)


def find_egg(fg):
    """Return (egg_mask, kernel_size) or (None, None) if nothing is found."""
    rough, k = locate_egg(fg)
    if rough is None:
        return None, None
    egg = refine_egg(fg, rough, k)
    return fill_holes(egg), k


def process_image(path, out_dir, white_egg=False, save_mask=False,
                  save_crop=False, save_debug=False, pad=10):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[skip] cannot read {path.name}")
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fg = binarize(gray, white_egg)
    egg, k = find_egg(fg)
    if egg is None:
        print(f"[fail] no egg found in {path.name}")
        return False

    # Result in the same colours as the input: egg only, rest background.
    egg_val, bg_val = (255, 0) if white_egg else (0, 255)
    result = np.full_like(gray, bg_val)
    result[egg > 0] = egg_val

    stem = path.stem
    cv2.imwrite(str(out_dir / f"{stem}_egg.png"), result)

    if save_mask:
        cv2.imwrite(str(out_dir / f"{stem}_mask.png"), egg)

    if save_crop:
        x, y, bw, bh = cv2.boundingRect(egg)
        h, w = egg.shape
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        cv2.imwrite(str(out_dir / f"{stem}_crop.png"), result[y0:y1, x0:x1])

    if save_debug:
        overlay = img.copy()
        removed = (fg > 0) & (egg == 0)
        overlay[removed] = (0, 0, 255)          # removed parts in red
        contours, _ = cv2.findContours(egg, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (0, 200, 0), 3)  # egg outline
        cv2.imwrite(str(out_dir / f"{stem}_debug.png"), overlay)

    area = int((egg > 0).sum())
    print(f"[ok]   {path.name}: egg area {area} px, kernel {k} px")
    return True


def main():
    ap = argparse.ArgumentParser(
        description="Keep only the egg; remove the line and border objects.")
    ap.add_argument("input", help="an image file or a folder of images")
    ap.add_argument("output", help="folder for the results")
    ap.add_argument("--white-egg", action="store_true",
                    help="the egg is white on a black background")
    ap.add_argument("--mask", action="store_true",
                    help="also save the binary mask (egg = 255)")
    ap.add_argument("--crop", action="store_true",
                    help="also save the egg cropped to its bounding box")
    ap.add_argument("--debug", action="store_true",
                    help="also save an overlay: removed parts red, egg green")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        files = sorted(p for p in src.iterdir()
                       if p.suffix.lower() in IMAGE_EXTS)
    else:
        files = [src]
    if not files:
        sys.exit(f"No images found in {src}")

    ok = sum(process_image(p, out_dir, args.white_egg, args.mask,
                           args.crop, args.debug) for p in files)
    print(f"\nDone: {ok}/{len(files)} images processed -> {out_dir}")


if __name__ == "__main__":
    main()
