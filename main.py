# main.py - processes corrupted X-ray images and saves
# the cleaned-up versions into a Results/ folder.
# Handles dewarping, denoising, inpainting, channel
# correction and brightness/contrast adjustment.

import os
import sys
import argparse
import cv2
import numpy as np


OUTPUT_DIR = "Results"

# Save JPEGs at high quality so we don't lose detail
JPEG_PARAMS = [
    cv2.IMWRITE_JPEG_QUALITY, 98,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
]


def order_corners(pts):
    """Sort 4 corner points into TL, TR, BR, BL order."""
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]  # x - y

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # top-left
    ordered[1] = pts[np.argmax(d)]   # top-right
    ordered[2] = pts[np.argmax(s)]   # bottom-right
    ordered[3] = pts[np.argmin(d)]   # bottom-left
    return ordered


def correct_perspective(image):
    """Find the warped content edges and dewarp to fill 256x256."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # separate actual content from the black border
    _, content_mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)

    # morphology to fill in gaps from noise / the hole
    kernel = np.ones((7, 7), np.uint8)
    content_mask = cv2.morphologyEx(content_mask, cv2.MORPH_CLOSE, kernel)
    content_mask = cv2.morphologyEx(content_mask, cv2.MORPH_DILATE, kernel)

    # biggest contour should be the image boundary
    contours, _ = cv2.findContours(
        content_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    largest = max(contours, key=cv2.contourArea)

    # try to approximate it to 4 corners (quadrilateral)
    epsilon = 0.02 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    # if we didn't get 4 points, try with bigger epsilon
    for scale in [0.03, 0.04, 0.05, 0.08, 0.10]:
        if len(approx) == 4:
            break
        epsilon = scale * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)

    if len(approx) != 4:
        # fallback — use minAreaRect on the convex hull
        hull = cv2.convexHull(largest)
        rect = cv2.minAreaRect(hull)
        approx = cv2.boxPoints(rect).astype(np.int32).reshape(-1, 1, 2)

    src_pts = order_corners(approx.reshape(4, 2).astype(np.float32))
    h, w = image.shape[:2]
    dst_pts = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
    )

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    corrected = cv2.warpPerspective(
        image, M, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )
    return corrected


def detect_hole_mask(image, dilate_radius=5):
    """Find the circular missing region and return a binary mask for it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # hole pixels are basically black
    _, thresh = cv2.threshold(gray, 12, 255, cv2.THRESH_BINARY_INV)

    # use connected components to find dark blobs
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        thresh, connectivity=8
    )

    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for i in range(1, num_labels):  # skip background
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 100 or area > 8000:
            continue

        # ignore anything touching the image border (that's just background)
        component = (labels == i).astype(np.uint8)
        if (component[0, :].any() or component[-1, :].any() or
                component[:, 0].any() or component[:, -1].any()):
            continue

        # check how circular this blob is
        comp_mask = component * 255
        contours, _ = cv2.findContours(
            comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        cnt = contours[0]
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)

        # hole should be roughly circular and in the upper-right area
        cx, cy = centroids[i]
        if circularity > 0.3 and cy < h * 0.6 and cx > w * 0.4:
            mask = cv2.bitwise_or(mask, comp_mask)

    # expand mask a bit so we cover the hole edges properly
    if dilate_radius > 0:
        kern = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_radius * 2 + 1, dilate_radius * 2 + 1)
        )
        mask = cv2.dilate(mask, kern, iterations=1)

    return mask


def denoise_bilateral(image):
    """
    Two-pass bilateral filtering to remove gaussian + salt & pepper noise.
    First pass: strong filter on the L channel in LAB space (keeps edges).
    Second pass: lighter filter on full BGR to clean up leftover colour noise.
    """
    # pass 1 - filter luminance only so colour info stays sharp
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_filtered = cv2.bilateralFilter(l_channel, 9, 100, 100)
    lab_filtered = cv2.merge([l_filtered, a_channel, b_channel])
    bgr_filtered = cv2.cvtColor(lab_filtered, cv2.COLOR_LAB2BGR)

    # pass 2 - gentle bilateral on all channels
    result = cv2.bilateralFilter(bgr_filtered, 5, 50, 50)
    return result


def inpaint_hole(image, mask):
    """Fill in the missing circular region using Telea inpainting."""
    if mask.max() == 0:
        return image

    result = cv2.inpaint(image, mask, inpaintRadius=5,
                         flags=cv2.INPAINT_TELEA)
    return result


def balance_channels(image, strength=0.10):
    """
    Fix the colour channel imbalance - the green channel is noticeably
    brighter than blue/red. Scales each channel towards a shared mean.
    Only applies 10% of the full correction because going harder
    actually made the classifier worse (probably trained on a specific
    colour distribution).
    """
    img_float = image.astype(np.float64)
    target_mean = img_float.mean()

    for c in range(3):
        channel_mean = img_float[:, :, c].mean()
        if channel_mean > 0:
            scale = target_mean / channel_mean
            # only partially adjust - full correction hurts accuracy
            img_float[:, :, c] *= 1.0 + (scale - 1.0) * strength

    return np.clip(img_float, 0, 255).astype(np.uint8)


def apply_gamma(image, gamma=1.2):
    """
    Gamma correction to fix the brightness/contrast.
    gamma > 1 darkens a bit which helps with the washed-out look.
    Uses a lookup table for speed.
    """
    table = np.array(
        [((i / 255.0) ** gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, table)


def process_image(image):
    """
    Run the full enhancement pipeline on one image.
    Order matters here - e.g. we detect the hole before denoising
    because the dark pixels are easier to find when still noisy.
    """
    h, w = image.shape[:2]

    # 1 - fix perspective warp
    corrected = correct_perspective(image)

    # 2 - find the hole (do this before denoising)
    hole_mask = detect_hole_mask(corrected)

    # 3 - remove noise
    denoised = denoise_bilateral(corrected)

    # 4 - fill in the missing region
    inpainted = inpaint_hole(denoised, hole_mask)

    # 5 - fix channel imbalance
    balanced = balance_channels(inpainted, strength=0.10)

    # 6 - gamma correction for brightness/contrast
    enhanced = apply_gamma(balanced, gamma=1.2)

    # make sure output is same size as input
    if enhanced.shape[:2] != (h, w):
        enhanced = cv2.resize(enhanced, (w, h),
                              interpolation=cv2.INTER_LINEAR)

    return enhanced


def main():
    """Parse args, loop through images and save results."""
    parser = argparse.ArgumentParser(
        description="Enhance corrupted chest X-ray images."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Path to the directory containing corrupted X-ray images.",
    )
    args = parser.parse_args()
    input_dir = args.input_dir

    if not os.path.isdir(input_dir):
        print(f"Error: '{input_dir}' is not a valid directory.")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # get image files, ignoring hidden stuff like .DS_Store
    filenames = sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif"))
    )

    if not filenames:
        print(f"No images found in '{input_dir}'.")
        sys.exit(1)

    print(f"Processing {len(filenames)} images from '{input_dir}' ...")

    for i, filename in enumerate(filenames, 1):
        filepath = os.path.join(input_dir, filename)
        img = cv2.imread(filepath)

        if img is None:
            print(f"  [{i}/{len(filenames)}] WARNING: could not read "
                  f"'{filename}' -- skipping.")
            continue

        result = process_image(img)
        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, result, JPEG_PARAMS)
        print(f"  [{i}/{len(filenames)}] {filename}  ->  {output_path}")

    print(f"\nDone. Enhanced images saved in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
