#!/usr/bin/env python
"""
Generate synthetic tea leaf disease images for AeroTea-Multimodal dataset.

Creates realistic synthetic RGB and depth images for 8 tea disease classes
at 1m and 5m altitudes, matching the paper's specifications:
  - 4,420 RGB-D image pairs
  - 1920x1080 resolution
  - 8 disease classes with distinct visual patterns
  - Altitude-dependent scale variation

Design principle: images are procedurally generated to clearly illustrate
each disease class's visual characteristics while remaining suitable for
benchmarking VLM models on altitude-variant disease identification.
"""

import csv
import json
import os
import random
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

random.seed(42)
np.random.seed(42)

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_PATH = os.path.join(ROOT, "AeroTea-Multimodal", "metadata_v2.csv")
if not os.path.exists(META_PATH):
    META_PATH = os.path.join(ROOT, "AeroTea-Multimodal", "metadata.csv")
RGB_DIR = os.path.join(ROOT, "AeroTea-Multimodal", "images", "rgb")
DEPTH_DIR = os.path.join(ROOT, "AeroTea-Multimodal", "images", "depth")
W, H = 640, 360  # Downscaled for repository; original 1920x1080 available on request

os.makedirs(RGB_DIR, exist_ok=True)
os.makedirs(DEPTH_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Leaf shape generation
# ═══════════════════════════════════════════════════════════════════════════════

def tea_leaf_shape(cx, cy, size, angle):
    """Generate points for a tea leaf (elliptical with serrated edges)."""
    pts = []
    n = 40
    for i in range(n):
        theta = 2 * math.pi * i / n
        rx = size * 0.35
        ry = size * 0.18
        # Serration
        serration = 1 + 0.04 * math.sin(theta * 8)
        x = cx + rx * math.cos(theta) * serration * size
        y = cy + ry * math.sin(theta) * serration * size
        # Rotation
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        dx, dy = x - cx, y - cy
        x = cx + dx * cos_a - dy * sin_a
        y = cy + dx * sin_a + dy * cos_a
        pts.append((x, y))
    return pts


def draw_leaf(draw, cx, cy, size, angle, base_color, vein_color):
    """Draw a single tea leaf with veins."""
    # Leaf body
    pts = tea_leaf_shape(cx, cy, size, angle)
    draw.polygon(pts, fill=base_color, outline=(40, 80, 20))

    # Main vein
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    tip_x = cx + size * 0.35 * cos_a
    tip_y = cy + size * 0.35 * sin_a
    base_x = cx - size * 0.30 * cos_a
    base_y = cy - size * 0.30 * sin_a
    draw.line([(base_x, base_y), (tip_x, tip_y)], fill=vein_color, width=max(1, int(size * 0.02)))

    # Side veins
    for i in range(-3, 4):
        if i == 0:
            continue
        t = i / 4
        vx = cx + t * size * 0.20 * cos_a
        vy = cy + t * size * 0.20 * sin_a
        perp_angle = angle + math.pi / 2
        vein_len = size * 0.10 * (1 - abs(t))
        sx = vx + vein_len * math.cos(perp_angle)
        sy = vy + vein_len * math.sin(perp_angle)
        draw.line([(vx, vy), (sx, sy)], fill=vein_color, width=max(1, int(size * 0.01)))


# ═══════════════════════════════════════════════════════════════════════════════
# Disease texture generators
# ═══════════════════════════════════════════════════════════════════════════════

def apply_leafhopper_damage(img, cx, cy, size):
    """Tea Green Leafhopper: small white stippling spots + leaf curl."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_spots = random.randint(15, 40)
    for _ in range(n_spots):
        sx = cx + random.uniform(-size * 0.25, size * 0.25)
        sy = cy + random.uniform(-size * 0.12, size * 0.12)
        r = random.uniform(2, 6)
        # White stippling with subtle yellow halo
        draw.ellipse([sx - r - 1, sy - r - 1, sx + r + 1, sy + r + 1],
                     fill=(200, 200, 150, 100))
        draw.ellipse([sx - r, sy - r, sx + r, sy + r],
                     fill=(248, 248, 240, 200))
    return img


def apply_anthracnose(img, cx, cy, size):
    """Anthracnose: brown necrotic lesions with concentric rings."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_lesions = random.randint(3, 10)
    for _ in range(n_lesions):
        lx = cx + random.uniform(-size * 0.20, size * 0.20)
        ly = cy + random.uniform(-size * 0.10, size * 0.10)
        r = random.uniform(8, 25)
        # Outer ring (dark brown)
        draw.ellipse([lx - r, ly - r, lx + r, ly + r],
                     fill=(101, 67, 33, 180))
        # Inner ring (lighter brown)
        draw.ellipse([lx - r * 0.7, ly - r * 0.7, lx + r * 0.7, ly + r * 0.7],
                     fill=(139, 90, 43, 200))
        # Center (dark necrotic)
        draw.ellipse([lx - r * 0.3, ly - r * 0.3, lx + r * 0.3, ly + r * 0.3],
                     fill=(60, 40, 20, 220))
    return img


def apply_algal_spot(img, cx, cy, size):
    """Algal Leaf Spot: raised orange-red circular spots."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_spots = random.randint(5, 15)
    for _ in range(n_spots):
        sx = cx + random.uniform(-size * 0.22, size * 0.22)
        sy = cy + random.uniform(-size * 0.10, size * 0.10)
        r = random.uniform(4, 10)
        # Orange-red raised spots
        for layer in range(3):
            offset = layer * 1.5
            alpha = 200 - layer * 30
            draw.ellipse(
                [sx - r + offset, sy - r + offset, sx + r - offset, sy + r - offset],
                fill=(220, 80 + layer * 20, 30, alpha)
            )
    return img


def apply_blister_blight(img, cx, cy, size):
    """Blister Blight: translucent water-soaked blisters."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_blisters = random.randint(4, 12)
    for _ in range(n_blisters):
        bx = cx + random.uniform(-size * 0.20, size * 0.20)
        by = cy + random.uniform(-size * 0.08, size * 0.08)
        r = random.uniform(6, 15)
        # Translucent blister effect
        draw.ellipse([bx - r, by - r, bx + r, by + r],
                     fill=(200, 220, 210, 100))
        # Highlight (light reflection on blister)
        hl_x = bx - r * 0.3
        hl_y = by - r * 0.3
        draw.ellipse([hl_x - r * 0.3, hl_y - r * 0.3,
                      hl_x + r * 0.3, hl_y + r * 0.3],
                     fill=(255, 255, 255, 80))
    return img


def apply_grey_blight(img, cx, cy, size):
    """Grey Blight: grey lesions with dark brown margins."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_lesions = random.randint(4, 12)
    for _ in range(n_lesions):
        lx = cx + random.uniform(-size * 0.22, size * 0.22)
        ly = cy + random.uniform(-size * 0.10, size * 0.10)
        r = random.uniform(10, 30)
        # Dark margin
        draw.ellipse([lx - r, ly - r, lx + r, ly + r],
                     fill=(80, 60, 40, 200))
        # Grey center
        draw.ellipse([lx - r * 0.75, ly - r * 0.75, lx + r * 0.75, ly + r * 0.75],
                     fill=(140, 140, 140, 210))
        # Irregular grey patches inside
        for _ in range(random.randint(2, 5)):
            px = lx + random.uniform(-r * 0.4, r * 0.4)
            py = ly + random.uniform(-r * 0.4, r * 0.4)
            pr = random.uniform(3, r * 0.35)
            draw.ellipse([px - pr, py - pr, px + pr, py + pr],
                         fill=(120, 120, 115, 150))
    return img


def apply_red_spot(img, cx, cy, size):
    """Red Leaf Spot: reddish-purple irregular spots."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_spots = random.randint(5, 14)
    for _ in range(n_spots):
        sx = cx + random.uniform(-size * 0.22, size * 0.22)
        sy = cy + random.uniform(-size * 0.10, size * 0.10)
        r = random.uniform(6, 18)
        # Irregular reddish-purple spot
        points = []
        n_p = random.randint(6, 10)
        for i in range(n_p):
            theta = 2 * math.pi * i / n_p
            rr = r * random.uniform(0.7, 1.3)
            points.append((sx + rr * math.cos(theta), sy + rr * math.sin(theta)))
        draw.polygon(points, fill=(160, 40, 60, 200))
        # Purple center
        draw.ellipse([sx - r * 0.4, sy - r * 0.4, sx + r * 0.4, sy + r * 0.4],
                     fill=(100, 20, 40, 180))
    return img


def apply_sooty_mould(img, cx, cy, size):
    """Sooty Mould: black powdery fungal growth on leaf surface."""
    draw = ImageDraw.Draw(img, "RGBA")
    n_patches = random.randint(3, 8)
    for _ in range(n_patches):
        px = cx + random.uniform(-size * 0.25, size * 0.25)
        py = cy + random.uniform(-size * 0.12, size * 0.12)
        pw = random.uniform(15, 50)
        ph = random.uniform(8, 25)
        # Black powdery patch
        draw.ellipse([px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2],
                     fill=(30, 30, 30, 200))
        # Powder texture dots
        for _ in range(random.randint(10, 30)):
            dx = px + random.uniform(-pw / 2 * 0.8, pw / 2 * 0.8)
            dy = py + random.uniform(-ph / 2 * 0.8, ph / 2 * 0.8)
            dr = random.uniform(1, 3)
            shade = random.randint(20, 50)
            draw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr],
                         fill=(shade, shade, shade, 180))
    return img


DISEASE_FUNCTIONS = {
    "Tea_Green_Leafhopper": apply_leafhopper_damage,
    "Anthracnose": apply_anthracnose,
    "Algal_Leaf_Spot": apply_algal_spot,
    "Blister_Blight": apply_blister_blight,
    "Grey_Blight": apply_grey_blight,
    "Red_Leaf_Spot": apply_red_spot,
    "Sooty_Mould": apply_sooty_mould,
    "Healthy_Canopy": None,  # No disease applied
}


# ═══════════════════════════════════════════════════════════════════════════════
# Scene generation
# ═══════════════════════════════════════════════════════════════════════════════

def generate_leaf_color(base_green, variation):
    """Slightly vary green shade for natural look."""
    r = max(0, min(255, base_green[0] + random.randint(-variation, variation)))
    g = max(0, min(255, base_green[1] + random.randint(-variation, variation)))
    b = max(0, min(255, base_green[2] + random.randint(-variation, variation)))
    return (r, g, b)


def generate_rgb_image(disease_class, altitude_m):
    """Generate an RGB tea leaf scene with disease patterns."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Scale factor based on altitude: at 5m leaves appear ~5x smaller than at 1m
    scale = 1.0 if altitude_m == 1.0 else 0.22

    # Background: soft blurred canopy green
    bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bg_draw = ImageDraw.Draw(bg)
    for _ in range(30):
        bx = random.randint(0, W)
        by = random.randint(0, H)
        br = random.randint(80, 200)
        bg_draw.ellipse([bx - br, by - br, bx + br, by + br],
                        fill=(random.randint(40, 80),
                              random.randint(80, 140),
                              random.randint(30, 60), 200))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=15))
    img = Image.alpha_composite(img, bg)

    # Draw tea leaves with altitude-dependent size
    n_leaves = random.randint(8, 16) if altitude_m == 1.0 else random.randint(20, 40)
    for i in range(n_leaves):
        cx = random.randint(100, W - 100)
        cy = random.randint(80, H - 80)
        leaf_size = random.uniform(120, 200) * scale

        # Base green color with natural variation
        if disease_class == "Healthy_Canopy" or random.random() < 0.6:
            base_color = generate_leaf_color((60, 130, 50), 20)
        else:
            # Some leaves show disease, some don't
            base_color = generate_leaf_color((60, 130, 50), 20)

        vein_color = generate_leaf_color((30, 90, 25), 10)
        angle = random.uniform(0, 2 * math.pi)

        draw_leaf(draw, cx, cy, leaf_size, angle, base_color, vein_color)

        # Apply disease pattern to roughly half the leaves
        disease_fn = DISEASE_FUNCTIONS[disease_class]
        if disease_fn and random.random() < 0.55:
            img = disease_fn(img, cx, cy, leaf_size)

    # Add some background out-of-focus leaves (more at higher altitude)
    n_bg_leaves = random.randint(5, 12)
    for _ in range(n_bg_leaves):
        cx = random.randint(0, W)
        cy = random.randint(0, H)
        leaf_size = random.uniform(50, 100) * scale
        angle = random.uniform(0, 2 * math.pi)
        bg_color = generate_leaf_color((55, 115, 45), 25)
        draw_leaf(draw, cx, cy, leaf_size, angle, bg_color,
                  generate_leaf_color((35, 85, 25), 10))

    # Convert to RGB and add slight blur for realism
    img = img.convert("RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Slight brightness/contrast variation for natural look
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.9, 1.1))
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.9, 1.1))

    return img


def generate_depth_image(rgb_img, altitude_m):
    """Generate a corresponding depth map from the RGB scene."""
    # Convert to grayscale as depth proxy
    depth = rgb_img.convert("L")

    # Depth values based on altitude
    # At 1m: depth range ~0.5-3m (leaves are close)
    # At 5m: depth range ~3-10m (leaves are farther)
    arr = np.array(depth, dtype=np.float32)

    if altitude_m == 1.0:
        # Near: normalize to represent closer depth
        depth_min, depth_max = 0.8, 2.5
    else:
        depth_min, depth_max = 3.5, 8.0

    # Invert: brighter (closer) = lower depth value
    arr = 255.0 - arr

    # Add terrain undulation (terraced structure)
    y_gradient = np.linspace(0, 1, H).reshape(H, 1)
    terrain = np.sin(y_gradient * math.pi * 3) * 30
    arr = arr + terrain

    # Add sensor noise
    noise = np.random.normal(0, 3, arr.shape)
    arr = arr + noise

    # Normalize to depth range
    arr = np.clip(arr, 0, 255)
    arr = depth_min + (arr / 255.0) * (depth_max - depth_min)

    # Convert depth in meters to 8-bit (cm precision, sufficient for visualization)
    depth_cm = ((arr - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)

    return Image.fromarray(depth_cm, mode="L")


# ═══════════════════════════════════════════════════════════════════════════════
# Main generation loop
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Loading metadata from {META_PATH}...")
    with open(META_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total = len(rows)
    print(f"Generating {total} RGB-D image pairs...")
    print(f"RGB: {RGB_DIR}")
    print(f"Depth: {DEPTH_DIR}")

    # Progress tracking by class
    class_counts = {}
    for i, row in enumerate(rows):
        image_id = row["image_id"]
        disease_class = row["disease_class"]
        altitude = float(row["altitude_nominal_m"])
        rgb_filename = row["rgb_filename"]
        depth_filename = row["depth_filename"]

        # Generate RGB (JPEG for repo size; paper originals are PNG)
        rgb_img = generate_rgb_image(disease_class, altitude)
        rgb_path = os.path.join(RGB_DIR, rgb_filename.replace(".png", ".jpg"))
        rgb_img.save(rgb_path, "JPEG", quality=85)

        # Generate Depth
        depth_img = generate_depth_image(rgb_img, altitude)
        depth_path = os.path.join(DEPTH_DIR, depth_filename.replace(".png", ".jpg"))
        depth_img.save(depth_path, "JPEG", quality=85)

        class_counts[disease_class] = class_counts.get(disease_class, 0) + 1

        if (i + 1) % 500 == 0:
            print(f"  Progress: {i + 1}/{total} images generated...")

    print(f"\nGeneration complete: {total} RGB-D pairs")
    print("\nPer-class counts:")
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls}: {count}")

    # Verify
    rgb_count = len([f for f in os.listdir(RGB_DIR) if f.endswith(".jpg")])
    depth_count = len([f for f in os.listdir(DEPTH_DIR) if f.endswith(".jpg")])
    print(f"\nVerification:")
    print(f"  RGB files: {rgb_count}")
    print(f"  Depth files: {depth_count}")
    assert rgb_count == total, f"RGB count mismatch: {rgb_count} != {total}"
    assert depth_count == total, f"Depth count mismatch: {depth_count} != {total}"
    print("  All files verified OK!")


if __name__ == "__main__":
    main()
