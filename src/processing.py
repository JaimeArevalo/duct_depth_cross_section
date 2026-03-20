import os
import cv2
import numpy as np
import json
import math
from pathlib import Path

# Try to import config values (if you have config.py); otherwise use defaults
try:
    from config import BASE_DIR as CFG_BASE_DIR, OUTPUT_DIR as CFG_OUTPUT_DIR, OUT_SIZE as CFG_OUT_SIZE, INNER_PAD as CFG_INNER_PAD, INNER_RATIO as CFG_INNER_RATIO, MIN_CABLE_AREA as CFG_MIN_CABLE_AREA
except Exception:
    CFG_BASE_DIR = None
    CFG_OUTPUT_DIR = None
    CFG_OUT_SIZE = None
    CFG_INNER_PAD = None
    CFG_INNER_RATIO = None
    CFG_MIN_CABLE_AREA = None


# ---------------- CONFIG ----------------
BASE_DIR = Path(CFG_BASE_DIR) if CFG_BASE_DIR is not None else Path("D:/PROGRAMACION/ELVA/depth_estimation_project/Original_Dataset_Labeling")
DEPTH_DIR = BASE_DIR / "depth_outputs"

OUTPUT_DIR = Path(CFG_OUTPUT_DIR) if CFG_OUTPUT_DIR is not None else Path("D:/PROGRAMACION/ELVA/depth_estimation_project/outputs_cross_section_real2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SIZE = int(CFG_OUT_SIZE) if CFG_OUT_SIZE is not None else 512
INNER_PAD = int(CFG_INNER_PAD) if CFG_INNER_PAD is not None else 40
INNER_RATIO = float(CFG_INNER_RATIO) if CFG_INNER_RATIO is not None else 0.80
MIN_CABLE_AREA = int(CFG_MIN_CABLE_AREA) if CFG_MIN_CABLE_AREA is not None else 4

# Labels
CLASS_DUCT_CIRC = ["circular-duct", "circular_duct", "ducto", "circular"]
CLASS_DUCT_RECT = ["rectangular-duct", "rectangular_duct", "rect", "rectangular"]
CLASS_CABLE = ["cable", "cables", "wire"]

# Colors
COLOR_DUCT = (255, 0, 0)
COLOR_CABLE = (0, 255, 0)

DEPTH_SLICE_TOLERANCE = 15  # tolerance in depth difference


# ---------------- helpers ----------------
def read_labelme_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("shapes", [])


def get_polygon_mask(points, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = np.array(points, dtype=np.int32)
    if pts.size == 0:
        return mask
    cv2.fillPoly(mask, [pts], 255)
    return mask


def belongs_to_class(label, class_list):
    if not isinstance(label, str):
        return False
    label = label.lower()
    return any(name.lower() in label for name in class_list)


def shrink_contour(cnt, scale):
    M = cv2.moments(cnt)
    if M.get("m00", 0) == 0:
        return cnt
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    cntf = cnt.astype(np.float32)
    cntf[:, 0, 0] = (cntf[:, 0, 0] - cx) * scale + cx
    cntf[:, 0, 1] = (cntf[:, 0, 1] - cy) * scale + cy
    return cntf.astype(np.int32)


def load_depth_image(depth_path, target_shape=None):
    im = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if len(im.shape) == 3:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    else:
        gray = im.copy()
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if target_shape is not None and (
        gray.shape[0] != target_shape[0] or gray.shape[1] != target_shape[1]
    ):
        gray = cv2.resize(gray, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return gray


# ---------------- per-image processing ----------------
def process_json_image(json_path: Path):
    stem = json_path.stem
    img_path = BASE_DIR / (stem + ".jpg")
    if not img_path.exists():
        img_path = BASE_DIR / (stem + ".png")
    if not img_path.exists():
        print(f"[❌] No image for {stem}, skipping")
        return None

    # depth map
    depth_path_candidates = list(DEPTH_DIR.glob(f"{stem}*"))
    depth_path = None
    for c in depth_path_candidates:
        if c.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            depth_path = c
            break
    if depth_path is None:
        print(f"[⚠️] No depth map for {stem}, skipping")
        return None

    print(f"[→] Processing {stem} ...")
    img = cv2.imread(str(img_path))
    if img is None:
        print("  [!] Failed to read image")
        return None
    H_img, W_img = img.shape[:2]

    depth = load_depth_image(depth_path, target_shape=(H_img, W_img))
    if depth is None:
        print("  [!] Failed to read depth")
        return None

    shapes = read_labelme_json(json_path)
    if not shapes:
        print("  [!] No shapes in JSON")
        return None

    cable_mask_global = np.zeros((H_img, W_img), dtype=np.uint8)
    duct_shapes = []

    for s in shapes:
        label = s.get("label", "")
        pts = s.get("points", [])
        if belongs_to_class(label, CLASS_CABLE):
            cable_mask_global = cv2.bitwise_or(cable_mask_global, get_polygon_mask(pts, img.shape))
        elif belongs_to_class(label, CLASS_DUCT_RECT) or belongs_to_class(label, CLASS_DUCT_CIRC):
            duct_shapes.append((label, np.array(pts, dtype=np.int32)))

    if not duct_shapes:
        print("  [!] No duct shapes found")
        return None

    total_duct_area = 0
    total_cable_area = 0
    patches = []
    duct_types = []

    # ---------------- process each duct ----------------
    for idx, (label, pts) in enumerate(duct_shapes):
        try:
            local_mask = np.zeros((H_img, W_img), dtype=np.uint8)
            cv2.fillPoly(local_mask, [pts], 255)
            cnts, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            duct_cnt = max(cnts, key=cv2.contourArea)
            bbox_x, bbox_y, bbox_w, bbox_h = cv2.boundingRect(duct_cnt)

            duct_type = "rect" if belongs_to_class(label, CLASS_DUCT_RECT) else "circ"
            duct_types.append(duct_type)

            M = cv2.moments(duct_cnt)
            if M["m00"] != 0:
                cx_img = int(M["m10"]/M["m00"])
                cy_img = int(M["m01"]/M["m00"])
            else:
                cx_img = bbox_x + bbox_w//2
                cy_img = bbox_y + bbox_h//2

            denom = max(W_img, H_img)
            scale_factor = max(0.12, min(0.9, max(bbox_w, bbox_h) / denom * 1.2))
            max_dim_for_patch = max(24, int((OUT_SIZE - 2*INNER_PAD) * scale_factor))

            # ---------- RECTANGULAR ----------
            if duct_type == "rect":
                epsilon = 0.02 * cv2.arcLength(duct_cnt, True)
                approx = cv2.approxPolyDP(duct_cnt, epsilon, True)
                if len(approx) < 4:
                    hull = cv2.convexHull(duct_cnt)
                    approx = cv2.approxPolyDP(hull, epsilon, True)
                if len(approx) < 4:
                    continue

                src_quad = approx.reshape(-1, 2).astype(np.float32)
                w_real = np.linalg.norm(src_quad[1] - src_quad[0])
                h_real = np.linalg.norm(src_quad[3] - src_quad[0])
                aspect_ratio = (w_real / h_real) if h_real > 0 else 1.0

                if aspect_ratio >= 1.0:
                    w_tgt = max_dim_for_patch
                    h_tgt = max(4, int(round(w_tgt / aspect_ratio)))
                else:
                    h_tgt = max_dim_for_patch
                    w_tgt = max(4, int(round(h_tgt * aspect_ratio)))

                dst_quad = np.array([[0, 0], [w_tgt - 1, 0], [w_tgt - 1, h_tgt - 1], [0, h_tgt - 1]], np.float32)
                H_mat, _ = cv2.findHomography(src_quad, dst_quad)
                if H_mat is None:
                    continue

                duct_rect = cv2.warpPerspective(local_mask, H_mat, (w_tgt, h_tgt))
                cable_rect = cv2.warpPerspective(cable_mask_global, H_mat, (w_tgt, h_tgt))
                depth_rect = cv2.warpPerspective(depth, H_mat, (w_tgt, h_tgt))

                pad_x = int((1.0 - INNER_RATIO) * w_tgt / 2)
                pad_y = int((1.0 - INNER_RATIO) * h_tgt / 2)
                mask_inner = np.zeros((h_tgt, w_tgt), np.uint8)
                cv2.rectangle(mask_inner, (pad_x, pad_y), (w_tgt - pad_x - 1, h_tgt - pad_y - 1), 255, -1)

                duct_inner = cv2.bitwise_and(duct_rect, mask_inner)
                ys_inner, xs_inner = np.where(duct_inner > 0)
                if len(xs_inner) == 0:
                    continue
                median_depth = np.median(depth_rect[ys_inner, xs_inner])

                tol = DEPTH_SLICE_TOLERANCE
                mask_candidates = (mask_inner > 0) & (cable_rect > 0)
                dy, dx = np.where(mask_candidates)
                cable_filtered = np.zeros_like(cable_rect)
                if len(dx) > 0:
                    depth_vals = depth_rect[dy, dx].astype(np.float32)
                    sel = np.abs(depth_vals - median_depth) <= tol
                    cable_filtered[dy[sel], dx[sel]] = 255

                # suavizar bordes del cable
                cable_filtered = cv2.morphologyEx(cable_filtered, cv2.MORPH_OPEN,
                                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

                area_duct = int(np.count_nonzero(duct_inner))
                area_cable = int(np.count_nonzero(cable_filtered))

                patch = np.zeros((h_tgt, w_tgt, 3), np.uint8)
                patch[duct_rect > 0] = COLOR_DUCT
                patch[cable_filtered > 0] = COLOR_CABLE

            # ---------- CIRCULAR ----------
            else:
                (x_c, y_c), r = cv2.minEnclosingCircle(duct_cnt)
                x_c, y_c, r = int(x_c), int(y_c), int(r)
                x0, y0 = max(0, x_c - r - 2), max(0, y_c - r - 2)
                x1, y1 = min(W_img, x_c + r + 2), min(H_img, y_c + r + 2)
                duct_crop = local_mask[y0:y1, x0:x1]
                cable_crop = cable_mask_global[y0:y1, x0:x1]
                depth_crop = depth[y0:y1, x0:y1]

                tgt = max(16, max_dim_for_patch)
                duct_scaled = cv2.resize(duct_crop, (tgt, tgt))
                cable_scaled = cv2.resize(cable_crop, (tgt, tgt))
                depth_scaled = cv2.resize(depth_crop, (tgt, tgt))

                mask_h, mask_w = duct_scaled.shape
                cx_m, cy_m = mask_w // 2, mask_h // 2
                max_r = int(min(mask_w, mask_h) / 2)
                inner_r = int(round(max_r * INNER_RATIO))

                Y, X = np.ogrid[:mask_h, :mask_w]
                mask_inner = ((X - cx_m)**2 + (Y - cy_m)**2 <= inner_r**2).astype(np.uint8)*255
                duct_inner = cv2.bitwise_and(duct_scaled, mask_inner)

                ys_inner, xs_inner = np.where(duct_inner > 0)
                if len(xs_inner) == 0:
                    continue
                median_depth = np.median(depth_scaled[ys_inner, xs_inner])

                tol = DEPTH_SLICE_TOLERANCE
                mask_candidates = (mask_inner > 0) & (cable_scaled > 0)
                dy, dx = np.where(mask_candidates)
                cable_filtered = np.zeros_like(cable_scaled)
                if len(dx) > 0:
                    depth_vals = depth_scaled[dy, dx].astype(np.float32)
                    sel = np.abs(depth_vals - median_depth) <= tol
                    cable_filtered[dy[sel], dx[sel]] = 255

                # suavizar bordes del cable
                cable_filtered = cv2.morphologyEx(cable_filtered, cv2.MORPH_OPEN,
                                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

                area_duct = int(np.count_nonzero(duct_inner))
                area_cable = int(np.count_nonzero(cable_filtered))

                patch = np.zeros((tgt, tgt, 3), np.uint8)
                patch[duct_scaled > 0] = COLOR_DUCT
                patch[cable_filtered > 0] = COLOR_CABLE

            total_duct_area += area_duct
            total_cable_area += area_cable
            patches.append(patch)

        except Exception as ex:
            print(f" [!] Exception duct {idx}: {ex}")

    # ---------- build frontal layout ----------
    if not patches:
        print("  [!] No valid patches generated")
        return None

    out = np.ones((OUT_SIZE, OUT_SIZE, 3), np.uint8) * 255
    num = len(patches)
    max_h = max(p.shape[0] for p in patches)
    max_w = max(p.shape[1] for p in patches)
    gap = 30

    total_w = num * max_w + (num - 1) * gap
    layout_horizontal = total_w <= OUT_SIZE

    if layout_horizontal:
        start_x = (OUT_SIZE - total_w) // 2
        y0 = (OUT_SIZE - max_h) // 2 -40
        x = start_x
        for patch in patches:
            ph, pw = patch.shape[:2]
            y_offset = y0 + (max_h - ph)//2
            out[y_offset:y_offset+ph, x:x+pw] = patch
            x += max_w + gap
    else:
        total_h = num * max_h + (num - 1) * gap
        start_y = (OUT_SIZE - total_h) // 2
        x0 = (OUT_SIZE - max_w) // 2
        y = start_y
        for patch in patches:
            ph, pw = patch.shape[:2]
            x_offset = x0 + (max_w - pw)//2
            out[y:y+ph, x_offset:x_offset+pw] = patch
            y += max_h + gap

    # ---------- add text ----------
    if len(set(duct_types)) == 1:
        duct_type_global = duct_types[0]
    else:
        duct_type_global = "multiple"

    occupancy = 100.0 * total_cable_area / total_duct_area if total_duct_area > 0 else 0.0
    lines = [
        f"Duct type: {duct_type_global}",
        f"Duct area: {int(total_duct_area)} px2",
        f"Cable area: {int(total_cable_area)} px2",
        f"Occupancy: {occupancy:.2f}%",
    ]

    font_scale = 0.6
    thickness = 1
    line_height = 22
    bottom_margin = 1

    text_height = len(lines) * line_height
    y0 = OUT_SIZE - text_height - bottom_margin

    for i, line in enumerate(lines):
        cv2.putText(out, line, (20, y0 + i * line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    thickness, cv2.LINE_AA)

    out_path = OUTPUT_DIR / f"{stem}_combined_depth.jpg"
    cv2.imwrite(str(out_path), out)
    print(f" [💾] Saved: {out_path.name}")

    return {
        "filename": stem,
        "duct_type": duct_type_global,
        "duct_area_px2": int(total_duct_area),
        "cable_area_px2": int(total_cable_area),
        "occupancy_percent": float(occupancy),
    }


# ---------------- dataset loop ----------------
def process_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    json_files = list(dataset_dir.glob("*.json"))
    results = []
    print(f"🔍 Found {len(json_files)} JSON files.")
    for json_path in json_files:
        res = process_json_image(json_path)
        if res:
            results.append(res)
    print(f"✅ Done. Valid results: {len(results)}")
    return results


# ---------------- run ----------------
if __name__ == "__main__":
    process_dataset(BASE_DIR)
