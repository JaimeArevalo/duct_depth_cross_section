# Duct Occupancy & Depth Estimation via 2D Projection Rectification

A modular Python tool that generates cross-sectional views of ducts and computes cable occupancy by combining LabelMe annotations with precomputed depth maps.
Depth maps must be produced with the depth_Intel-dpt-large model (or an equivalent high-quality model) and placed in depth_outputs/. The processing script finds the plane at the duct mouth using depth information and selects cable pixels that intersect that plane to build a true cross-section view.

Key points

Input: LabelMe JSON annotations (ducts, cables) + RGB images + precomputed depth maps (from depth_Intel-dpt-large).

Processing: fuse labels + depth → estimate plane at duct mouth → extract cable pixels crossing that plane → produce centered cross-section images.

## 🧭 Overview

Given images labeled with `LabelMe` (JSON + image) and depth maps generated with `depth_Intel-dpt-large`, the tool:

1. Detects **ducts** (`Rectangular Duct` or `Circular Duct`) and **cables** (`Cable`)from the annotations.
2. Uses the depth map to estimate the duct mouth plane — the frontal depth slice where cables enter the duct.

3. Projects only the cable pixels that intersect this plane to build a true cross-sectional view of the duct interior.

4. Centers all ducts (single or multiple) in a normalized canvas, avoiding overlap and keeping consistent layout.

5. Computes:
   - Duct area (in px²)
   - Cable area (px²) within the selected depth slice
   - Occupancy percentage = `(Cable Area / Duct Area) × 100`
6. Produces:

- Combined depth + annotation visualizations

- Per-image cross-sectional views saved under output_frontal_proportional_rectified/

- A CSV report with computed metrics

- An optional boxplot summarizing occupancy statistics

---

## 🧰 Technologies Used

- **Python 3.12**
- **OpenCV** — image geometry and transformation
- **NumPy** — numeric computation
- **Matplotlib** — data visualization
- **Pathlib / JSON / CSV** — structured I/O management
- **Docker** (optional) — for containerized execution

---

## ⚙️ Requirements

Before installation, ensure you have:

- Python **≥ 3.10**
- `pip` installed
- (Optional) **Docker Desktop** for containerized runs

Python dependencies are listed in the file:

```bash
requirements.txt
```

---

## 💻 Installation

### 1. Clone the repository

```bash
git clone  https://github.com/AparedezO/Occupancy-Estimation-with-Perspective-Rectification.git
```

### 2. Create and activate a virtual environment (optional)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 🧱 Using Docker (optional)

Build the image:

```bash
docker build -t occupancy_app:latest .
```

Run the container:

```bash
docker run --rm -v "${PWD}/Original_Dataset_Labeling:/app/Original_Dataset_Labeling" -v "${PWD}/Report:/app/Report" -v "${PWD}/output_frontal_proportional_rectified:/app/output_frontal_proportional_rectified" -v "${PWD}/src:/app/src" occupancy_app:latest
```

---

## 🧩 Features

- ✅ Handles **rectangular** and **circular** ducts.
- ✅ Uses **OpenCV Homography (`cv2.findHomography`)** for geometric rectification.
- ✅ Applies **20% effective reduction** to cable areas to simulate physical packing.
- ✅ Outputs clean **frontal cross-sections** with rounded duct corners.
- ✅ Produces **statistical CSV** and **occupancy boxplot** by duct type.
- ✅ Robust to missing or noisy annotations.

---

## 🧠 Methodology

### 1. Homography-based Rectification

a 3×3 homography matrix `H` is computed:
\[
H = cv2.findHomography(src_quad, dst_quad)
\]
This maps the four corners of the duct polygon (`src_quad`) from the perspective view into a rectangular plane (`dst_quad`), resulting For rectangular ducts, in a front-facing orthographic projection via:
\[
(x', y', w') = H \cdot (x, y, 1)
\]
applied to all pixels with:

```python
rectified = cv2.warpPerspective(mask, H, (width, height))
```

### 2. Cable Area Shrinking

Cable regions are reduced by a √0.8 scaling factor, ensuring their effective area is 20% smaller:

```
cc_s = shrink_contour(cc, math.sqrt(0.8))
```

### 3. Statistical Outputs

All measurements are aggregated and saved as:

results_output_frontal_proportional_rectified.csv — tabular report

occupancy_boxplot.png — occupancy distributions by duct type

---

### 📂 Directory Structure

```
Occupancy_rotation_method/
│
├── Original_Dataset_Labeling/
│   ├── *.jpg / *.png      # Input images
│   ├── *.json             # LabelMe annotations
│
├── Report/
│   ├── occupancy_results.csv
│   ├── occupancy_boxplot.png
│
├── src/
│   ├── main.py
│   ├── config.py
│   ├── processing.py
│   ├── visualization.py
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

### 🚀 Usage

Place your LabelMe .json files and corresponding images (.jpg / .png) in:

```
Original_Dataset_Labeling/
```

Then Run:

```
python src/main.py
```

Outputs will appear under:

```
output_frontal_proportional_rectified/
```

All generated outputs (CSV + plots) will appear in:

```
Report/
```

---

### 📊 Outputs

| File                      | Description                               |
| ------------------------- | ----------------------------------------- |
| `*_frontal_rectified.jpg` | Rectified frontal view (rectangular duct) |
| `*_frontal_circular.jpg`  | Rectified view (circular duct)            |
| `occupancy_results.csv`   | Area and occupancy metrics                |
| `occupancy_boxplot.png`   | Boxplot comparing occupancy by duct type  |

Example visualization:

| filename | duct_type | duct_area_px2 | cable_area_px2 | occupancy_percent |
| -------- | --------- | ------------- | -------------- | ----------------- |
| img_001  | rect      | 25000         | 4800           | 19.2              |
| img_002  | circ      | 31000         | 5200           | 16.8              |

---

### 🧪 Testing

You can verify that the program works by running it on a small example dataset:

```
python src/main.py
```

Expected behavior:

CSV file and boxplot created inside the /Report directory

Console output showing processing progress (via tqdm)

If you’re using Docker, the same output should appear after running the container.

---

### 📷 Example Visualization

Below is an example of the generated outputs:

| Rectified Duct View                                    | Occupancy Boxplot                              |
| ------------------------------------------------------ | ---------------------------------------------- |
| ![Frontal Rectified Example](docs/example_frontal.png) | ![Occupancy Boxplot](docs/example_boxplot.png) |

---

### 🧑‍🔬 Author & Technical Notes

Developed as part of a duct cable occupancy estimation system using computer vision and 2D geometric modeling techniques.

Main computational steps:

Perspective-to-frontal projection via homography

Mask-based area computation

Morphological refinement

Visualization + statistical synthesis

---

### 🧾 License

This project is licensed under the MIT License.
You are free to use, modify, and distribute with attribution.

---

### 💡 Future Enhancements

Automatic corner detection using Hough or edge-fitting.

Support for elliptical ducts.

Integration with 3D occupancy modeling.

Real-world unit calibration from reference markers.

---
