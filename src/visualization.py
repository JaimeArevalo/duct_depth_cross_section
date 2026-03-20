# src/visualization.py
import cv2
import numpy as np


def draw_rounded_rect(img, center, size, radius=10, color=(0, 0, 255), thickness=2):
    """
    Draws a rounded rectangle centered at `center` on the image `img`.

    Args:
        img: OpenCV image (BGR).
        center: (x, y) rectangle center.
        size: (w, h) total size.
        radius: corner radius.
        color: color in BGR format.
        thickness: line thickness.
    """
    x, y = center
    w, h = size
    x1, y1 = int(x - w / 2), int(y - h / 2)
    x2, y2 = int(x + w / 2), int(y + h / 2)
    radius = int(min(radius, w / 2, h / 2))

    # Create drawing mask
    overlay = img.copy()

    # Straight lines
    cv2.line(overlay, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(overlay, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(overlay, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(overlay, (x2, y1 + radius), (x2, y2 - radius), color, thickness)

    # Rounded corners
    cv2.ellipse(overlay, (x1 + radius, y1 + radius), (radius, radius),
                180.0, 0, 90, color, thickness)
    cv2.ellipse(overlay, (x2 - radius, y1 + radius), (radius, radius),
                270.0, 0, 90, color, thickness)
    cv2.ellipse(overlay, (x2 - radius, y2 - radius), (radius, radius),
                0.0, 0, 90, color, thickness)
    cv2.ellipse(overlay, (x1 + radius, y2 - radius), (radius, radius),
                90.0, 0, 90, color, thickness)

    img[:] = overlay


def overlay_text_center(img, text, center, font_scale=0.6, color=(0, 0, 0), thickness=2):
    """
    Writes centered text at a point (useful for labels).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = int(center[0] - tw / 2)
    y = int(center[1] + th / 2)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness)


def draw_circle_overlay(img, center, radius, color=(0, 0, 0), thickness=2):
    """
    Draws a centered circle (useful for circular ducts).
    """
    cv2.circle(img, center, radius, color, thickness)


# Visualization: Occupancy Boxplot
def generate_boxplot(results, output_dir):
    """
    Generates a boxplot showing cable occupancy by duct type
    and saves it to the given output directory.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    # Separate data by duct type
    rect_values = [r["occupancy_percent"] for r in results if r["duct_type"] == "rect"]
    circ_values = [r["occupancy_percent"] for r in results if r["duct_type"] == "circ"]

    data, labels = [], []
    if rect_values:
        data.append(rect_values)
        labels.append("Rectangular Ducts")
    if circ_values:
        data.append(circ_values)
        labels.append("Circular Ducts")

    # Exit if there is no data
    if not data:
        print("⚠️ No data available for boxplot.")
        return

    # Create plot
    plt.figure(figsize=(8, 6))
    bp = plt.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        widths=0.5,
        showfliers=False,
    )

    # Colors
    colors = ["#4C72B0", "#55A868"]
    for patch, col in zip(bp['boxes'], colors[:len(data)]):
        patch.set_facecolor(col)

    # Add individual data points (scatter)
    for i, group in enumerate(data, start=1):
        if not group:
            continue
        x_jitter = np.random.normal(i, 0.06, size=len(group))
        plt.scatter(x_jitter, group, alpha=0.8, edgecolors='k', linewidths=0.3, s=30)

    # Labels
    plt.ylabel("Occupancy (%)")
    plt.title("Cable Occupancy Distribution by Duct Type")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    # Save
    plot_path = Path(output_dir) / "occupancy_boxplot.png"
    plt.savefig(str(plot_path), dpi=300)
    plt.close()
    print(f"[📈] Box plot saved to {plot_path}")
