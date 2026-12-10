
import cv2
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"

SHAPES = [
    "lingkaran",
    "segitiga",
    "kotak",
    "bintang",
    "segilima"
]

FEATURE_COLUMNS = [
    "Object", "Shape", "Vertices", "Area",
    "Perimeter", "Aspect Ratio",
    "Circularity", "Solidity"
]


# ==========================================
# 1. PREPROCESSING
# ==========================================

def preprocessing(img, threshold=127):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY
    )

    return gray, binary


# ==========================================
# 2. CONTOUR DETECTION
# ==========================================

def contour_detection(binary, min_area=100):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [
        c for c in contours
        if cv2.contourArea(c) >= min_area
    ]

    return contours


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def feature_extraction(contour, epsilon=0.02):

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Vertices
    approx = cv2.approxPolyDP(
        contour, epsilon * perimeter, True
    )

    vertices = len(approx)

    # Aspect Ratio
    rect = cv2.minAreaRect(contour)
    w, h = rect[1]

    aspect_ratio = (
        max(w, h) / min(w, h)
        if min(w, h) > 0 else 0
    )

    # Circularity
    circularity = (
        4 * np.pi * area / perimeter**2
        if perimeter > 0 else 0
    )

    # Solidity
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    solidity = (
        area / hull_area
        if hull_area > 0 else 0
    )

    return (
        vertices, area, perimeter,
        aspect_ratio, circularity,
        solidity, approx
    )


# ==========================================
# 4. SHAPE CLASSIFICATION
# ==========================================

def shape_classification(vertices, ar, c, s):

    if vertices == 3 and s >= 0.90:
        return "Segitiga"

    elif vertices == 4 and s >= 0.90:
        return "Kotak"

    elif vertices == 5 and s >= 0.90:
        return "Segilima"

    elif 8 <= vertices <= 12 and s < 0.80:
        return "Bintang"

    elif (
        vertices >= 6
        and c >= 0.82
        and 1 <= ar <= 1.20
        and s >= 0.90
    ):
        return "Lingkaran"

    return "Tidak Dikenal"


# ==========================================
# 5. SHAPE COUNTING
# ==========================================

def shape_counting(counts, shape):

    shape = shape.lower()

    if shape in counts:
        counts[shape] += 1

    return counts


# ==========================================
# 6. SHAPE RECOGNITION PIPELINE
# ==========================================

def shape_recognition(
    img,
    threshold=127,
    epsilon=0.02,
    min_area=100
):

    gray, binary = preprocessing(img, threshold)

    contours = contour_detection(binary, min_area)

    contour_img = img.copy()
    feature_img = img.copy()
    result = img.copy()

    counts = {shape: 0 for shape in SHAPES}
    features = []

    cv2.drawContours(
        contour_img, contours, -1,
        (0, 255, 0), 2
    )

    for i, contour in enumerate(contours):

        # Feature Extraction
        v, a, p, ar, c, s, approx = (
            feature_extraction(contour, epsilon)
        )

        # Shape Classification
        shape = shape_classification(v, ar, c, s)

        # Shape Counting
        counts = shape_counting(counts, shape)

        # Menyimpan fitur geometri
        features.append({
            "Object": i + 1,
            "Shape": shape,
            "Vertices": v,
            "Area": round(a, 2),
            "Perimeter": round(p, 2),
            "Aspect Ratio": round(ar, 3),
            "Circularity": round(c, 3),
            "Solidity": round(s, 3)
        })

        x, y, w, h = cv2.boundingRect(contour)

        # Visualisasi poligon
        cv2.drawContours(
            feature_img, [approx], -1,
            (255, 150, 0), 2
        )

        # Visualisasi titik sudut
        for point in approx:
            px, py = point[0]

            cv2.circle(
                feature_img,
                (int(px), int(py)),
                4, (0, 0, 255), -1
            )

        cv2.putText(
            feature_img,
            f"#{i + 1} | V={v}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 150, 0), 2
        )

        # Warna kontur klasifikasi
        color = (0, 255, 0)

        if shape == "Tidak Dikenal":
            color = (0, 165, 255)

        cv2.drawContours(
            result, [contour], -1, color, 2
        )

        # Label bentuk
        cv2.putText(
            result,
            shape,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, color, 2
        )

    return {
        "gray": gray,
        "binary": binary,
        "contour": contour_img,
        "feature": feature_img,
        "result": result,
        "counts": counts,
        "features": features,
        "total": len(contours)
    }


# ==========================================
# 7. OUTPUT FORMAT
# ==========================================

def format_output(counts):

    output = "; ".join(
        f"{shape}={total}"
        for shape, total in counts.items()
    )

    return f"Hasil Deteksi Bentuk: {output}"


# ==========================================
# 8. TERMINAL OUTPUT
# ==========================================

def print_results(data, filename):

    print("\n===== SHAPE RECOGNITION =====")
    print("File:", filename)

    print("\n===== FEATURE EXTRACTION =====")

    for obj in data["features"]:

        print(f'\nObjek {obj["Object"]}')
        print(f'Vertices     : {obj["Vertices"]}')
        print(f'Area         : {obj["Area"]:.2f}')
        print(f'Perimeter    : {obj["Perimeter"]:.2f}')
        print(f'Aspect Ratio : {obj["Aspect Ratio"]:.3f}')
        print(f'Circularity  : {obj["Circularity"]:.3f}')
        print(f'Solidity     : {obj["Solidity"]:.3f}')
        print(f'Jenis Bentuk : {obj["Shape"]}')

    counts = data["counts"]
    recognized = sum(counts.values())

    print("\n===== SHAPE COUNTING =====")

    for shape, total in counts.items():
        print(f"{shape.capitalize()} : {total}")

    print("\nTotal kontur:", data["total"])
    print("Total dikenali:", recognized)
    print("Tidak dikenal:", data["total"] - recognized)

    print("\n" + format_output(counts))


# ==========================================
# 9. STANDALONE PROGRAM
# ==========================================

def main():

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        nargs="?",
        default=str(DATASET_DIR / "uji_01.png")
    )

    parser.add_argument(
        "--no-show",
        action="store_true"
    )

    args = parser.parse_args()
    path = Path(args.image)

    img = cv2.imread(str(path))

    if img is None:
        print("Gambar tidak ditemukan:", path)
        return

    data = shape_recognition(img)

    print_results(data, path.name)

    OUTPUT_DIR.mkdir(exist_ok=True)

    saved = cv2.imwrite(
        str(OUTPUT_DIR / f"{path.stem}_hasil.png"),
        data["result"]
    )

    if not saved:
        print("Gagal menyimpan hasil gambar.")

    if not args.no_show:

        cv2.imshow("Original Image", img)
        cv2.imshow("Binary Image", data["binary"])
        cv2.imshow("Shape Recognition", data["result"])

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
