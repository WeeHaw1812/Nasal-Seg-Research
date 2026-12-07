
from pathlib import Path
import json
import sys

import SimpleITK as sitk
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_DIR = Path("nnUNet_raw/Dataset501_NasalSeg")

IMAGE_DIR = DATASET_DIR / "imagesTr"
LABEL_DIR = DATASET_DIR / "labelsTr"
JSON_PATH = DATASET_DIR / "dataset.json"

EXPECTED_CASES = 130
EXPECTED_LABELS = [0, 1, 2, 3, 4, 5]

EXPECTED_LABEL_MAPPING = {
    "background": 0,
    "maxillary_sinus_right": 1,
    "maxillary_sinus_left": 2,
    "nasal_cavity_right": 3,
    "nasal_cavity_left": 4,
    "nasal_pharynx": 5,
}


# ============================================================
# 2. CHECK DIRECTORY AND JSON
# ============================================================

for path in [IMAGE_DIR, LABEL_DIR, JSON_PATH]:
    if not path.exists():
        sys.exit(f"ERROR: Missing: {path}")

try:
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
except Exception as e:
    sys.exit(f"ERROR: Invalid JSON: {e}")

json_valid = (
    config.get("channel_names") == {"0": "CT"}
    and config.get("labels") == EXPECTED_LABEL_MAPPING
    and config.get("numTraining") == EXPECTED_CASES
    and config.get("file_ending") == ".nrrd"
)

print("Dataset JSON:", "PASS" if json_valid else "FAIL")

if not json_valid:
    print("Please inspect dataset.json")
    sys.exit(1)


# ============================================================
# 3. CHECK FILE COUNTS AND CASE IDs
# ============================================================

image_files = list(IMAGE_DIR.glob("*_0000.nrrd"))
label_files = list(LABEL_DIR.glob("*.nrrd"))

image_ids = {
    p.name.replace("_0000.nrrd", "")
    for p in image_files
}

label_ids = {
    p.name.replace(".nrrd", "")
    for p in label_files
}

count_valid = (
    len(image_files) == EXPECTED_CASES
    and len(label_files) == EXPECTED_CASES
    and image_ids == label_ids
)

print("Image files:", len(image_files))
print("Label files:", len(label_files))
print("Matched cases:", len(image_ids & label_ids))
print("File matching:", "PASS" if count_valid else "FAIL")

if not count_valid:
    sys.exit("ERROR: File count or case matching failed.")


# ============================================================
# 4. VERIFY EACH IMAGE-LABEL PAIR
# ============================================================

results = []

for patient in sorted(image_ids):

    image_path = IMAGE_DIR / f"{patient}_0000.nrrd"
    label_path = LABEL_DIR / f"{patient}.nrrd"

    try:
        image = sitk.ReadImage(str(image_path))
        label = sitk.ReadImage(str(label_path))

        geometry_valid = (
            image.GetDimension() == 3
            and label.GetDimension() == 3
            and image.GetSize() == label.GetSize()
            and np.allclose(
                image.GetSpacing(), label.GetSpacing()
            )
            and np.allclose(
                image.GetOrigin(), label.GetOrigin()
            )
            and np.allclose(
                image.GetDirection(), label.GetDirection()
            )
        )

        image_array = sitk.GetArrayFromImage(image)
        label_array = sitk.GetArrayFromImage(label)

        shape_valid = image_array.shape == label_array.shape

        actual_labels = np.unique(label_array).tolist()
        labels_valid = actual_labels == EXPECTED_LABELS

        passed = (
            geometry_valid
            and shape_valid
            and labels_valid
        )

        error = ""

    except Exception as e:
        geometry_valid = False
        shape_valid = False
        labels_valid = False
        actual_labels = []
        passed = False
        error = str(e)

    results.append({
        "patient": patient,
        "geometry": geometry_valid,
        "array_shape": shape_valid,
        "labels": labels_valid,
        "actual_labels": actual_labels,
        "status": "PASS" if passed else "FAIL",
        "error": error,
    })

    if not passed:
        print(f"{patient}: FAIL")
        print(results[-1])


# ============================================================
# 5. FINAL REPORT
# ============================================================

passed_count = sum(
    r["status"] == "PASS" for r in results
)

failed_count = len(results) - passed_count

print("\n" + "=" * 55)
print("nnU-Net DATASET VALIDATION")
print("=" * 55)

print(f"Patients checked: {len(results)}")
print(f"PASS: {passed_count}")
print(f"FAIL: {failed_count}")

overall_pass = (
    json_valid
    and count_valid
    and passed_count == EXPECTED_CASES
)

print("\nFINAL RESULT:", "PASS" if overall_pass else "REVIEW")

if not overall_pass:
    sys.exit(1)
