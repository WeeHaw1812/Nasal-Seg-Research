
from pathlib import Path
import csv
import sys

import SimpleITK as sitk
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

ORIGINAL_DIR = Path("dataset/NasalSeg")
NORMALIZED_DIR = Path("dataset/NasalSeg_Normalized")
CANDIDATE_DIR = Path("reports/geometry_test/all_candidates")

MANIFEST_PATH = NORMALIZED_DIR / "normalization_manifest.csv"
REPORT_DIR = Path("reports/normalized_dataset")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "normalized_verification_report.csv"

EXPECTED_PATIENTS = 130
EXPECTED_LABELS = [0, 1, 2, 3, 4, 5]


# ============================================================
# 2. LOAD MANIFEST
# ============================================================

if not MANIFEST_PATH.exists():
    sys.exit(f"ERROR: Manifest not found: {MANIFEST_PATH}")

with open(MANIFEST_PATH, "r", newline="", encoding="utf-8") as f:
    manifest_rows = list(csv.DictReader(f))

manifest = {
    row["patient_id"]: row
    for row in manifest_rows
}

if len(manifest) != EXPECTED_PATIENTS:
    sys.exit(
        f"ERROR: Expected 130 manifest entries, found {len(manifest)}."
    )


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def geometry_equal(a, b):
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing())
        and np.allclose(a.GetOrigin(), b.GetOrigin())
        and np.allclose(a.GetDirection(), b.GetDirection())
    )


def arrays_equal(a, b):
    array_a = sitk.GetArrayFromImage(a)
    array_b = sitk.GetArrayFromImage(b)

    return (
        array_a.shape == array_b.shape
        and array_a.dtype == array_b.dtype
        and np.array_equal(array_a, array_b)
    )


# ============================================================
# 4. VERIFY EACH PATIENT
# ============================================================

results = []

for patient in sorted(manifest):

    row = manifest[patient]

    original_image_path = ORIGINAL_DIR / "images" / f"{patient}_img.nrrd"
    normalized_image_path = NORMALIZED_DIR / "images" / f"{patient}_img.nrrd"
    normalized_label_path = NORMALIZED_DIR / "labels" / f"{patient}_seg.nrrd"

    source_label_path = Path(row["label_source"])

    checks = {
        "files_exist": False,
        "image_voxels_unchanged": False,
        "label_voxels_unchanged": False,
        "image_geometry_unchanged": False,
        "label_geometry_matches_image": False,
        "labels_valid": False,
    }

    error_message = ""

    try:
        required_files = [
            original_image_path,
            normalized_image_path,
            normalized_label_path,
            source_label_path,
        ]

        if not all(path.exists() for path in required_files):
            missing = [str(p) for p in required_files if not p.exists()]
            raise FileNotFoundError(", ".join(missing))

        original_image = sitk.ReadImage(str(original_image_path))
        normalized_image = sitk.ReadImage(str(normalized_image_path))
        normalized_label = sitk.ReadImage(str(normalized_label_path))
        source_label = sitk.ReadImage(str(source_label_path))

        checks["files_exist"] = True

        checks["image_voxels_unchanged"] = arrays_equal(
            original_image, normalized_image
        )

        checks["label_voxels_unchanged"] = arrays_equal(
            source_label, normalized_label
        )

        checks["image_geometry_unchanged"] = geometry_equal(
            original_image, normalized_image
        )

        checks["label_geometry_matches_image"] = geometry_equal(
            normalized_label, normalized_image
        )

        label_array = sitk.GetArrayFromImage(normalized_label)
        actual_labels = np.unique(label_array).tolist()

        checks["labels_valid"] = actual_labels == EXPECTED_LABELS

    except Exception as e:
        error_message = str(e)

    passed = all(checks.values())

    results.append({
        "patient_id": patient,
        "label_source_type": row["label_source_type"],
        **checks,
        "actual_labels": (
            actual_labels if checks["files_exist"] else []
        ),
        "final_status": "PASS" if passed else "FAIL",
        "error": error_message,
    })

    print(
        f"{patient}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    if not passed:
        print("  Checks:", checks)
        if error_message:
            print("  Error:", error_message)


# ============================================================
# 5. SAVE REPORT
# ============================================================

fieldnames = list(results[0].keys())

with open(REPORT_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

passed_count = sum(
    row["final_status"] == "PASS"
    for row in results
)

failed_count = len(results) - passed_count

print("\n" + "=" * 60)
print("NORMALIZED DATASET VERIFICATION")
print("=" * 60)

print(f"Patients checked: {len(results)}")
print(f"PASS:             {passed_count}")
print(f"FAIL:             {failed_count}")

print(f"\nDetailed report: {REPORT_PATH}")

overall_pass = (
    len(results) == EXPECTED_PATIENTS
    and passed_count == EXPECTED_PATIENTS
    and failed_count == 0
)

print("\nFINAL RESULT:", "PASS" if overall_pass else "REVIEW")

if not overall_pass:
    sys.exit(1)
