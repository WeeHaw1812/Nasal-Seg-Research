
import SimpleITK as sitk
import numpy as np
import pandas as pd

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path("dataset/NasalSeg")
CANDIDATE_DIR = Path("reports/geometry_test/all_candidates")

OUTPUT_DIR = Path("reports/geometry_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "P025", "P039", "P042", "P074",
    "P089", "P096", "P100", "P101",
    "P105", "P108", "P118", "P129"
]

TOLERANCE = 1e-6


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def geometry_to_dict(image, prefix):
    return {
        f"{prefix}_size": str(image.GetSize()),
        f"{prefix}_spacing": str(image.GetSpacing()),
        f"{prefix}_origin": str(image.GetOrigin()),
        f"{prefix}_direction": str(image.GetDirection()),
    }


def geometry_matches(image_a, image_b):
    return (
        image_a.GetSize() == image_b.GetSize()
        and np.allclose(
            image_a.GetSpacing(),
            image_b.GetSpacing(),
            atol=TOLERANCE,
            rtol=0
        )
        and np.allclose(
            image_a.GetOrigin(),
            image_b.GetOrigin(),
            atol=TOLERANCE,
            rtol=0
        )
        and np.allclose(
            image_a.GetDirection(),
            image_b.GetDirection(),
            atol=TOLERANCE,
            rtol=0
        )
    )


# ============================================================
# MAIN VALIDATION
# ============================================================

results = []

for patient in PATIENTS:

    print("\n" + "=" * 65)
    print("PATIENT:", patient)

    image_path = BASE_DIR / "images" / f"{patient}_img.nrrd"
    original_path = BASE_DIR / "labels" / f"{patient}_seg.nrrd"
    candidate_path = CANDIDATE_DIR / f"{patient}_seg_candidate.nrrd"

    row = {
        "Patient": patient,
        "Status": "REVIEW",
    }

    try:

        # Check files
        files_exist = (
            image_path.exists()
            and original_path.exists()
            and candidate_path.exists()
        )

        row["Files_exist"] = files_exist

        if not files_exist:
            print("FAIL: Missing file")
            row["Status"] = "MISSING_FILE"
            results.append(row)
            continue

        # Read images
        image = sitk.ReadImage(str(image_path))
        original = sitk.ReadImage(str(original_path))
        candidate = sitk.ReadImage(str(candidate_path))

        # Record geometry
        row.update(geometry_to_dict(image, "CT"))
        row.update(geometry_to_dict(original, "Original"))
        row.update(geometry_to_dict(candidate, "Candidate"))

        # Geometry validation
        geometry_pass = geometry_matches(candidate, image)

        row["Geometry_match_CT"] = geometry_pass

        # Voxel validation
        original_array = sitk.GetArrayFromImage(original)
        candidate_array = sitk.GetArrayFromImage(candidate)

        same_array_shape = (
            original_array.shape == candidate_array.shape
        )

        voxel_unchanged = (
            same_array_shape
            and np.array_equal(original_array, candidate_array)
        )

        row["Original_array_shape"] = str(original_array.shape)
        row["Candidate_array_shape"] = str(candidate_array.shape)
        row["Array_shape_match"] = same_array_shape
        row["Voxel_unchanged"] = voxel_unchanged

        # Data type
        row["Original_dtype"] = str(original_array.dtype)
        row["Candidate_dtype"] = str(candidate_array.dtype)
        row["Dtype_unchanged"] = (
            original_array.dtype == candidate_array.dtype
        )

        # Label validation
        unique_labels = np.unique(candidate_array).tolist()

        row["Unique_labels"] = str(unique_labels)
        row["Labels_valid"] = (
            unique_labels == [0, 1, 2, 3, 4, 5]
        )

        # Final status
        passed = (
            files_exist
            and geometry_pass
            and voxel_unchanged
            and same_array_shape
            and row["Dtype_unchanged"]
            and row["Labels_valid"]
        )

        row["Status"] = "PASS" if passed else "REVIEW"

        print("Geometry:", "PASS" if geometry_pass else "FAIL")
        print("Voxel integrity:", "PASS" if voxel_unchanged else "FAIL")
        print("Array shape:", "PASS" if same_array_shape else "FAIL")
        print("Data type:", "PASS" if row["Dtype_unchanged"] else "FAIL")
        print("Labels:", "PASS" if row["Labels_valid"] else "FAIL")
        print("FINAL:", row["Status"])

    except Exception as error:

        row["Status"] = "ERROR"
        row["Error"] = str(error)

        print("ERROR:", error)

    results.append(row)


# ============================================================
# EXPORT REPORT
# ============================================================

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "detailed_candidate_verification.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\n" + "=" * 65)
print("VALIDATION COMPLETED")

print(df["Status"].value_counts(dropna=False))

print("\nReport saved to:")
print(csv_path)
