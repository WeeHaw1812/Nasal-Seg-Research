
from pathlib import Path
import shutil
import csv
import sys

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path("dataset/NasalSeg")
OUTPUT_DIR = Path("dataset/NasalSeg_Normalized")

IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

CANDIDATE_DIR = Path(
    "reports/geometry_test/all_candidates"
)

# 12 cases with geometry mismatch
CANDIDATE_PATIENTS = {
    "P025", "P039", "P042", "P074",
    "P089", "P096", "P100", "P101",
    "P105", "P108", "P118", "P129"
}

EXPECTED_PATIENTS = 130


# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================

if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
    sys.exit("ERROR: Original image or label directory not found.")

images = {
    p.name.replace("_img.nrrd", ""): p
    for p in IMAGE_DIR.glob("*_img.nrrd")
}

labels = {
    p.name.replace("_seg.nrrd", ""): p
    for p in LABEL_DIR.glob("*_seg.nrrd")
}

if len(images) != EXPECTED_PATIENTS:
    sys.exit(f"ERROR: Expected 130 CT files, found {len(images)}.")

if len(labels) != EXPECTED_PATIENTS:
    sys.exit(f"ERROR: Expected 130 Mask files, found {len(labels)}.")

if set(images) != set(labels):
    sys.exit("ERROR: CT and Mask patient IDs do not match.")

if not CANDIDATE_PATIENTS.issubset(images):
    sys.exit("ERROR: Some candidate patient IDs are missing.")

for patient in CANDIDATE_PATIENTS:
    candidate = CANDIDATE_DIR / f"{patient}_seg_candidate.nrrd"
    if not candidate.exists():
        sys.exit(f"ERROR: Candidate mask not found: {candidate}")

# Prevent accidental overwrite of an existing normalized dataset
if OUTPUT_DIR.exists():
    sys.exit(
        f"ERROR: Output directory already exists: {OUTPUT_DIR}\n"
        "Please inspect it before running this script again."
    )


# ============================================================
# 3. CREATE OUTPUT DIRECTORIES
# ============================================================

OUTPUT_IMAGE_DIR = OUTPUT_DIR / "images"
OUTPUT_LABEL_DIR = OUTPUT_DIR / "labels"

OUTPUT_IMAGE_DIR.mkdir(parents=True)
OUTPUT_LABEL_DIR.mkdir(parents=True)


# ============================================================
# 4. COPY CT AND SELECT MASK SOURCE
# ============================================================

manifest = []

for patient in sorted(images):

    # Always copy original CT
    source_image = images[patient]
    destination_image = OUTPUT_IMAGE_DIR / source_image.name

    shutil.copy2(source_image, destination_image)

    # Select original mask or geometry candidate
    if patient in CANDIDATE_PATIENTS:
        source_label = (
            CANDIDATE_DIR / f"{patient}_seg_candidate.nrrd"
        )
        label_source_type = "geometry_candidate"
    else:
        source_label = labels[patient]
        label_source_type = "original"

    destination_label = (
        OUTPUT_LABEL_DIR / f"{patient}_seg.nrrd"
    )

    shutil.copy2(source_label, destination_label)

    manifest.append({
        "patient_id": patient,
        "image_source": str(source_image),
        "label_source": str(source_label),
        "label_source_type": label_source_type,
        "normalized_image": str(destination_image),
        "normalized_label": str(destination_label),
    })


# ============================================================
# 5. WRITE MANIFEST
# ============================================================

manifest_path = OUTPUT_DIR / "normalization_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=manifest[0].keys()
    )
    writer.writeheader()
    writer.writerows(manifest)


# ============================================================
# 6. FINAL FILE COUNT CHECK
# ============================================================

normalized_images = list(OUTPUT_IMAGE_DIR.glob("*_img.nrrd"))
normalized_labels = list(OUTPUT_LABEL_DIR.glob("*_seg.nrrd"))

original_count = sum(
    item["label_source_type"] == "original"
    for item in manifest
)

candidate_count = sum(
    item["label_source_type"] == "geometry_candidate"
    for item in manifest
)

print("\n" + "=" * 55)
print("NORMALIZED DATASET CREATION REPORT")
print("=" * 55)

print(f"CT files:              {len(normalized_images)}")
print(f"Mask files:            {len(normalized_labels)}")
print(f"Original masks:        {original_count}")
print(f"Candidate masks:       {candidate_count}")
print(f"Manifest entries:      {len(manifest)}")

print(f"\nOutput directory: {OUTPUT_DIR}")
print(f"Manifest: {manifest_path}")

success = (
    len(normalized_images) == EXPECTED_PATIENTS
    and len(normalized_labels) == EXPECTED_PATIENTS
    and len(manifest) == EXPECTED_PATIENTS
    and original_count == 118
    and candidate_count == 12
)

print("\nRESULT:", "PASS" if success else "REVIEW")

if not success:
    sys.exit("Dataset creation completed, but validation needs review.")
