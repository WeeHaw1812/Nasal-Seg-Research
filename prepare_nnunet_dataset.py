
from pathlib import Path
import shutil
import sys

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

SOURCE_DIR = Path("dataset/NasalSeg_Normalized")

SOURCE_IMAGE_DIR = SOURCE_DIR / "images"
SOURCE_LABEL_DIR = SOURCE_DIR / "labels"

TARGET_DIR = Path("nnUNet_raw/Dataset501_NasalSeg")

TARGET_IMAGE_DIR = TARGET_DIR / "imagesTr"
TARGET_LABEL_DIR = TARGET_DIR / "labelsTr"

EXPECTED_PATIENTS = 130


# ============================================================
# 2. VALIDATE SOURCE
# ============================================================

if not SOURCE_IMAGE_DIR.exists() or not SOURCE_LABEL_DIR.exists():
    sys.exit("ERROR: Normalized dataset directories not found.")

images = {
    p.name.replace("_img.nrrd", ""): p
    for p in SOURCE_IMAGE_DIR.glob("*_img.nrrd")
}

labels = {
    p.name.replace("_seg.nrrd", ""): p
    for p in SOURCE_LABEL_DIR.glob("*_seg.nrrd")
}

if len(images) != EXPECTED_PATIENTS:
    sys.exit(f"ERROR: Expected 130 CT files, found {len(images)}.")

if len(labels) != EXPECTED_PATIENTS:
    sys.exit(f"ERROR: Expected 130 masks, found {len(labels)}.")

if set(images) != set(labels):
    sys.exit("ERROR: CT and Mask patient IDs do not match.")


# ============================================================
# 3. VALIDATE TARGET DIRECTORIES
# ============================================================

if not TARGET_IMAGE_DIR.exists() or not TARGET_LABEL_DIR.exists():
    sys.exit("ERROR: nnU-Net target directories do not exist.")

existing_images = list(TARGET_IMAGE_DIR.iterdir())
existing_labels = list(TARGET_LABEL_DIR.iterdir())

if existing_images or existing_labels:
    sys.exit(
        "ERROR: Target directories are not empty. "
        "Please inspect them before proceeding."
    )


# ============================================================
# 4. COPY AND RENAME FILES
# ============================================================

for patient in sorted(images):

    source_image = images[patient]
    source_label = labels[patient]

    target_image = TARGET_IMAGE_DIR / f"{patient}_0000.nrrd"
    target_label = TARGET_LABEL_DIR / f"{patient}.nrrd"

    shutil.copy2(source_image, target_image)
    shutil.copy2(source_label, target_label)


# ============================================================
# 5. VERIFY FILE COUNTS
# ============================================================

output_images = list(TARGET_IMAGE_DIR.glob("*_0000.nrrd"))
output_labels = list(TARGET_LABEL_DIR.glob("*.nrrd"))

print("\n" + "=" * 55)
print("nnU-Net DATASET PREPARATION REPORT")
print("=" * 55)

print(f"Source CT files:       {len(images)}")
print(f"Source Mask files:     {len(labels)}")
print(f"Output imagesTr:       {len(output_images)}")
print(f"Output labelsTr:       {len(output_labels)}")

success = (
    len(output_images) == EXPECTED_PATIENTS
    and len(output_labels) == EXPECTED_PATIENTS
)

print("\nRESULT:", "PASS" if success else "REVIEW")

if not success:
    sys.exit(1)
