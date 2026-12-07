from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk

images_dir = Path("dataset/NasalSeg/images")
labels_dir = Path("dataset/NasalSeg/labels")
report_dir = Path("reports")
report_dir.mkdir(exist_ok=True)

image_files = sorted(images_dir.glob("*_img.nrrd"))

results = []

for index, image_path in enumerate(image_files, start=1):
    patient_id = image_path.stem.replace("_img", "")
    label_path = labels_dir / f"{patient_id}_seg.nrrd"

    print(f"[{index}/{len(image_files)}] Checking {patient_id}...")

    try:
        image = sitk.ReadImage(str(image_path))
        label = sitk.ReadImage(str(label_path))

        image_size = image.GetSize()
        label_size = label.GetSize()

        image_spacing = image.GetSpacing()
        label_spacing = label.GetSpacing()

        image_origin = image.GetOrigin()
        label_origin = label.GetOrigin()

        image_direction = image.GetDirection()
        label_direction = label.GetDirection()

        geometry_match = (
            image_size == label_size
            and np.allclose(image_spacing, label_spacing, atol=1e-5)
            and np.allclose(image_origin, label_origin, atol=1e-5)
            and np.allclose(image_direction, label_direction, atol=1e-5)
        )

        image_array = sitk.GetArrayViewFromImage(image)
        label_array = sitk.GetArrayViewFromImage(label)

        unique_labels = np.unique(label_array)

        results.append({
            "patient_id": patient_id,
            "image_size": str(image_size),
            "label_size": str(label_size),
            "image_spacing": str(image_spacing),
            "label_spacing": str(label_spacing),
            "image_origin": str(image_origin),
            "label_origin": str(label_origin),
            "image_direction": str(image_direction),
            "label_direction": str(label_direction),
            "image_dimension": image.GetDimension(),
            "label_dimension": label.GetDimension(),
            "image_pixel_type": image.GetPixelIDTypeAsString(),
            "label_pixel_type": label.GetPixelIDTypeAsString(),
            "image_min": float(np.min(image_array)),
            "image_max": float(np.max(image_array)),
            "label_values": str(unique_labels.tolist()),
            "geometry_match": geometry_match,
            "image_label_size_match": image_size == label_size,
        })

    except Exception as error:
        results.append({
            "patient_id": patient_id,
            "error": str(error),
            "geometry_match": False,
        })
        print(f"ERROR: {patient_id}: {error}")

df = pd.DataFrame(results)

output_path = report_dir / "nrrd_metadata_report.csv"
df.to_csv(output_path, index=False)

print("\n========== DATASET INSPECTION SUMMARY ==========")
print("Total CT files:", len(image_files))
print("Successfully inspected:", len(df))
print("Geometry matched:", df["geometry_match"].eq(True).sum())
print("Geometry mismatched:", df["geometry_match"].ne(True).sum())

print("\nLabel values found:")
if "label_values" in df.columns:
    print(df["label_values"].value_counts().to_string())

print("\nReport saved to:", output_path)
print("================================================")
