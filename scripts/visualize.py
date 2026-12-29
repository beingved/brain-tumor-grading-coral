import nibabel as nib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

file_path = "archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/BraTS20_Training_001/BraTS20_Training_001_flair.nii"

img = nib.load(file_path)
data = img.get_fdata()

print("Shape:", data.shape)

# Take middle slice
slice_index = data.shape[2] // 2
slice_img = data[:, :, slice_index]

plt.figure()
plt.imshow(slice_img, cmap="gray")
plt.title(f"Slice {slice_index}")
plt.axis("off")
plt.show()

print("Visualization complete")

