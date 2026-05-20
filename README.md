# -23-AI-90-CV_CCP
# 🌿 Plant Disease Classification
### Using CNN From Scratch & Transfer Learning (MobileNetV2)

> **Course:** Computer Vision & CNN  
> **Department:** Artificial Intelligence  

| Roll Number | Name |
|-------------|------|
| 23-AI-14 | Asad Ahmed |
| 23-AI-52 | Muhammad Daniyal |
| 23-AI-68 | Hassan Hussain |
| 23-AI-90 | Azfer Iqbal |

---

## 📋 Project Overview

This project classifies plant leaf diseases using deep learning on the **PlantVillage dataset** (38 disease classes, ~54,305 images). Three model approaches are trained and compared:

1. **CNN From Scratch** — 3 Conv blocks + BatchNorm + Dropout
2. **Pretrained MobileNetV2** — Frozen ImageNet backbone + custom head
3. **Fine-Tuned MobileNetV2** — Full backbone unfrozen at low learning rate

Classical computer vision filters (Sobel X/Y, Laplacian) are also applied for exploratory feature visualization.

---

## 🗂️ Project Structure

```
CV_CCP/
│
├── CV_CCP__1_.ipynb          # Main notebook (all code)
├── README.md                 # This file
└── sample_imgs/              # (Optional) Custom test images for inference
    ├── leaf1.jpg
    ├── leaf2.png
    └── ...
```

---

## ⚙️ Requirements

### Python Version
```
Python 3.8 or higher (3.10+ recommended)
```

### Required Libraries

Install all dependencies using the following commands:

```bash
# Core deep learning & computer vision
pip install tensorflow>=2.10.0
pip install opencv-python
pip install numpy

# Dataset download
pip install kagglehub

# Visualization
pip install matplotlib
pip install seaborn

# Evaluation metrics
pip install scikit-learn
```

Or install everything at once:

```bash
pip install tensorflow>=2.10.0 opencv-python numpy kagglehub matplotlib seaborn scikit-learn
```

### For Google Colab / Kaggle (GPU recommended)

TensorFlow and most libraries come pre-installed. Only run:

```bash
pip install kagglehub
```

---

## 🔑 Kaggle API Setup (Required for Dataset Download)

The notebook downloads the PlantVillage dataset automatically via `kagglehub`. You need a Kaggle account and API key.

**Step 1:** Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings) → scroll to **API** → click **Create New Token**. This downloads `kaggle.json`.

**Step 2:** Place the `kaggle.json` file in the correct location:

```bash
# Linux / macOS / Colab
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

```powershell
# Windows
mkdir %USERPROFILE%\.kaggle
copy kaggle.json %USERPROFILE%\.kaggle\
```

**Step 3 (Colab only):** Upload `kaggle.json` at the start of the session:

```python
from google.colab import files
files.upload()   # select your kaggle.json

import os
os.makedirs("/root/.kaggle", exist_ok=True)
os.rename("kaggle.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 0o600)
```

---

## 🚀 How to Run the Notebook

### Option 1 — Google Colab (Recommended)

1. Upload `CV_CCP__1_.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU**: `Runtime → Change runtime type → T4 GPU`
3. Run the Kaggle API setup cell (see above)
4. Click `Runtime → Run all` or run cells sequentially top to bottom

### Option 2 — Kaggle Notebooks

1. Go to [https://www.kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**
2. Upload `CV_CCP__1_.ipynb` → **Import Notebook**
3. Enable GPU: `Settings (⚙️) → Accelerator → GPU P100`
4. The Kaggle API key is not needed — `kagglehub` works natively on Kaggle
5. Click **Run All**

### Option 3 — Local Machine (Jupyter)

```bash
# 1. Clone or download the project folder
cd CV_CCP

# 2. Install dependencies
pip install tensorflow>=2.10.0 opencv-python numpy kagglehub matplotlib seaborn scikit-learn jupyter

# 3. Set up Kaggle API key (see section above)

# 4. Launch Jupyter
jupyter notebook CV_CCP__1_.ipynb
```

Then run all cells in order: `Kernel → Restart & Run All`

---

## 🔢 Cell-by-Cell Breakdown

| Cell | Description |
|------|-------------|
| **1** | Import all libraries (TF, OpenCV, NumPy, etc.) |
| **2** | Download PlantVillage dataset via `kagglehub` |
| **3** | Define `preprocess_image()` — resize, BGR→RGB, normalize |
| **4** | Define `apply_filters()` — Sobel X/Y + Laplacian kernels |
| **5** | Visualize filter results on 5 sample classes |
| **6** | Build TF Dataset pipeline with augmentation + prefetch |
| **7** | Build & train **CNN from scratch** (10 epochs) |
| **8** | Build & train **Pretrained MobileNetV2** (10 epochs) |
| **9** | **Fine-tune** MobileNetV2 with ReduceLROnPlateau (5 epochs) |
| **10** | Print model comparison — accuracy + training time |
| **11** | Generate & plot **Confusion Matrix** |
| **12** | Visualize **Feature Maps** from first conv layer |
| **13** | Plot accuracy/loss curves + bar charts for all models |
| **14** | Run inference on custom images in `sample_imgs/` |

---

## 🖼️ Custom Image Inference

To test the trained model on your own leaf images:

1. Create a folder named `sample_imgs` in `/content/` (Colab) or your working directory
2. Add `.jpg`, `.jpeg`, `.png`, or `.jfif` images of plant leaves
3. Run the last cell — it will display each image with its predicted disease class and confidence score

```
Expected output per image:
  Tomato___Early_blight (0.94)
  Potato___Late_blight (0.87)
  ...
```

---

## 📊 Expected Results (Approximate)

| Model | Val Accuracy | Training Time |
|-------|-------------|---------------|
| CNN From Scratch | ~72–80% | Moderate |
| MobileNetV2 (frozen) | ~88–93% | Fast |
| MobileNetV2 (fine-tuned) | ~91–96% | Longest |

> Results vary depending on GPU, Kaggle/Colab session, and dataset version downloaded.

---

## ⚠️ Common Issues & Fixes

**Issue:** `ModuleNotFoundError: No module named 'kagglehub'`  
**Fix:** `pip install kagglehub`

---

**Issue:** Low accuracy on MobileNetV2 (near-random predictions)  
**Fix:** Make sure `preprocess_input()` from `tensorflow.keras.applications.mobilenet_v2` is applied to the dataset **before** training. Standard `/255` normalization alone is incorrect for MobileNetV2.

---

**Issue:** `ValueError: Input 0 of layer is incompatible` on feature map cell  
**Fix:** The activation model uses `cnn_model.layers[0].input` explicitly — do not modify this line.

---

**Issue:** Dataset path not found (`DATASET_PATH = None`)  
**Fix:** The notebook uses `os.walk()` to search recursively for the `PlantVillage` subfolder. If it still fails, print `path` after `kagglehub.dataset_download()` and manually set `DATASET_PATH` to the correct folder.

---

**Issue:** Out of memory (OOM) error during training  
**Fix:** Reduce `BATCH_SIZE` from `32` to `16` in Cell 6, or use a Colab/Kaggle GPU session instead of CPU.

---

## 📦 Full Dependency List

```
tensorflow>=2.10.0
opencv-python
numpy
kagglehub
matplotlib
seaborn
scikit-learn
jupyter          # only needed for local runs
```

---

## 📄 License

This project is submitted as academic coursework for the Artificial Intelligence Department. Dataset credit: [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease).
