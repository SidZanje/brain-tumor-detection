# 🧠 Brain Tumor Detection using Deep Learning + Grad-CAM

## 🚀 Overview

This project builds an **AI-powered brain tumor classification system** using deep learning and medical image analysis. It classifies MRI images into:

* Glioma Tumor
* Meningioma Tumor
* Pituitary Tumor
* No Tumor

Additionally, it integrates **Grad-CAM (Explainable AI)** to visually highlight **which regions of the MRI influenced the prediction**, making the model more interpretable.

---

## 🎯 Key Features

✔ Multi-model comparison (ResNet50, DenseNet121, EfficientNet, etc.)
✔ Transfer Learning using pretrained CNNs
✔ Class imbalance handling using weighted loss
✔ Grad-CAM visualization for explainability
✔ Streamlit web app for real-time predictions
✔ Automatic model selection (best performing model saved)

---

## 🧠 Model Performance

### 🏆 Model Leaderboard

| Rank | Model             | Test Accuracy |
| ---- | ----------------- | ------------- |
| 🥇 1 | ResNet50          | **95.88%**    |
| 2    | DenseNet121       | 92.73%        |
| 3    | ResNet18          | 92.69%        |
| 4    | EfficientNet-B0   | 89.21%        |
| 5    | MobileNetV3-Small | 83.47%        |

👉 Best Model: **ResNet50**

---

## 📊 Final Evaluation

* **Test Accuracy:** 95.88%
* **Macro Avg F1-score:** ~0.9588
* **Weighted Avg F1-score:** ~0.9588

Model demonstrates strong and balanced performance across all classes.

---

## 🏗️ Project Architecture

```text
MRI Image
   ↓
Preprocessing (Resize + Normalize)
   ↓
Deep Learning Model (ResNet50)
   ↓
Prediction (Tumor Type)
   ↓
Grad-CAM Visualization
```

---

## ⚙️ Tech Stack

* Python
* PyTorch
* Streamlit
* OpenCV
* NumPy
* PIL

---

## 🧪 Training Pipeline

From your training script: 

### 🔹 Steps:

1. Load dataset (MRI images)
2. Apply data augmentation
3. Perform stratified train-test split
4. Handle class imbalance using class weights
5. Train multiple models:

   * ResNet50
   * ResNet18
   * EfficientNet-B0
   * MobileNetV3
   * DenseNet121
6. Compare performance
7. Select best model
8. Save model (`brain_tumor_model.pth`)

---

## 🧠 Model Strategy

* Transfer Learning (pretrained ImageNet weights)
* Freeze backbone layers
* Fine-tune last layers
* Custom classifier head
* Adam optimizer + LR scheduler

---

## 🔍 Grad-CAM (Explainable AI)

Grad-CAM highlights **important regions in MRI scans**:

### 📌 Concept:

$$
CAM = \sum_k w_k \cdot A^k
$$

Where:

* (A^k) = feature maps
* (w_k) = importance weights from gradients

---

## 💻 Streamlit App

Your app allows:

✔ Upload MRI image
✔ Get prediction + confidence
✔ Visualize Grad-CAM heatmap

---

## ▶️ How to Run Locally

### 1️⃣ Clone Repository

```bash
git clone https://github.com/SidZanje/brain-tumor-detection.git
cd brain-tumor-detection
```

---

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 3️⃣ Run App

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
brain-tumor-detection/
│
├── app.py                     # Streamlit app
├── train.py                  # Training script
├── brain_tumor_model.pth     # Saved model
├── requirements.txt
├── README.md
└── assets/                   # Images/screenshots
```

---

## 📷 Sample Output

### 🔹 Prediction

* Tumor Type: Pituitary
* Confidence: 98%

### 🔹 Grad-CAM

Shows highlighted tumor region in MRI.

(Add screenshots here for best impact)

---

## ⚠️ Important Notes

* Dataset is not included due to size constraints
* Ensure model file (`.pth`) is in correct directory
* Preprocessing must match training

---

## 🚀 Future Improvements

* Deploy on cloud (AWS / Hugging Face Spaces)
* Add segmentation model (UNet)
* Improve dataset size and diversity
* Add real-time hospital integration

---

## 👨‍💻 Author

**Siddhika Zanje**
B.Tech IT | Data Science Enthusiast

---

## ⭐ If you like this project

Give it a ⭐ on GitHub — it helps!

---
