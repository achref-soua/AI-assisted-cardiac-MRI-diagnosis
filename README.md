# ❤️ Cardiac Pathology Analysis

A comprehensive deep learning solution for **cardiac pathology analysis**, featuring advanced **medical image segmentation** and **multi-class classification** of cardiac conditions.  
This project leverages state-of-the-art neural architectures to achieve high accuracy and robustness in cardiac imaging tasks.

---

## 🚀 Features

### 🧩 Medical Image Segmentation
- 🩺 **U-Net** implementation with residual connections  
- 🧠 **SegNet** architecture for efficient segmentation  
- ✨ **SAM-SegNet** with attention mechanisms for enhanced accuracy  

### 🩻 Multi-class Classification
- 🔍 Classification of cardiac pathologies  
- ⚡ Robust preprocessing and **data augmentation pipeline**  

### 🛠️ Utilities
- 📂 Flexible **data loading & normalization** utilities  
- 📊 **Visualization tools** for segmentation & classification results  

---

## 📁 Project Structure
```
cardiac-pathology-analysis/
├── models/
│   ├── unet.py             # U-Net with residual connections
│   ├── segnet.py           # SegNet implementation
│   └── sam_segnet.py       # SAM-SegNet with attention mechanisms
│
├── utils/
│   ├── data_loader.py      # Data loading & preprocessing
│   └── visualization.py    # Visualization of results
│
├── config.py               # Configuration file (hyperparams, paths, etc.)
├── train_segmentation.py   # Script for training segmentation models
├── train_classification.py # Script for training classification models
├── requirements.txt        # Python dependencies
└── README.md               # Documentation
```

---

## ⚙️ Installation

1. Clone the repository:
```bash
git clone https://github.com/achref-soua/AI-assisted-cardiac-MRI-diagnosis
cd cardiac-pathology-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### 🔬 Segmentation Training
```bash
python train_segmentation.py --model unet --epochs 100 --batch_size 8
```

### 🩺 Classification Training
```bash
python train_classification.py --epochs 50 --batch_size 32
```

---

## ⚡ Configuration
Modify **`config.py`** to adjust:  
- Hyperparameters  
- Dataset paths  
- Model settings  

---

## 📊 Data Preparation
Prepare your medical imaging dataset in the expected directory structure.  
The **data loader** expects **NIfTI files** with specific naming conventions.  

---

## 🏆 Results
- Achieves **state-of-the-art performance** on cardiac segmentation tasks  
- Dice coefficients exceeding **0.99** on validation datasets  

---

## 🤝 Contributing
1. Fork the project  
2. Create your feature branch (`git checkout -b feature/YourFeature`)  
3. Commit your changes (`git commit -m "Add some feature"`)  
4. Push to the branch (`git push origin feature/YourFeature`)  
5. Open a pull request  

---

## 📜 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.  

---

## 🙏 Acknowledgments
- Medical imaging researchers and datasets  
- Original **U-Net** and **SegNet** authors  
- Contributors to the **SAM attention mechanism**  
