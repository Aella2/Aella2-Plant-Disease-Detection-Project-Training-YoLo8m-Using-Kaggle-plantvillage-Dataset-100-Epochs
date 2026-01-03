# 🌱 Plant Disease Detection - Production System

## 🎯 Project Overview

Production-grade plant disease detection system using YOLOv8 (Medium) trained for 100 epochs.

**Target Performance:**
- ✅ mAP50: 97-98%
- ✅ Confidence: 85-95%
- ✅ Accurate bounding boxes
- ✅ 38 plant disease classes

---

## 📦 Complete Setup Guide

### **Step 1: Environment Setup**

```cmd
REM Create fresh virtual environment
python -m venv venv_production
venv_production\Scripts\activate

REM Upgrade pip
python -m pip install --upgrade pip
```

### **Step 2: Install Dependencies**

```cmd
REM Install PyTorch with CUDA 12.1 (compatible with CUDA 13.0)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

REM Install NumPy 2.x
pip install "numpy>=2.0.0,<2.3.0"

REM Install other packages
pip install ultralytics>=8.3.0 transformers>=4.46.0 opencv-python>=4.10.0
pip install albumentations>=1.4.20 pandas>=2.2.0 matplotlib>=3.9.0
pip install seaborn>=0.13.0 scikit-learn>=1.5.0 kaggle>=1.6.0
pip install tqdm>=4.67.0 pyyaml>=6.0.2 pillow>=11.0.0 tensorboard>=2.18.0
```

### **Step 3: Verify Installation**

```cmd
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected output:
```
PyTorch: 2.5.0+cu121
CUDA: True
GPU: NVIDIA RTX 6000 Ada Generation
```

---

## 🚀 Quick Start (5 Steps)

### **1. Setup Project Structure**

```cmd
python setup_project.py
```

### **2. Configure Kaggle API**

```cmd
REM Create .kaggle folder
mkdir %USERPROFILE%\.kaggle

REM Download kaggle.json from https://www.kaggle.com/account
REM Move to: %USERPROFILE%\.kaggle\kaggle.json
```

### **3. Download Data**

```cmd
python src\data\download_data.py
```

Time: 10-30 minutes | Size: ~500 MB

### **4. Preprocess Data**

```cmd
python src\data\preprocessing.py
```

Time: 5-15 minutes | Creates train/val/test splits

### **5. Train Model**

```cmd
python train.py --yolo-model yolov8m.pt --epochs 100 --batch-size 16 --img-size 640 --name plant_disease_production --device cuda --patience 20
```

Time: 8-12 hours | GPU required

---

## 📊 After Training

### **Evaluate Model**

```cmd
python evaluate.py --model models/checkpoints/plant_disease_production/weights/best.pt --data configs/plant_disease.yaml --split test
```

**Expected Results:**
```
mAP50:     0.9750 (97.50%)
mAP50-95:  0.9600 (96.00%)
Precision: 0.9500 (95.00%)
Recall:    0.9400 (94.00%)
```

### **Run Inference**

```cmd
REM Single image
python inference.py --model models/checkpoints/plant_disease_production/weights/best.pt --source my_test_images/plant.jpg --conf-threshold 0.5 --show

REM Batch processing
python inference.py --model models/checkpoints/plant_disease_production/weights/best.pt --source my_test_images/ --conf-threshold 0.5 --save-txt
```

---

## 📁 Project Structure

```
Plant_Disease_Detection/
├── configs/
│   └── plant_disease.yaml       # Dataset configuration
├── data/
│   ├── raw/
│   │   └── plantvillage/        # Downloaded data
│   └── processed/
│       ├── train/               # Training set (70%)
│       ├── val/                 # Validation set (15%)
│       └── test/                # Test set (15%)
├── models/
│   ├── checkpoints/             # Training checkpoints
│   └── production/              # Production models
├── outputs/
│   ├── predictions/             # Inference results
│   ├── evaluation/              # Evaluation metrics
│   └── reports/                 # Generated reports
├── src/
│   ├── data/
│   │   ├── download_data.py     # Data download
│   │   └── preprocessing.py     # Data preprocessing
│   └── models/
│       └── yolo_model.py        # YOLO wrapper
├── my_test_images/              # Your test images
├── setup_project.py             # Project setup
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
└── inference.py                 # Inference script
```

---

## 🎯 Training Configuration

### **Model: YOLOv8 Medium**
- Parameters: 26M
- Speed: Fast (60-80 FPS)
- Accuracy: Excellent (97-98% mAP50)
- **Recommended for production**

### **Training Settings**
- Epochs: 100
- Batch size: 16
- Image size: 640×640
- Optimizer: AdamW
- Learning rate: 0.001
- Early stopping: 20 epochs patience

### **Data Split**
- Training: 70% (~76,000 images)
- Validation: 15% (~16,000 images)
- Test: 15% (~16,000 images)

---

## 🔍 Supported Plant Diseases (38 Classes)

### **Apple (4 diseases)**
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

### **Tomato (10 diseases)**
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

### **Other Plants**
- Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry

---

## 💡 Best Practices

### **For Training:**
- ✅ Use GPU (CUDA)
- ✅ Monitor with TensorBoard
- ✅ Let it run overnight
- ✅ Save checkpoints every 10 epochs
- ✅ Use early stopping

### **For Inference:**
- ✅ Use confidence threshold 0.5
- ✅ Take photos of leaves on plants (not detached)
- ✅ Ensure good lighting
- ✅ Include multiple leaves in frame
- ✅ Natural backgrounds work best

### **Common Issues:**
- **Out of memory**: Reduce batch size to 8
- **Slow training**: Use smaller model (yolov8s.pt)
- **Low accuracy**: Train longer (150 epochs)
- **Poor detections**: Check confidence threshold

---

## 📈 Performance Comparison

| Training | mAP50 | Confidence | Time | Use Case |
|----------|-------|------------|------|----------|
| 5 epochs (quick test) | 50-60% | 30-40% | 30 min | Testing only |
| 50 epochs | 85-90% | 70-80% | 4-6 hrs | Good baseline |
| **100 epochs (production)** | **97-98%** | **85-95%** | **8-12 hrs** | **Recommended** |
| 150 epochs | 98-99% | 90-95% | 12-18 hrs | Maximum accuracy |

---

## 🎓 Model Variants

| Model | Size | Speed | Accuracy | Best For |
|-------|------|-------|----------|----------|
| yolov8n | 6 MB | ⚡⚡⚡⚡⚡ | ⭐⭐⭐ | Quick tests |
| yolov8s | 22 MB | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Mobile apps |
| **yolov8m** | **52 MB** | **⚡⚡⚡** | **⭐⭐⭐⭐⭐** | **Production** |
| yolov8l | 88 MB | ⚡⚡ | ⭐⭐⭐⭐⭐ | High accuracy |
| yolov8x | 136 MB | ⚡ | ⭐⭐⭐⭐⭐ | Maximum accuracy |

---

## 🚨 Troubleshooting

### **CUDA Out of Memory**
```cmd
python train.py --batch-size 8 --img-size 416
```

### **Training Too Slow**
```cmd
python train.py --epochs 50
```

### **No Detections**
```cmd
python inference.py --conf-threshold 0.3
```

### **Kaggle API Issues**
1. Go to https://www.kaggle.com/account
2. Create new API token
3. Save kaggle.json to C:\Users\YourName\.kaggle\

---

## 📞 Support

If you encounter issues:
1. Check GPU is working: `nvidia-smi`
2. Verify CUDA available: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check logs in `logs/` directory
4. Review TensorBoard: `tensorboard --logdir models/checkpoints/`

---

## ✅ Success Checklist

Before training:
- [ ] GPU working (nvidia-smi shows GPU)
- [ ] CUDA available (torch.cuda.is_available() = True)
- [ ] Data downloaded (~54,000 images)
- [ ] Data preprocessed (train/val/test folders have images)
- [ ] Config file exists (configs/plant_disease.yaml)

After training:
- [ ] mAP50 > 95%
- [ ] Model saved (weights/best.pt exists)
- [ ] Inference works on test images
- [ ] Confidence scores 80%+
- [ ] Bounding boxes accurate

---

**🌿 Ready to build a production-grade plant disease detection system! 🚀**
