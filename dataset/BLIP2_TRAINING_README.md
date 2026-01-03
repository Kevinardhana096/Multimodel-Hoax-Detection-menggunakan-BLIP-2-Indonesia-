# BLIP-2 Training and Evaluation Setup

Setup lengkap untuk training dan evaluasi model BLIP-2 untuk deteksi misinformasi gambar-teks Indonesia.

## 📋 Requirements

Install dependencies yang diperlukan:

```bash
pip install torch torchvision transformers pillow scikit-learn matplotlib seaborn tqdm
```

Atau install dengan CUDA support:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers pillow scikit-learn matplotlib seaborn tqdm
```

## 📁 File Structure

```
dataset/
├── blip2_dataset/
│   ├── images/              # 100 gambar
│   ├── train.json           # 70 samples
│   ├── val.json             # 15 samples
│   └── test.json            # 15 samples
├── blip2_dataloader.py      # Dataset loader
├── train_blip2.py           # Training script
├── evaluate_blip2.py        # Evaluation script
├── inference_blip2.py       # Single prediction
├── models/                  # Model checkpoints (dibuat otomatis)
└── evaluation_results/      # Hasil evaluasi (dibuat otomatis)
```

## 🚀 Usage

### 1. Training Model

Train model BLIP-2 dengan dataset Anda:

```bash
python train_blip2.py
```

**Konfigurasi training (dapat diubah di `train_blip2.py`):**
- `model_name`: "Salesforce/blip2-opt-2.7b" (atau model BLIP-2 lainnya)
- `batch_size`: 4 (sesuaikan dengan memory GPU)
- `num_epochs`: 10
- `learning_rate`: 1e-4

**Output:**
- `models/best_model.pt` - Model dengan validation accuracy terbaik
- `models/final_model.pt` - Model setelah training selesai
- `models/training_history.json` - History loss dan accuracy

**Tips untuk training:**
- Jika out of memory, kurangi `batch_size` ke 2 atau 1
- Jika tidak punya GPU, training akan menggunakan CPU (lebih lambat)
- Untuk fine-tuning penuh, uncomment line untuk unfreeze BLIP-2 parameters

### 2. Evaluasi Model

Evaluasi model pada train/val/test set:

```bash
python evaluate_blip2.py
```

**Output di folder `evaluation_results/`:**
- `confusion_matrix_*.png` - Confusion matrix untuk setiap split
- `predictions_*.json` - Prediksi lengkap untuk setiap sample
- `errors_*.json` - Analisis kesalahan prediksi
- `training_history.png` - Plot training curves
- `evaluation_metrics.json` - Summary semua metrics

**Metrics yang dihitung:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

### 3. Inference (Single Prediction)

Prediksi untuk satu gambar dan teks:

```bash
python inference_blip2.py
```

**Atau gunakan di script Python:**

```python
from inference_blip2 import predict_single
import torch
from train_blip2 import BLIP2Classifier

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('models/best_model.pt', map_location=device)
model = BLIP2Classifier(
    model_name=checkpoint['config']['model_name'],
    num_classes=2
).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
processor = model.processor

# Predict
result = predict_single(
    model, 
    processor, 
    image_path="path/to/image.jpg",
    text="Your text here",
    device=device
)

print(f"Prediction: {result['predicted_label']}")
print(f"Confidence: {result['confidence']*100:.2f}%")
```

## 🎯 Model Architecture

**BLIP2Classifier:**
1. Pre-trained BLIP-2 (Salesforce/blip2-opt-2.7b)
   - Vision Encoder: ViT
   - Q-Former: Querying Transformer
   - Language Model: OPT-2.7B
2. Custom Classification Head:
   - Linear(hidden_size → 512)
   - ReLU + Dropout(0.3)
   - Linear(512 → 256)
   - ReLU + Dropout(0.3)
   - Linear(256 → 2)

**Training Strategy:**
- Freeze BLIP-2 parameters (transfer learning)
- Only train classification head
- Cross-Entropy Loss
- AdamW optimizer

## 📊 Expected Results

Dengan dataset 100 samples:
- Training set: 70 samples (39 Hoax, 31 Valid)
- Validation set: 15 samples (6 Hoax, 9 Valid)
- Test set: 15 samples (5 Hoax, 10 Valid)

Expected performance (may vary):
- Validation Accuracy: 70-85%
- Test Accuracy: 65-80%

**Note:** Dataset kecil, sehingga hasil bisa bervariasi. Untuk hasil lebih stabil, pertimbangkan:
- Menambah lebih banyak data
- Data augmentation
- Fine-tuning BLIP-2 parameters
- Ensemble methods

## 🔧 Troubleshooting

### Out of Memory (OOM)
```python
# Kurangi batch size di train_blip2.py
'batch_size': 2  # atau 1
```

### Slow Training (CPU)
```python
# Gunakan model yang lebih kecil
'model_name': 'Salesforce/blip2-opt-2.7b-coco'  # lebih kecil
```

### Import Error
```bash
# Install missing packages
pip install transformers accelerate
```

## 📈 Monitoring Training

Training progress akan ditampilkan dengan:
- Real-time loss dan accuracy per batch
- Summary per epoch
- Best model automatically saved
- Training history logged to JSON

## 🎓 Tips untuk Improvement

1. **Data Augmentation:**
   - Random flip, rotation, color jitter untuk gambar
   - Back-translation untuk teks

2. **Hyperparameter Tuning:**
   - Learning rate: [1e-5, 5e-5, 1e-4, 5e-4]
   - Batch size: [2, 4, 8]
   - Dropout: [0.1, 0.3, 0.5]

3. **Model Improvement:**
   - Unfreeze dan fine-tune BLIP-2 layers
   - Try different BLIP-2 variants
   - Ensemble multiple models

4. **Training Strategy:**
   - Learning rate scheduling
   - Early stopping
   - Gradient accumulation untuk larger effective batch size

## 📝 Citation

```bibtex
@article{li2023blip2,
  title={BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author={Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  journal={arXiv preprint arXiv:2301.12597},
  year={2023}
}
```

## 📧 Support

Jika ada pertanyaan atau issue, silakan buka issue di repository atau hubungi maintainer.
