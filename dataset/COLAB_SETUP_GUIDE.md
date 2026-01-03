# 🚀 Google Colab Setup Guide - BLIP-2 Training

Panduan lengkap untuk training model BLIP-2 di Google Colab.

## 📋 Prerequisites

✅ **Dataset sudah diupload ke Google Drive** (folder `IDNHoaxCorpus/dataset`)
✅ **Akun Google** (untuk Google Colab dan Drive)
✅ **GPU Runtime** (T4 atau lebih tinggi - gratis di Colab)

---

## 🎯 Quick Start (5 Langkah)

### **Langkah 1: Upload Folder ke Google Drive**

1. Buka Google Drive: https://drive.google.com
2. Upload seluruh folder `IDNHoaxCorpus/dataset` ke Google Drive
3. Pastikan struktur folder seperti ini:

```
MyDrive/
└── IDNHoaxCorpus/
    └── dataset/
        ├── blip2_dataset/
        │   ├── images/ (100 gambar)
        │   ├── train.json
        │   ├── val.json
        │   └── test.json
        ├── train_blip2.py
        ├── evaluate_blip2.py
        ├── blip2_dataloader.py
        └── BLIP2_Training_Colab.ipynb  ← Upload file ini!
```

**Catatan Path:**
- Jika folder Anda di lokasi lain, catat path lengkapnya
- Contoh: `/content/drive/MyDrive/path/to/your/dataset`

---

### **Langkah 2: Buka Notebook di Google Colab**

**Opsi A - Dari Google Drive:**
1. Buka Google Drive
2. Navigate ke folder `IDNHoaxCorpus/dataset`
3. Double-click file `BLIP2_Training_Colab.ipynb`
4. Akan terbuka di Google Colab

**Opsi B - Upload Manual:**
1. Buka https://colab.research.google.com
2. File > Upload notebook
3. Pilih `BLIP2_Training_Colab.ipynb`

---

### **Langkah 3: Set GPU Runtime**

1. Di Colab, klik **Runtime** > **Change runtime type**
2. **Hardware accelerator:** Pilih **GPU** (T4)
3. Klik **Save**

![GPU Selection](https://i.imgur.com/example.png)

**Mengapa GPU Penting?**
- Training dengan CPU: ~2-3 jam per epoch ⏰
- Training dengan GPU (T4): ~5-10 menit per epoch ⚡

---

### **Langkah 4: Update Path di Notebook**

Jalankan cell pertama dan **SESUAIKAN PATH** jika perlu:

```python
# Cell 1: Mount Google Drive
DATASET_PATH = '/content/drive/MyDrive/IDNHoaxCorpus/dataset'  # ← SESUAIKAN INI!
```

**Path Anda berbeda?** Update sesuai lokasi folder Anda:
- `/content/drive/MyDrive/dataset`
- `/content/drive/MyDrive/research/IDNHoaxCorpus/dataset`
- `/content/drive/MyDrive/path/to/your/folder`

---

### **Langkah 5: Run All Cells**

1. Klik **Runtime** > **Run all**
2. Atau run cell satu per satu dengan `Shift + Enter`

Notebook akan otomatis:
- ✅ Mount Google Drive
- ✅ Install dependencies
- ✅ Verify dataset
- ✅ Train model (10 epochs, ~30-60 menit)
- ✅ Evaluate model
- ✅ Generate visualizations
- ✅ Save results

---

## 📊 Notebook Structure

Notebook dibagi menjadi 10 section:

| Section | Deskripsi | Estimasi Waktu |
|---------|-----------|----------------|
| 1️⃣ Setup | Mount Drive & change directory | ~30 detik |
| 2️⃣ Dependencies | Install packages | ~2 menit |
| 3️⃣ Verify | Check GPU & dataset | ~10 detik |
| 4️⃣ Config | Training configuration | Instant |
| 5️⃣ **Training** | Train model (10 epochs) | **30-60 menit** |
| 6️⃣ Visualize | Plot training curves | ~5 detik |
| 7️⃣ Evaluate | Run evaluation | ~2 menit |
| 8️⃣ Results | Show metrics & confusion matrix | ~5 detik |
| 9️⃣ Inference | Test single prediction | ~10 detik |
| 🔟 Download | Zip and download results | ~10 detik |

**Total Time:** ~35-65 menit

---

## ⚙️ Configuration Options

Edit di Cell #4 jika ingin customize:

```python
CONFIG = {
    'model_name': 'Salesforce/blip2-opt-2.7b',  # Model size
    'batch_size': 8,        # ← Adjust based on GPU memory
    'num_epochs': 10,       # ← More epochs = better (but slower)
    'learning_rate': 1e-4,  # ← Learning rate
    'save_every': 2,        # Save checkpoint every N epochs
}
```

**Rekomendasi berdasarkan GPU:**

| GPU | Memory | Model | Batch Size | Expected Time/Epoch |
|-----|--------|-------|------------|---------------------|
| T4 (Colab Free) | 15 GB | **flan-t5-xl** ⭐ | 4 | ~4-6 menit |
| V100 (Colab Pro) | 16 GB | flan-t5-xl | 8 | ~2-3 menit |
| A100 (Colab Pro+) | 40 GB | opt-2.7b | 8-16 | ~2-3 menit |
| CPU (Not recommended) | - | flan-t5-xl | 1-2 | ~2-3 jam ⚠️ |

**Jika Out of Memory:**
- Kurangi `batch_size` ke 4, 2, atau 1
- Gunakan model lebih kecil: `Salesforce/blip2-opt-2.7b-coco`

---

## 📈 Expected Results

Dengan dataset 100 samples:

### Training Performance
```
Epoch 1/10: Train Acc: 65.71% | Val Acc: 73.33%
Epoch 2/10: Train Acc: 71.43% | Val Acc: 80.00%
Epoch 3/10: Train Acc: 77.14% | Val Acc: 80.00%
...
Epoch 10/10: Train Acc: 85.71% | Val Acc: 86.67%

Best validation accuracy: 86.67%
```

### Test Set Performance
```
TEST Results:
  Accuracy:  75.00%
  Precision: 0.7692
  Recall:    0.8000
  F1-Score:  0.7843
```

**Note:** Hasil bisa bervariasi karena dataset kecil dan random initialization.

---

## 📁 Output Files

Semua file disimpan di Google Drive (`dataset/` folder):

### Models (folder `models/`)
```
models/
├── best_model.pt              # Best model (highest val acc)
├── final_model.pt             # Model setelah epoch terakhir
├── checkpoint_epoch_2.pt      # Checkpoint epoch 2
├── checkpoint_epoch_4.pt      # Checkpoint epoch 4
├── ...
├── training_history.json      # Loss & accuracy history
└── training_history.png       # Training curves plot
```

### Evaluation Results (folder `evaluation_results/`)
```
evaluation_results/
├── confusion_matrix_train.png
├── confusion_matrix_val.png
├── confusion_matrix_test.png
├── predictions_train.json     # All predictions
├── predictions_val.json
├── predictions_test.json
├── errors_train.json          # Misclassified samples
├── errors_val.json
├── errors_test.json
└── evaluation_metrics.json    # Summary metrics
```

---

## 💡 Tips & Tricks

### 1. **Keep Colab Alive**
Colab bisa disconnect setelah ~90 menit idle:
- Tetap buka tab Colab selama training
- Atau gunakan extension: [Colab Keep-Alive](https://chrome.google.com/webstore/detail/colab-keepalive)

### 2. **Monitor Training**
Selama training, perhatikan:
- Loss: Harus turun (train & val)
- Accuracy: Harus naik (train & val)
- Overfit: Jika train acc >> val acc

### 3. **Save Intermediate Results**
Checkpoint otomatis disave setiap 2 epoch. Jika disconnect:
1. Re-run training script
2. Load dari checkpoint terakhir (need to modify code)

### 4. **Optimize Batch Size**
Cek GPU usage di cell training:
```python
# Di akhir cell training, tambahkan:
!nvidia-smi
```
- GPU usage ~80-90%: Optimal
- GPU usage <50%: Bisa increase batch size
- Out of memory: Decrease batch size

### 5. **Experiment with Hyperparameters**
Coba variasi untuk hasil lebih baik:
- Learning rate: [1e-5, 5e-5, 1e-4, 5e-4]
- Batch size: [4, 8, 16]
- Epochs: [10, 15, 20]

---

## 🔧 Troubleshooting

### ❌ Error: "Path not found"
**Solusi:**
1. Check path di Cell #1
2. Pastikan folder sudah diupload ke Drive
3. Mount Drive ulang (run cell pertama lagi)

### ❌ Error: "No module named 'transformers'"
**Solusi:**
1. Run Cell #2 (Install Dependencies)
2. Restart runtime: Runtime > Restart runtime

### ❌ Error: "Out of Memory"
**Solusi:**
```python
# Di Cell #4, edit:
CONFIG['batch_size'] = 2  # Kurangi dari 8 ke 2
```

### ❌ Error: "CUDA out of memory"
**Solusi:**
1. Runtime > Factory reset runtime
2. Kurangi batch_size ke 1
3. Atau gunakan model lebih kecil

### ❌ Disconnected during training
**Solusi:**
1. Check `models/` folder untuk checkpoint terakhir
2. Re-run notebook (akan resume jika sudah ada checkpoint)
3. Atau gunakan Colab Pro untuk session lebih lama

### ⚠️ Training sangat lambat
**Check:**
1. Apakah GPU aktif? (Cell #3)
2. Runtime > Change runtime type > GPU
3. Restart runtime dan run ulang

---

## 📊 Monitoring Training Progress

### Real-time Progress Bar
```
Epoch 5/10: 100%|████████| 18/18 [02:34<00:00, loss=0.4521, acc=78.57%]

📊 Epoch 5 Results:
  Train Loss: 0.4521 | Train Acc: 78.57%
  Val Loss: 0.3982 | Val Acc: 80.00%
  ✅ Best model saved! (Val Acc: 80.00%)
```

### Training Curves
Setelah training, check plot di Cell #6:
- Loss curves: Train vs Val
- Accuracy curves: Train vs Val

**Good signs:**
- Both losses decreasing
- Both accuracies increasing
- Val acc close to train acc

**Warning signs:**
- Val loss increasing (overfitting)
- Large gap train vs val (overfitting)
- Both losses plateauing (need more epochs atau tuning)

---

## 🎯 After Training

### 1. Download Results to Local
```python
# Cell #10: Download
# Or manually download dari Google Drive:
# - models/best_model.pt
# - evaluation_results/
```

### 2. Analyze Results
```python
# Check error cases di:
evaluation_results/errors_test.json

# Lihat samples yang salah prediksi
# Improve dengan:
# - Add more similar data
# - Data augmentation
# - Fine-tune hyperparameters
```

### 3. Use Model for Inference
```python
# Load model:
checkpoint = torch.load('models/best_model.pt')
model = BLIP2Classifier(...)
model.load_state_dict(checkpoint['model_state_dict'])

# Predict:
result = predict_single(model, processor, image_path, text, device)
```

---

## 🚀 Next Steps

1. ✅ **Training completed** - Model saved ✓
2. ✅ **Results analyzed** - Check metrics & errors ✓
3. ⬜ **Improve model** - More data, augmentation, tuning
4. ⬜ **Deploy model** - API, web app, mobile app
5. ⬜ **Scale up** - Train on larger dataset (1000+ samples)

---

## 📚 Resources

- **Notebook:** `BLIP2_Training_Colab.ipynb`
- **Documentation:** `SETUP_GUIDE.md`, `BLIP2_TRAINING_README.md`
- **BLIP-2 Paper:** https://arxiv.org/abs/2301.12597
- **Hugging Face BLIP-2:** https://huggingface.co/Salesforce/blip2-opt-2.7b
- **Google Colab Docs:** https://colab.research.google.com/notebooks/

---

## ✅ Checklist

Sebelum start training:

- [ ] Dataset uploaded to Google Drive
- [ ] Notebook uploaded to Google Drive
- [ ] Opened notebook di Google Colab
- [ ] GPU runtime selected (T4)
- [ ] Path updated di Cell #1
- [ ] Ready to run! 🚀

---

**Happy Training! 🎉**

Jika ada error atau pertanyaan, check dokumentasi atau troubleshooting section di atas.
