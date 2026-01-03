# 📝 Google Colab Quick Reference - BLIP-2 Training

## 🚀 5-Minute Setup

### 1. Upload ke Google Drive
```
Upload folder: IDNHoaxCorpus/dataset/
Termasuk: BLIP2_Training_Colab.ipynb
```

### 2. Buka di Colab
```
Google Drive → Double-click BLIP2_Training_Colab.ipynb
```

### 3. Set GPU
```
Runtime → Change runtime type → GPU (T4) → Save
```

### 4. Update Path (Cell 1)
```python
DATASET_PATH = '/content/drive/MyDrive/IDNHoaxCorpus/dataset'  # ← EDIT INI!
```

### 5. Run All
```
Runtime → Run all (atau Ctrl+F9)
Tunggu ~30-60 menit
```

---

## ⚙️ Configuration (Cell 4)

```python
CONFIG = {
    'batch_size': 8,      # ← 4/2/1 jika OOM
    'num_epochs': 10,     # ← 15/20 untuk hasil lebih baik
    'learning_rate': 1e-4 # ← 5e-5 jika overfitting
}
```

---

## 📊 Expected Timeline

| Step | Time |
|------|------|
| Setup & Install | 2-3 min |
| Training (10 epochs) | 30-60 min |
| Evaluation | 2-3 min |
| **TOTAL** | **35-65 min** |

---

## 📈 Expected Results

```
Best Val Accuracy: 80-90%
Test Accuracy: 70-85%
Test F1-Score: 0.75-0.85
```

---

## 🎯 Output Files (Saved in Drive)

```
models/
├── best_model.pt           ← Load this for inference
├── training_history.json   ← Training metrics
└── training_history.png    ← Curves plot

evaluation_results/
├── confusion_matrix_*.png  ← Visual results
├── predictions_*.json      ← All predictions
└── evaluation_metrics.json ← Summary metrics
```

---

## 🔧 Quick Fixes

### Out of Memory?
```python
CONFIG['batch_size'] = 2  # Cell 4
```

### Training Slow?
```
Runtime → Change runtime type → GPU ← Check this!
```

### Path Error?
```python
# Cell 1 - Update path:
DATASET_PATH = '/content/drive/MyDrive/YOUR/PATH/HERE'
```

### Colab Disconnect?
```
Checkpoint auto-saved every 2 epochs in models/
Re-run notebook to continue
```

---

## 💡 Pro Tips

1. **Keep Tab Open** - Colab disconnects if idle 90+ min
2. **Check GPU Usage** - Should be 80-90% during training
3. **Monitor Progress** - Watch loss/accuracy in real-time
4. **Save Often** - Download results after training
5. **Experiment** - Try different batch_size/learning_rate

---

## 📱 Quick Commands

```python
# Check GPU
!nvidia-smi

# Check dataset
!ls -lh blip2_dataset/

# Check models
!ls -lh models/

# Monitor training in real-time
# (Progress bar auto-shows)

# Download results
# (Run Cell #10)
```

---

## ✅ Success Indicators

✓ GPU detected (Cell 3)
✓ Dataset verified (Cell 3)
✓ Training loss decreasing
✓ Validation accuracy increasing
✓ Best model saved
✓ Test accuracy > 70%

---

## 🆘 Need Help?

1. Check: `COLAB_SETUP_GUIDE.md` (detailed guide)
2. Check: `BLIP2_TRAINING_README.md` (technical docs)
3. Check: Troubleshooting section in guides

---

## 📝 Notebook Cells Overview

| Cell | Purpose | Action |
|------|---------|--------|
| 1 | Mount Drive | Edit path! |
| 2 | Install deps | Run once |
| 3 | Verify setup | Check output |
| 4 | Config | **Customize here** |
| 5 | **Training** | **Main training loop** |
| 6 | Plot curves | View results |
| 7 | Evaluate | Run on test |
| 8 | Show results | View metrics |
| 9 | Inference | Test model |
| 10 | Download | Get results |

---

**Status: ✅ Ready for Training!**

Run notebook dan tunggu hasilnya! 🎉
