# 🔄 Handle Runtime Disconnect - Google Colab

Panduan lengkap untuk mengatasi masalah runtime disconnect saat training BLIP-2 di Google Colab.

---

## ⚠️ Masalah: Runtime Disconnect

**Gejala:**
- Training berjalan lancar, tiba-tiba runtime disconnect
- Pesan: "Runtime disconnected" atau "Session crashed"
- Training harus dimulai dari awal

**Penyebab:**
1. **Idle timeout** (~90 menit tanpa interaksi)
2. **Session timeout** (12 jam max untuk free, 24 jam untuk Pro)
3. **Out of memory** (OOM)
4. **Network issue**
5. **Browser/tab tidak aktif**

---

## ✅ Solusi yang Sudah Diterapkan di Notebook

### 1. **Auto-Checkpoint System** ✓

Notebook sudah dilengkapi dengan auto-save checkpoint **setiap epoch**:

```python
# Checkpoint otomatis tersimpan:
models/checkpoint_epoch_1.pt
models/checkpoint_epoch_2.pt
models/checkpoint_epoch_3.pt
...
```

**Keuntungan:**
- ✅ Training bisa dilanjutkan dari epoch terakhir
- ✅ Tidak perlu mulai dari awal
- ✅ History preserved (loss & accuracy)
- ✅ Hanya simpan 3 checkpoint terakhir (hemat space)

### 2. **Auto-Resume Training** ✓

Cell training (Cell 10) sudah dilengkapi fitur resume otomatis:

```
🔄 Found existing checkpoint: checkpoint_epoch_5.pt
Resume from this checkpoint? (y/n): y
✅ Will resume from epoch 6
```

**Cara menggunakan:**
1. Runtime disconnect
2. Reconnect runtime
3. Re-run Cell 1-4 (setup & config)
4. Re-run Cell 10 (training)
5. Pilih 'y' untuk resume
6. Training dilanjutkan!

### 3. **Keep-Alive Script** ✓

Cell baru (setelah Cell 8) untuk mencegah idle disconnect:

```javascript
// Auto-click setiap 60 detik
// Mencegah Colab menganggap session idle
```

**Cara menggunakan:**
- Run cell keep-alive sebelum training
- Script akan auto-click di background
- Check console browser (F12) untuk monitoring

---

## 🛠️ Cara Mengatasi Disconnect (Step-by-Step)

### **Scenario 1: Training Disconnect di Tengah Jalan**

**Step 1: Reconnect Runtime**
```
Click "Reconnect" button di Colab
Atau: Runtime > Reconnect
```

**Step 2: Re-setup Environment**
```python
# Re-run Cell 1: Mount Drive
# Re-run Cell 2: Install Dependencies (skip jika sudah)
# Re-run Cell 3: Verify Setup
# Re-run Cell 4: Configuration
```

**Step 3: Resume Training**
```python
# Re-run Cell 10: Training
# Akan muncul prompt:
# "Resume from checkpoint? (y/n):"
# Ketik: y
```

**Step 4: Training Continues**
```
✅ Resumed from epoch 5
✅ Best val acc so far: 78.57%

Epoch 6/10
...training continues...
```

---

### **Scenario 2: Out of Memory (OOM)**

**Gejala:**
```
RuntimeError: CUDA out of memory
```

**Solusi:**

**Step 1: Kurangi Batch Size**
```python
# Edit Cell 8 (Configuration):
CONFIG = {
    'batch_size': 2,  # ← Kurangi dari 8 ke 2
    ...
}
```

**Step 2: Restart Runtime**
```
Runtime > Factory reset runtime
```

**Step 3: Mulai Training Baru**
```python
# Re-run semua cells
# Training akan mulai fresh dengan batch_size baru
```

**Tips Tambahan:**
- Batch size 8: GPU 16GB+
- Batch size 4: GPU ~15GB
- Batch size 2: GPU ~10-12GB
- Batch size 1: GPU <10GB

---

### **Scenario 3: Session Timeout (12 jam)**

**Gejala:**
```
Your session crashed for an unknown reason
```

**Solusi:**

**Step 1: Check Checkpoint Terakhir**
```python
# Di file browser (kiri), check:
models/
├── checkpoint_epoch_8.pt  ← Ini checkpoint terakhir
├── checkpoint_epoch_9.pt
├── checkpoint_epoch_10.pt
```

**Step 2: Reconnect & Resume**
```python
# Follow Scenario 1 steps
# Resume dari checkpoint terakhir
```

**Step 3: Continue Training**
```python
# Jika sudah hampir selesai (epoch 10/10)
# Training akan cepat selesai
```

---

## 🎯 Best Practices untuk Menghindari Disconnect

### 1. **Use Keep-Alive Script** ⭐⭐⭐
```python
# Run Cell keep-alive (setelah Cell 8)
# Script akan auto-click untuk prevent idle
```

### 2. **Keep Tab Active** ⭐⭐
```
- Jangan minimize browser
- Jangan close tab Colab
- Jangan switch ke tab lain terlalu lama
```

### 3. **Monitor Training** ⭐⭐
```
- Check progress setiap 15-30 menit
- Pastikan masih running
- Check GPU usage: !nvidia-smi
```

### 4. **Upgrade to Colab Pro** ⭐
```
Benefits:
- 24 jam session (vs 12 jam free)
- Priority GPU access
- More reliable connection
- Cost: ~$10/month
```

### 5. **Train in Shorter Sessions** ⭐
```python
# Instead of 20 epochs at once:
CONFIG['num_epochs'] = 5  # Train 5 epochs
# Run training
# Resume with another 5 epochs
# Total: 20 epochs in 4 sessions
```

### 6. **Use Smaller Model** ⭐
```python
CONFIG = {
    'model_name': 'Salesforce/blip2-opt-2.7b-coco',  # Smaller
    'batch_size': 8,  # Can use larger batch
    ...
}
```

---

## 📊 Monitoring Training Status

### Check Current Progress
```python
# Load training history
import json
with open('models/training_history.json', 'r') as f:
    history = json.load(f)

print(f"Completed epochs: {len(history['train_loss'])}")
print(f"Best val acc: {max(history['val_acc']):.2f}%")
print(f"Latest val acc: {history['val_acc'][-1]:.2f}%")
```

### Check Available Checkpoints
```python
import glob
checkpoints = glob.glob('models/checkpoint_epoch_*.pt')
print(f"Available checkpoints: {len(checkpoints)}")
for cp in sorted(checkpoints):
    print(f"  - {cp}")
```

### Check GPU Status
```python
!nvidia-smi
# Check:
# - GPU usage (should be ~80-90%)
# - Memory usage
# - Temperature
```

---

## 🔧 Troubleshooting

### Problem: "Cannot resume, checkpoint corrupted"

**Solution:**
```python
# Delete corrupted checkpoint
!rm models/checkpoint_epoch_X.pt

# Resume from previous checkpoint
# Notebook will find checkpoint_epoch_(X-1).pt
```

---

### Problem: "Training stuck, no progress"

**Solution:**
```python
# Check if actually running:
# 1. GPU should be active (nvidia-smi)
# 2. Progress bar should update
# 3. CPU/RAM usage should be high

# If stuck:
# Runtime > Interrupt execution
# Then resume training
```

---

### Problem: "Loss = NaN"

**Solution:**
```python
# Model diverged, reduce learning rate
CONFIG = {
    'learning_rate': 5e-5,  # ← Reduce from 1e-4
    ...
}

# Delete checkpoints and restart training
!rm models/checkpoint_*.pt
!rm models/training_history.json
```

---

## 📝 Summary Checklist

**Before Training:**
- [ ] Run keep-alive script (Cell keep-alive)
- [ ] Keep browser tab active
- [ ] Check GPU is available
- [ ] Check batch size sesuai GPU memory

**During Training:**
- [ ] Monitor progress setiap 15-30 menit
- [ ] Check tidak ada error
- [ ] Checkpoint tersimpan setiap epoch

**After Disconnect:**
- [ ] Reconnect runtime
- [ ] Re-run setup cells (1-4)
- [ ] Resume training (Cell 10)
- [ ] Verify checkpoint loaded

---

## 🎓 Tips Tambahan

### 1. Use Lower Epochs per Session
```python
# Session 1: Train epoch 1-5
CONFIG['num_epochs'] = 5

# Session 2: Resume, train epoch 6-10
# (checkpoint auto-loaded)

# Session 3: Resume, train epoch 11-15
# etc.
```

### 2. Save to Drive Frequently
```python
# After training session, backup:
!cp -r models /content/drive/MyDrive/backup_models_$(date +%Y%m%d)
```

### 3. Use Notification
```python
# At end of training, send email notification
# (requires setup, see Colab docs)
```

### 4. Alternative: Train Locally
```bash
# If disconnects terlalu sering:
# 1. Download dataset from Drive
# 2. Train on local machine
# 3. Use same training scripts
```

---

## 🆘 Emergency Recovery

**Worst case: All checkpoints lost**

```python
# Check if best_model.pt exists
import os
if os.path.exists('models/best_model.pt'):
    print("✅ Best model still available!")
    print("Can evaluate without retraining")
else:
    print("❌ Need to retrain from scratch")
```

**Prevention:**
```python
# Periodic backup to Drive
import shutil
import datetime

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
backup_path = f"/content/drive/MyDrive/backups/models_backup_{timestamp}"
shutil.copytree('models', backup_path)
print(f"✅ Backup created: {backup_path}")
```

---

**Status: ✅ Notebook sudah dilengkapi anti-disconnect system!**

Resume training akan otomatis bekerja setelah disconnect. Tinggal re-run cells dan pilih 'y' untuk resume.
