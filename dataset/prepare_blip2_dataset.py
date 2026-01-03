import pandas as pd
import json
import os
from collections import Counter

# Baca dataset asli
df = pd.read_csv('datasetUMPOHoax.csv')

# Filter data yang memiliki label jelas (hoax atau valid)
df_filtered = df[df['label'].isin(['hoax', 'valid'])].copy()

# Hapus baris dengan nilai NaN di kolom penting
df_filtered = df_filtered.dropna(subset=['tweet', 'topik', 'keyword'])

# Ambil 50 hoax dan 50 valid secara seimbang
df_hoax = df_filtered[df_filtered['label'] == 'hoax'].sample(n=min(50, len(df_filtered[df_filtered['label'] == 'hoax'])), random_state=42)
df_valid = df_filtered[df_filtered['label'] == 'valid'].sample(n=min(50, len(df_filtered[df_filtered['label'] == 'valid'])), random_state=42)

# Gabungkan
df_balanced = pd.concat([df_hoax, df_valid]).sample(frac=1, random_state=42).reset_index(drop=True)

# Siapkan data untuk BLIP-2
blip2_data = []
for idx, row in df_balanced.iterrows():
    # Konversi nilai ke string dan handle NaN
    topik = str(row['topik']) if pd.notna(row['topik']) else "Unknown"
    keyword = str(row['keyword']) if pd.notna(row['keyword']) else "Unknown"
    tweet = str(row['tweet']) if pd.notna(row['tweet']) else ""
    url = str(row['url']) if pd.notna(row['url']) else ""
    
    item = {
        "id": f"idn_hoax_{idx:03d}",
        "image": f"images/idn_hoax_{idx:03d}.jpg",  # Path relatif ke gambar
        "text": tweet,
        "label": 1 if row['label'] == 'hoax' else 0,  # 1 = hoax/misinformasi, 0 = valid
        "topik": topik,
        "keyword": keyword,
        "url": url
    }
    blip2_data.append(item)

# Split data: 70% train, 15% val, 15% test
train_size = int(0.7 * len(blip2_data))
val_size = int(0.15 * len(blip2_data))

train_data = blip2_data[:train_size]
val_data = blip2_data[train_size:train_size+val_size]
test_data = blip2_data[train_size+val_size:]

# Simpan ke JSON
os.makedirs('blip2_dataset', exist_ok=True)
os.makedirs('blip2_dataset/images', exist_ok=True)

with open('blip2_dataset/train.json', 'w', encoding='utf-8') as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open('blip2_dataset/val.json', 'w', encoding='utf-8') as f:
    json.dump(val_data, f, ensure_ascii=False, indent=2)

with open('blip2_dataset/test.json', 'w', encoding='utf-8') as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

# Buat file panduan untuk pengumpulan gambar
image_guide = []
for item in blip2_data:
    text_snippet = item['text'][:100] if len(item['text']) > 100 else item['text']
    
    image_guide.append({
        "id": item['id'],
        "topik": item['topik'],
        "keyword": item['keyword'],
        "text": text_snippet + ("..." if len(item['text']) > 100 else ""),
        "label": "HOAX" if item['label'] == 1 else "VALID",
        "image_suggestion": f"Cari gambar terkait: {item['topik']}"
    })

with open('blip2_dataset/image_collection_guide.json', 'w', encoding='utf-8') as f:
    json.dump(image_guide, f, ensure_ascii=False, indent=2)

# Buat CSV untuk referensi
df_balanced.to_csv('blip2_dataset/balanced_dataset.csv', index=False, encoding='utf-8')

# Cetak statistik
print("="*60)
print("Dataset BLIP-2 telah disiapkan!")
print("="*60)
print(f"\nTotal samples: {len(blip2_data)}")
print(f"  ├─ Train: {len(train_data)} samples")
print(f"  ├─ Validation: {len(val_data)} samples")
print(f"  └─ Test: {len(test_data)} samples")

print(f"\nDistribusi label:")
hoax_count = sum(1 for item in blip2_data if item['label'] == 1)
valid_count = sum(1 for item in blip2_data if item['label'] == 0)
print(f"  ├─ Hoax: {hoax_count} ({hoax_count/len(blip2_data)*100:.1f}%)")
print(f"  └─ Valid: {valid_count} ({valid_count/len(blip2_data)*100:.1f}%)")

print(f"\nTop 10 Topik:")
topik_counts = Counter([item['topik'] for item in blip2_data])
for i, (topik, count) in enumerate(topik_counts.most_common(10), 1):
    print(f"  {i:2d}. {topik:30s} : {count:2d} samples")

print("\n" + "="*60)
print("✓ File tersimpan di folder 'blip2_dataset/'")
print("✓ Folder 'blip2_dataset/images/' telah dibuat")
print("\nFile yang dibuat:")
print("  ├─ blip2_dataset/train.json")
print("  ├─ blip2_dataset/val.json")
print("  ├─ blip2_dataset/test.json")
print("  ├─ blip2_dataset/image_collection_guide.json")
print("  ├─ blip2_dataset/balanced_dataset.csv")
print("  └─ blip2_dataset/images/ (folder kosong)")
print("\nLangkah selanjutnya:")
print("  1. Kumpulkan gambar sesuai panduan di 'image_collection_guide.json'")
print("  2. Simpan gambar ke folder 'blip2_dataset/images/'")
print("  3. Jalankan 'python validate_dataset.py' untuk validasi")
print("="*60)
