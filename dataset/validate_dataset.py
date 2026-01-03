import json
import os
from PIL import Image

def validate_dataset():
    """Validasi kelengkapan dan konsistensi dataset"""
    
    issues = []
    
    # Cek file JSON
    json_files = ['train.json', 'val.json', 'test.json']
    
    for json_file in json_files:
        filepath = f'blip2_dataset/{json_file}'
        
        if not os.path.exists(filepath):
            issues.append(f"❌ File {json_file} tidak ditemukan")
            continue
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\n📁 {json_file}: {len(data)} samples")
        
        # Hitung distribusi label
        hoax_count = sum(1 for item in data if item['label'] == 1)
        valid_count = sum(1 for item in data if item['label'] == 0)
        
        print(f"  ├─ Hoax: {hoax_count}")
        print(f"  └─ Valid: {valid_count}")
        
        # Cek gambar
        missing_images = []
        for item in data:
            image_path = f"blip2_dataset/{item['image']}"
            if not os.path.exists(image_path):
                missing_images.append(item['id'])
        
        if missing_images:
            print(f"  ⚠️  {len(missing_images)} gambar hilang")
            if len(missing_images) <= 5:
                print(f"     Missing: {', '.join(missing_images)}")
        else:
            print(f"  ✓ Semua gambar tersedia")
    
    # Summary
    print("\n" + "="*50)
    if not issues:
        print("✅ Dataset valid dan siap digunakan!")
    else:
        print("❌ Ditemukan masalah:")
        for issue in issues:
            print(f"  - {issue}")
    
    return len(issues) == 0

if __name__ == "__main__":
    validate_dataset()
