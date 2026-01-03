import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
import os

class IDNHoaxDataset(Dataset):
    """Dataset untuk deteksi misinformasi gambar-teks Indonesia"""
    
    def __init__(self, json_file, image_dir, transform=None):
        """
        Args:
            json_file (string): Path ke file JSON (train.json, val.json, atau test.json)
            image_dir (string): Path ke folder yang berisi gambar
            transform (callable, optional): Transform untuk preprocessing gambar
        """
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.image_dir = image_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load gambar
        image_path = os.path.join(self.image_dir, item['image'].split('/')[-1])
        
        try:
            image = Image.open(image_path).convert('RGB')
        except FileNotFoundError:
            # Jika gambar tidak ditemukan, buat gambar placeholder
            image = Image.new('RGB', (224, 224), color='gray')
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'id': item['id'],
            'image': image,
            'text': item['text'],
            'label': item['label'],
            'topik': item['topik']
        }

# Contoh penggunaan
if __name__ == "__main__":
    from torchvision import transforms
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset
    train_dataset = IDNHoaxDataset(
        json_file='blip2_dataset/train.json',
        image_dir='blip2_dataset/images',
        transform=transform
    )
    
    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4
    )
    
    # Test
    print(f"Dataset size: {len(train_dataset)}")
    sample = train_dataset[0]
    print(f"Sample ID: {sample['id']}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Text: {sample['text'][:100]}...")
    print(f"Label: {sample['label']}")
