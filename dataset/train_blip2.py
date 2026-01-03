import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    Blip2Processor, 
    Blip2ForConditionalGeneration,
    Blip2Config
)
from blip2_dataloader import IDNHoaxDataset
from tqdm import tqdm
import os
import json
from datetime import datetime
import numpy as np

class BLIP2Classifier(nn.Module):
    """BLIP-2 model dengan classification head untuk deteksi misinformasi"""
    
    def __init__(self, model_name="Salesforce/blip2-flan-t5-xl", num_classes=2):
        super().__init__()
        
        # Load pre-trained BLIP-2
        print(f"Loading BLIP-2 model: {model_name}")
        print("💡 If stuck at 98%, this will auto-retry...")
        
        # Set download timeout and SSL config
        import os
        os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '300'
        os.environ['CURL_CA_BUNDLE'] = ''
        
        self.processor = Blip2Processor.from_pretrained(
            model_name,
            resume_download=True
        )
        self.blip2 = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            resume_download=True
        )
        
        # Freeze BLIP-2 parameters (optional - bisa di-unfreeze untuk fine-tuning)
        for param in self.blip2.parameters():
            param.requires_grad = False
        
        # Classification head
        hidden_size = self.blip2.config.text_config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, pixel_values, input_ids, attention_mask):
        # Get vision embeddings from BLIP-2
        vision_outputs = self.blip2.vision_model(
            pixel_values=pixel_values,
            return_dict=True
        )
        image_embeds = vision_outputs[0]
        
        # Get query embeddings through Q-Former
        image_attention_mask = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device)
        query_tokens = self.blip2.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_outputs = self.blip2.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            return_dict=True,
        )
        query_output = query_outputs[0]
        
        # Project to language model space
        language_model_inputs = self.blip2.language_projection(query_output)
        
        # Get language model embeddings
        language_model_attention_mask = torch.ones(
            language_model_inputs.size()[:-1], dtype=torch.long, device=language_model_inputs.device
        )
        
        outputs = self.blip2.language_model(
            inputs_embeds=language_model_inputs,
            attention_mask=language_model_attention_mask,
            return_dict=True,
            output_hidden_states=True
        )
        
        # Use mean pooling of last hidden state
        hidden_states = outputs.hidden_states[-1]
        pooled_output = hidden_states.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled_output)
        return logits


def collate_fn(batch):
    """Custom collate function untuk batch processing"""
    ids = [item['id'] for item in batch]
    images = [item['image'] for item in batch]
    texts = [item['text'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch])
    
    return {
        'ids': ids,
        'images': images,
        'texts': texts,
        'labels': labels
    }


def train_epoch(model, processor, dataloader, optimizer, criterion, device, epoch):
    """Training untuk satu epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch in pbar:
        # Process inputs
        inputs = processor(
            images=batch['images'],
            text=batch['texts'],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)
        
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(
            pixel_values=inputs['pixel_values'],
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask']
        )
        
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def evaluate(model, processor, dataloader, criterion, device):
    """Evaluasi model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    all_ids = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Process inputs
            inputs = processor(
                images=batch['images'],
                text=batch['texts'],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)
            
            labels = batch['labels'].to(device)
            
            # Forward pass
            logits = model(
                pixel_values=inputs['pixel_values'],
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )
            
            loss = criterion(logits, labels)
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            # Store predictions
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_ids.extend(batch['ids'])
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy, all_preds, all_labels, all_ids


def main():
    # Hyperparameters
    config = {
        'model_name': 'Salesforce/blip2-flan-t5-xl',  # Optimized for T4 GPU
        'batch_size': 4,
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'num_classes': 2,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print("=" * 60)
    print("🚀 BLIP-2 Training Configuration")
    print("=" * 60)
    for key, value in config.items():
        print(f"{key}: {value}")
    print("=" * 60)
    
    # Create output directory
    output_dir = "models"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load datasets
    print("\n📁 Loading datasets...")
    train_dataset = IDNHoaxDataset(
        json_file="blip2_dataset/train.json",
        image_dir="blip2_dataset"
    )
    
    val_dataset = IDNHoaxDataset(
        json_file="blip2_dataset/val.json",
        image_dir="blip2_dataset"
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Set to 0 untuk Windows
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Initialize model
    print("\n🤖 Initializing model...")
    device = torch.device(config['device'])
    model = BLIP2Classifier(
        model_name=config['model_name'],
        num_classes=config['num_classes']
    ).to(device)
    
    processor = model.processor
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate']
    )
    
    # Training loop
    print("\n🏋️ Starting training...")
    best_val_acc = 0
    training_history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{config['num_epochs']}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, processor, train_loader, optimizer, criterion, device, epoch
        )
        
        # Validate
        val_loss, val_acc, _, _, _ = evaluate(
            model, processor, val_loader, criterion, device
        )
        
        # Save history
        training_history['train_loss'].append(train_loss)
        training_history['train_acc'].append(train_acc)
        training_history['val_loss'].append(val_loss)
        training_history['val_acc'].append(val_acc)
        
        print(f"\n📊 Epoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = os.path.join(output_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, model_path)
            print(f"  ✅ Best model saved! (Val Acc: {val_acc:.2f}%)")
    
    # Save final model
    final_model_path = os.path.join(output_dir, 'final_model.pt')
    torch.save({
        'epoch': config['num_epochs'],
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'config': config
    }, final_model_path)
    
    # Save training history
    history_path = os.path.join(output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    print("\n" + "="*60)
    print("🎉 Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Models saved to: {output_dir}/")
    print("="*60)


if __name__ == "__main__":
    main()
