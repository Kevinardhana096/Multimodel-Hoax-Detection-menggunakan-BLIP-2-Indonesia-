import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import Blip2Processor
from blip2_dataloader import IDNHoaxDataset
from train_blip2 import BLIP2Classifier, collate_fn
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os

def evaluate_model(model, processor, dataloader, device):
    """Evaluasi model dan return predictions"""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_ids = []
    all_texts = []
    all_probs = []
    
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
            
            # Get predictions and probabilities
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)
            
            # Store results
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_ids.extend(batch['ids'])
            all_texts.extend(batch['texts'])
            all_probs.extend(probs.cpu().numpy())
    
    return all_preds, all_labels, all_ids, all_texts, all_probs


def calculate_metrics(y_true, y_pred):
    """Calculate various metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary'
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=['Valid', 'Hoax'],
        yticklabels=['Valid', 'Hoax']
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved to: {save_path}")


def plot_training_history(history_path, save_path):
    """Plot training history"""
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Training history plot saved to: {save_path}")


def save_predictions(ids, texts, y_true, y_pred, probs, save_path):
    """Save predictions to JSON file"""
    label_names = {0: 'VALID', 1: 'HOAX'}
    
    results = []
    for i, (id_, text, true_label, pred_label, prob) in enumerate(
        zip(ids, texts, y_true, y_pred, probs)
    ):
        results.append({
            'id': id_,
            'text': text[:100] + '...' if len(text) > 100 else text,
            'true_label': label_names[true_label],
            'predicted_label': label_names[pred_label],
            'correct': bool(true_label == pred_label),
            'confidence': float(prob[pred_label]),
            'prob_valid': float(prob[0]),
            'prob_hoax': float(prob[1])
        })
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Predictions saved to: {save_path}")


def analyze_errors(ids, texts, y_true, y_pred, probs):
    """Analyze misclassified samples"""
    label_names = {0: 'VALID', 1: 'HOAX'}
    
    errors = []
    for i, (id_, text, true_label, pred_label, prob) in enumerate(
        zip(ids, texts, y_true, y_pred, probs)
    ):
        if true_label != pred_label:
            errors.append({
                'id': id_,
                'text': text,
                'true_label': label_names[true_label],
                'predicted_label': label_names[pred_label],
                'confidence': float(prob[pred_label]),
                'prob_valid': float(prob[0]),
                'prob_hoax': float(prob[1])
            })
    
    return errors


def main():
    print("=" * 60)
    print("📊 BLIP-2 Model Evaluation")
    print("=" * 60)
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = 'models/best_model.pt'
    output_dir = 'evaluation_results'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nDevice: {device}")
    print(f"Model: {model_path}")
    
    # Load checkpoint
    print("\n📦 Loading model checkpoint...")
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']
    
    # Initialize model
    print("🤖 Initializing model...")
    model = BLIP2Classifier(
        model_name=config['model_name'],
        num_classes=config['num_classes']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    processor = model.processor
    
    print(f"✓ Model loaded (trained for {checkpoint['epoch']} epochs)")
    print(f"✓ Best validation accuracy: {checkpoint['val_acc']:.2f}%")
    
    # Load datasets
    print("\n📁 Loading datasets...")
    datasets = {
        'train': IDNHoaxDataset('blip2_dataset/train.json', 'blip2_dataset'),
        'val': IDNHoaxDataset('blip2_dataset/val.json', 'blip2_dataset'),
        'test': IDNHoaxDataset('blip2_dataset/test.json', 'blip2_dataset')
    }
    
    for split, dataset in datasets.items():
        print(f"  {split}: {len(dataset)} samples")
    
    # Evaluate on all splits
    results = {}
    
    for split_name, dataset in datasets.items():
        print(f"\n{'='*60}")
        print(f"📊 Evaluating on {split_name.upper()} set")
        print(f"{'='*60}")
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        # Evaluate
        y_pred, y_true, ids, texts, probs = evaluate_model(
            model, processor, dataloader, device
        )
        
        # Calculate metrics
        metrics = calculate_metrics(y_true, y_pred)
        results[split_name] = metrics
        
        print(f"\n📈 {split_name.upper()} Results:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        
        # Classification report
        print(f"\n📋 Classification Report:")
        print(classification_report(
            y_true, y_pred,
            target_names=['Valid', 'Hoax'],
            digits=4
        ))
        
        # Plot confusion matrix
        cm_path = os.path.join(output_dir, f'confusion_matrix_{split_name}.png')
        plot_confusion_matrix(y_true, y_pred, cm_path)
        
        # Save predictions
        pred_path = os.path.join(output_dir, f'predictions_{split_name}.json')
        save_predictions(ids, texts, y_true, y_pred, probs, pred_path)
        
        # Analyze errors
        errors = analyze_errors(ids, texts, y_true, y_pred, probs)
        if errors:
            error_path = os.path.join(output_dir, f'errors_{split_name}.json')
            with open(error_path, 'w', encoding='utf-8') as f:
                json.dump(errors, f, indent=2, ensure_ascii=False)
            print(f"✓ {len(errors)} errors analyzed and saved to: {error_path}")
    
    # Plot training history
    print(f"\n{'='*60}")
    print("📈 Generating training history plots...")
    print(f"{'='*60}")
    
    history_path = 'models/training_history.json'
    if os.path.exists(history_path):
        plot_path = os.path.join(output_dir, 'training_history.png')
        plot_training_history(history_path, plot_path)
    
    # Save all results
    results_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ All metrics saved to: {results_path}")
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 EVALUATION SUMMARY")
    print(f"{'='*60}")
    for split, metrics in results.items():
        print(f"\n{split.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    print(f"\n{'='*60}")
    print(f"✅ Evaluation completed!")
    print(f"📁 Results saved to: {output_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
