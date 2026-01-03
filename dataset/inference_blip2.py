import torch
from transformers import Blip2Processor
from train_blip2 import BLIP2Classifier
from PIL import Image
import json

def predict_single(model, processor, image_path, text, device):
    """
    Prediksi untuk satu sample gambar dan teks
    
    Args:
        model: BLIP2Classifier model
        processor: Blip2Processor
        image_path: Path ke gambar
        text: Text untuk diprediksi
        device: torch device
    
    Returns:
        dict: Hasil prediksi
    """
    model.eval()
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Process inputs
    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(
            pixel_values=inputs['pixel_values'],
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask']
        )
        
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()
    
    label_names = {0: 'VALID', 1: 'HOAX'}
    
    return {
        'predicted_label': label_names[predicted_class],
        'confidence': confidence,
        'prob_valid': probs[0][0].item(),
        'prob_hoax': probs[0][1].item()
    }


def main():
    print("=" * 60)
    print("🔍 BLIP-2 Inference - Single Prediction")
    print("=" * 60)
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = 'models/best_model.pt'
    
    print(f"\nDevice: {device}")
    print(f"Model: {model_path}")
    
    # Load checkpoint
    print("\n📦 Loading model...")
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']
    
    # Initialize model
    model = BLIP2Classifier(
        model_name=config['model_name'],
        num_classes=config['num_classes']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    processor = model.processor
    
    print(f"✓ Model loaded successfully")
    
    # Example prediction
    print("\n" + "="*60)
    print("📝 Example Prediction")
    print("="*60)
    
    # You can change these values
    image_path = "blip2_dataset/images/idn_hoax_000.jpg"
    text = "Aturan Konsumsi Minyak Kelapa untuk Sehatkan Jantung"
    
    print(f"\nImage: {image_path}")
    print(f"Text: {text}")
    
    result = predict_single(model, processor, image_path, text, device)
    
    print(f"\n🎯 Prediction Results:")
    print(f"  Predicted Label: {result['predicted_label']}")
    print(f"  Confidence: {result['confidence']*100:.2f}%")
    print(f"  Prob VALID: {result['prob_valid']*100:.2f}%")
    print(f"  Prob HOAX: {result['prob_hoax']*100:.2f}%")
    
    print("\n" + "="*60)
    print("✅ Inference completed!")
    print("="*60)


if __name__ == "__main__":
    main()
