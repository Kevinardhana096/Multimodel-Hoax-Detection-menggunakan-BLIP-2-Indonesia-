#!/usr/bin/env python3
"""
Quick Start Script untuk BLIP-2 Training
Menjalankan training dengan konfigurasi default yang sudah dioptimalkan
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check apakah semua dependencies sudah terinstall"""
    print("🔍 Checking dependencies...")
    
    required = [
        'torch',
        'transformers',
        'PIL',
        'sklearn',
        'matplotlib',
        'seaborn',
        'tqdm'
    ]
    
    missing = []
    for package in required:
        try:
            __import__(package if package != 'PIL' else 'PIL')
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - NOT FOUND")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("  pip install -r requirements_blip2.txt")
        return False
    
    print("\n✅ All dependencies installed!\n")
    return True


def check_dataset():
    """Check apakah dataset sudah siap"""
    print("🔍 Checking dataset...")
    
    required_files = [
        'blip2_dataset/train.json',
        'blip2_dataset/val.json',
        'blip2_dataset/test.json',
        'blip2_dataset/images'
    ]
    
    all_present = True
    for file_path in required_files:
        if os.path.exists(file_path):
            if os.path.isdir(file_path):
                count = len(os.listdir(file_path))
                print(f"  ✓ {file_path} ({count} files)")
            else:
                print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} - NOT FOUND")
            all_present = False
    
    if not all_present:
        print("\n⚠️  Dataset not complete!")
        print("Please ensure all dataset files are present.")
        return False
    
    print("\n✅ Dataset ready!\n")
    return True


def run_training():
    """Run training script"""
    print("=" * 60)
    print("🚀 Starting BLIP-2 Training")
    print("=" * 60)
    print()
    
    try:
        subprocess.run(['python', 'train_blip2.py'], check=True)
        print("\n✅ Training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        return False


def run_evaluation():
    """Run evaluation script"""
    print("\n" + "=" * 60)
    print("📊 Starting Model Evaluation")
    print("=" * 60)
    print()
    
    if not os.path.exists('models/best_model.pt'):
        print("⚠️  No trained model found. Please train the model first.")
        return False
    
    try:
        subprocess.run(['python', 'evaluate_blip2.py'], check=True)
        print("\n✅ Evaluation completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Evaluation failed with error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  Evaluation interrupted by user")
        return False


def main():
    print("\n" + "=" * 60)
    print("🎯 BLIP-2 Quick Start")
    print("=" * 60)
    print()
    
    # Step 1: Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Step 2: Check dataset
    if not check_dataset():
        sys.exit(1)
    
    # Step 3: Ask user what to do
    print("What would you like to do?")
    print("  1. Train model")
    print("  2. Evaluate existing model")
    print("  3. Train and then evaluate")
    print("  4. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            run_training()
            break
        elif choice == '2':
            run_evaluation()
            break
        elif choice == '3':
            if run_training():
                run_evaluation()
            break
        elif choice == '4':
            print("👋 Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")
    
    print("\n" + "=" * 60)
    print("🎉 Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
