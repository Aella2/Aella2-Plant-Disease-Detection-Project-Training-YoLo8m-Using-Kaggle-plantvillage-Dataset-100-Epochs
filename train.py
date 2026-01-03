#!/usr/bin/env python3
"""
Production Training Script
Optimized for 100-epoch training with yolov8m
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.models.yolo_model import PlantDiseaseYOLO

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train plant disease detection model (Production)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data
    parser.add_argument(
        '--data',
        type=str,
        default='configs/plant_disease.yaml',
        help='Path to dataset YAML'
    )
    
    # Model
    parser.add_argument(
        '--yolo-model',
        type=str,
        default='yolov8m.pt',
        choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
        help='YOLO model variant'
    )
    
    # Training parameters
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Training batch size'
    )
    
    parser.add_argument(
        '--img-size',
        type=int,
        default=640,
        help='Input image size'
    )
    
    parser.add_argument(
        '--patience',
        type=int,
        default=20,
        help='Early stopping patience'
    )
    
    # Output
    parser.add_argument(
        '--project',
        type=str,
        default='models/checkpoints',
        help='Project directory'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        default='plant_disease_production',
        help='Experiment name'
    )
    
    # Device
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to use'
    )
    
    # Resume
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume from checkpoint'
    )
    
    return parser.parse_args()

def main():
    """Main training function"""
    args = parse_args()
    
    # Verify data exists
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"❌ Data configuration not found: {args.data}")
        print("\nPlease run data preprocessing first:")
        print("  python src/data/preprocessing.py")
        sys.exit(1)
    
    # Display configuration
    print("\n" + "=" * 70)
    print("🚀 Production Training Configuration")
    print("=" * 70)
    print(f"Model: {args.yolo_model}")
    print(f"Data: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Image Size: {args.img_size}")
    print(f"Patience: {args.patience}")
    print(f"Device: {args.device}")
    print(f"Project: {args.project}")
    print(f"Name: {args.name}")
    print("=" * 70)
    print()
    
    # Initialize model
    print("📦 Initializing model...")
    model = PlantDiseaseYOLO(
        model_name=args.yolo_model,
        device=args.device,
        img_size=args.img_size
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        model.load_weights(args.resume)
        print(f"✅ Resumed from checkpoint: {args.resume}")
    
    # Start training
    print("\n🎯 Starting training...")
    print("⏱️  This will take 8-12 hours for 100 epochs")
    print("💡 You can monitor progress with TensorBoard:")
    print(f"   tensorboard --logdir {args.project}/{args.name}")
    print()
    
    results = model.train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        project=args.project,
        name=args.name,
        patience=args.patience,
        save_period=10,
    )
    
    # Validate on test set
    print("\n" + "=" * 70)
    print("📊 Evaluating on Test Set")
    print("=" * 70)
    
    test_results = model.validate(
        data_yaml=args.data,
        split='test'
    )
    
    print("\n" + "=" * 70)
    print("✅ Training Pipeline Completed Successfully!")
    print("=" * 70)
    print(f"\nBest model saved to:")
    print(f"  {args.project}/{args.name}/weights/best.pt")
    print(f"\nTo run inference:")
    print(f"  python inference.py --model {args.project}/{args.name}/weights/best.pt --source my_test_images/")
    print()

if __name__ == "__main__":
    main()
