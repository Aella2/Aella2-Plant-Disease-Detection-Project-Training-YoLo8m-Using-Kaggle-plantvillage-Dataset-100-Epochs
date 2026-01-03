#!/usr/bin/env python3
"""
Model Evaluation Script
Evaluates trained model on test set
"""
import argparse
import sys
from pathlib import Path
import json

sys.path.append(str(Path(__file__).parent))

from src.models.yolo_model import PlantDiseaseYOLO

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate plant disease detection model')
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model weights'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default='configs/plant_disease.yaml',
        help='Path to dataset YAML'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'val', 'test'],
        help='Dataset split to evaluate'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/evaluation',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use'
    )
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("📊 Plant Disease Detection - Model Evaluation")
    print("=" * 70)
    print()
    
    # Check model exists
    if not Path(args.model).exists():
        print(f"❌ Model not found: {args.model}")
        sys.exit(1)
    
    # Check data config exists
    if not Path(args.data).exists():
        print(f"❌ Data config not found: {args.data}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Split: {args.split}")
    print(f"Device: {args.device}")
    print()
    
    # Load model
    print("📦 Loading model...")
    model = PlantDiseaseYOLO(device=args.device)
    model.load_weights(args.model)
    print()
    
    # Evaluate
    print(f"🔍 Evaluating on {args.split} set...")
    print()
    
    results = model.validate(
        data_yaml=args.data,
        split=args.split
    )
    
    # Save results
    results_dict = {
        'map50': float(results.box.map50),
        'map50_95': float(results.box.map),
        'precision': float(results.box.mp),
        'recall': float(results.box.mr),
        'split': args.split,
        'model': args.model
    }
    
    results_file = output_dir / f'evaluation_{args.split}.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2)
    
    print()
    print("=" * 70)
    print("📈 Final Results")
    print("=" * 70)
    print(f"mAP50:     {results_dict['map50']:.4f} ({results_dict['map50']*100:.2f}%)")
    print(f"mAP50-95:  {results_dict['map50_95']:.4f} ({results_dict['map50_95']*100:.2f}%)")
    print(f"Precision: {results_dict['precision']:.4f} ({results_dict['precision']*100:.2f}%)")
    print(f"Recall:    {results_dict['recall']:.4f} ({results_dict['recall']*100:.2f}%)")
    print("=" * 70)
    print()
    print(f"✅ Results saved to: {results_file}")
    print()

if __name__ == "__main__":
    main()
