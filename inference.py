#!/usr/bin/env python3
"""
Inference Script - Production Version
Make predictions on images with trained model
"""
import argparse
import sys
from pathlib import Path
import cv2

sys.path.append(str(Path(__file__).parent))

from src.models.yolo_model import PlantDiseaseYOLO

def parse_args():
    parser = argparse.ArgumentParser(description='Run inference on plant images')
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model weights'
    )
    
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Image file, directory, or 0 for webcam'
    )
    
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.5,
        help='Confidence threshold (0.5 recommended for production)'
    )
    
    parser.add_argument(
        '--iou-threshold',
        type=float,
        default=0.5,
        help='IoU threshold for NMS'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/predictions',
        help='Output directory'
    )
    
    parser.add_argument(
        '--save-txt',
        action='store_true',
        help='Save results in txt format'
    )
    
    parser.add_argument(
        '--save-conf',
        action='store_true',
        help='Save confidence scores'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use'
    )
    
    return parser.parse_args()

def print_results_summary(results, class_names):
    """Print summary of detection results"""
    detections = {}
    
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = class_names[class_id]
            
            if class_name not in detections:
                detections[class_name] = []
            detections[class_name].append(confidence)
    
    if detections:
        print("\n" + "=" * 70)
        print("🔍 Detection Summary")
        print("=" * 70)
        
        for disease, confidences in sorted(detections.items()):
            count = len(confidences)
            avg_conf = sum(confidences) / count
            max_conf = max(confidences)
            
            print(f"\n📌 {disease}")
            print(f"   Detections: {count}")
            print(f"   Avg Confidence: {avg_conf:.2%}")
            print(f"   Max Confidence: {max_conf:.2%}")
        
        print("\n" + "=" * 70)
    else:
        print("\n" + "=" * 70)
        print("ℹ️  No detections found")
        print("=" * 70)
        print("\n💡 Tips:")
        print("  - Try lower confidence threshold: --conf-threshold 0.3")
        print("  - Ensure image shows plant leaves clearly")
        print("  - Check if plant type is in training data")
        print()

def main():
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("🌱 Plant Disease Detection - Inference")
    print("=" * 70)
    print()
    
    # Check model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model not found: {args.model}")
        print("\nPlease train a model first:")
        print("  python train.py --epochs 100 --batch-size 16")
        sys.exit(1)
    
    # Check source exists
    source_path = Path(args.source)
    if args.source != '0' and not source_path.exists():
        print(f"❌ Source not found: {args.source}")
        sys.exit(1)
    
    print(f"Model: {args.model}")
    print(f"Source: {args.source}")
    print(f"Confidence threshold: {args.conf_threshold}")
    print(f"IoU threshold: {args.iou_threshold}")
    print(f"Device: {args.device}")
    print()
    
    # Load model
    print("📦 Loading model...")
    model = PlantDiseaseYOLO(device=args.device)
    model.load_weights(args.model)
    
    class_names = model.model.names
    print(f"✅ Model loaded ({len(class_names)} classes)")
    print()
    
    # Run inference
    print("🔍 Running inference...")
    print()
    
    results = model.predict(
        source=args.source,
        conf=args.conf_threshold,
        iou=args.iou_threshold,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=args.output_dir,
        name='predict'
    )
    
    # Print summary
    print_results_summary(results, class_names)
    
    print()
    print(f"✅ Results saved to: {args.output_dir}/predict")
    print()
    
    # Show results if requested
    if args.show and source_path.is_file() and source_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
        print("👁️  Displaying result...")
        result_path = Path(args.output_dir) / 'predict' / source_path.name
        
        if result_path.exists():
            img = cv2.imread(str(result_path))
            cv2.imshow('Plant Disease Detection', img)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
