#!/usr/bin/env python3
"""
YOLOv8 Model Wrapper - Production Version
Optimized for yolov8m (medium) model and 100-epoch training
"""
import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
from typing import Dict, Optional

class PlantDiseaseYOLO:
    """Production-grade YOLO model for plant disease detection"""
    
    def __init__(
        self,
        model_name: str = 'yolov8m.pt',
        device: str = 'auto',
        img_size: int = 640
    ):
        """
        Initialize YOLO model
        
        Args:
            model_name: YOLO model (yolov8n/s/m/l/x.pt)
            device: 'cuda', 'cpu', or 'auto'
            img_size: Input image size
        """
        self.model_name = model_name
        self.img_size = img_size
        
        # Device selection
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"🔧 Initializing YOLO model: {model_name}")
        print(f"💻 Using device: {self.device}")
        
        # Load model
        self.model = YOLO(model_name)
        
        # Model info
        params = sum(p.numel() for p in self.model.model.parameters())
        print(f"✅ Model loaded successfully")
        print(f"📊 Parameters: {params:,}")
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        project: str = 'models/checkpoints',
        name: str = 'plant_disease_production',
        patience: int = 20,
        save_period: int = 10,
        **kwargs
    ):
        """
        Train YOLO model - Production configuration
        
        Args:
            data_yaml: Path to dataset YAML
            epochs: Training epochs (100 recommended)
            batch_size: Batch size
            img_size: Image size
            project: Project directory
            name: Experiment name
            patience: Early stopping patience
            save_period: Save checkpoint interval
            **kwargs: Additional arguments
        """
        print("\n" + "=" * 70)
        print("🚀 Starting Production Training")
        print("=" * 70)
        print(f"Model: {self.model_name}")
        print(f"Epochs: {epochs}")
        print(f"Batch Size: {batch_size}")
        print(f"Image Size: {img_size}")
        print(f"Device: {self.device}")
        print("=" * 70)
        print()
        
        # Production training configuration
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': img_size,
            'project': project,
            'name': name,
            'patience': patience,
            'save_period': save_period,
            'device': self.device,
            'exist_ok': True,
            
            # Optimizer settings
            'optimizer': 'AdamW',
            'lr0': 0.001,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            
            # Augmentation (tuned for plant disease)
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 10.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.5,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.1,
            
            # Advanced settings
            'verbose': True,
            'plots': True,
            'save': True,
            'save_json': True,
            'cache': False,
            'workers': 8,
            'amp': True,  # Automatic mixed precision
        }
        
        # Update with custom arguments
        train_args.update(kwargs)
        
        # Start training
        try:
            results = self.model.train(**train_args)
            
            print("\n" + "=" * 70)
            print("✅ Training Complete!")
            print("=" * 70)
            print(f"Best weights: {self.model.trainer.best}")
            print(f"Last weights: {self.model.trainer.last}")
            print("=" * 70)
            
            return results
            
        except Exception as e:
            print(f"\n❌ Training failed: {e}")
            raise
    
    def validate(
        self,
        data_yaml: str,
        split: str = 'val',
        **kwargs
    ):
        """Validate model on validation or test set"""
        print(f"\n🔍 Validating on {split} set...")
        
        val_args = {
            'data': data_yaml,
            'split': split,
            'device': self.device,
            'save_json': True,
            'plots': True,
        }
        val_args.update(kwargs)
        
        results = self.model.val(**val_args)
        
        print("\n📊 Validation Results:")
        print(f"  mAP50: {results.box.map50:.4f}")
        print(f"  mAP50-95: {results.box.map:.4f}")
        print(f"  Precision: {results.box.mp:.4f}")
        print(f"  Recall: {results.box.mr:.4f}")
        
        return results
    
    def predict(
        self,
        source: str,
        conf: float = 0.5,
        iou: float = 0.5,
        save: bool = True,
        save_txt: bool = True,
        save_conf: bool = True,
        project: str = 'outputs/predictions',
        name: str = 'predict',
        **kwargs
    ):
        """
        Make predictions with production settings
        
        Args:
            source: Image/video/directory path
            conf: Confidence threshold (0.5 for production)
            iou: IoU threshold for NMS
            save: Save predictions
            save_txt: Save results in txt format
            save_conf: Save confidence scores
            project: Output directory
            name: Experiment name
            **kwargs: Additional arguments
        """
        predict_args = {
            'source': source,
            'conf': conf,
            'iou': iou,
            'save': save,
            'save_txt': save_txt,
            'save_conf': save_conf,
            'project': project,
            'name': name,
            'device': self.device,
            'imgsz': self.img_size,
            'show_labels': True,
            'show_conf': True,
            'line_width': 2,
        }
        predict_args.update(kwargs)
        
        results = self.model.predict(**predict_args)
        return results
    
    def load_weights(self, weights_path: str):
        """Load trained weights"""
        print(f"📦 Loading weights from {weights_path}")
        self.model = YOLO(weights_path)
        print("✅ Weights loaded successfully")
    
    def export(
        self,
        format: str = 'onnx',
        **kwargs
    ):
        """Export model to different formats"""
        print(f"\n📤 Exporting model to {format.upper()}...")
        
        export_args = {'format': format, 'simplify': True}
        export_args.update(kwargs)
        
        path = self.model.export(**export_args)
        print(f"✅ Model exported to: {path}")
        return path

def main():
    """Example usage"""
    print("=" * 70)
    print("Plant Disease Detection - YOLO Model (Production)")
    print("=" * 70)
    
    # Initialize model
    model = PlantDiseaseYOLO(
        model_name='yolov8m.pt',
        device='auto',
        img_size=640
    )
    
    print("\n✅ Model ready for training")
    print("\nTo start training:")
    print("  python train.py --epochs 100 --batch-size 16")

if __name__ == "__main__":
    main()
