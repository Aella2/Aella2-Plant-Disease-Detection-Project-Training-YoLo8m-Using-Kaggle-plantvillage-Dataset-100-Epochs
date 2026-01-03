#!/usr/bin/env python3
"""
Project Setup Script - Production Plant Disease Detection
Creates complete directory structure for the project
"""
import os
from pathlib import Path

def create_project_structure():
    """Create all necessary directories for the project"""
    
    print("=" * 70)
    print("🌱 Plant Disease Detection - Project Setup (Production)")
    print("=" * 70)
    print()
    
    directories = [
        # Data directories
        "data/raw/plantvillage",
        "data/raw/kaggle",
        "data/processed/train/images",
        "data/processed/train/labels",
        "data/processed/val/images",
        "data/processed/val/labels",
        "data/processed/test/images",
        "data/processed/test/labels",
        
        # Model directories
        "models/checkpoints",
        "models/production",
        "models/experiments",
        
        # Output directories
        "outputs/predictions",
        "outputs/visualizations",
        "outputs/evaluation",
        "outputs/reports",
        
        # Configuration
        "configs",
        
        # Source code
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/utils",
        
        # Notebooks and logs
        "notebooks",
        "logs",
        
        # Test images
        "my_test_images"
    ]
    
    created_count = 0
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
        created_count += 1
    
    print()
    print(f"✅ Created {created_count} directories")
    print()
    
    # Create __init__.py files for Python packages
    src_modules = [
        "src",
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/utils"
    ]
    
    for module in src_modules:
        init_file = Path(module) / "__init__.py"
        init_file.write_text(f"# {module} module\n", encoding='utf-8')
        print(f"✓ Created: {init_file}")
    
    print()
    print("=" * 70)
    print("✅ Project structure created successfully!")
    print("=" * 70)
    print()
    print("Next steps:")
    print("  1. Run data download: python src/data/download_data.py")
    print("  2. Run preprocessing: python src/data/preprocessing.py")
    print("  3. Start training: python train.py")
    print()

if __name__ == "__main__":
    create_project_structure()
