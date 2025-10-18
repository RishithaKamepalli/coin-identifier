#!/usr/bin/env python3
"""
Train YOLO model for Indian coin detection using the indian_coins_dataset
"""
import os
import shutil
import yaml
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np

def prepare_dataset():
    """Prepare the dataset for YOLO training"""
    print("Preparing dataset for YOLO training...")
    
    # Create YOLO dataset structure
    dataset_dir = Path("yolo_dataset")
    dataset_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    for split in ['train', 'val']:
        for folder in ['images', 'labels']:
            (dataset_dir / split / folder).mkdir(parents=True, exist_ok=True)
    
    # Define class mapping
    class_mapping = {
        'rupee_1': 0,
        'rupee_2': 1, 
        'rupee_5': 2,
        'rupee_10': 3
    }
    
    # Process each coin type
    coin_types = ['rupee_1', 'rupee_2', 'rupee_5', 'rupee_10']
    
    for coin_type in coin_types:
        source_dir = Path(f"indian_coins_dataset/{coin_type}")
        if not source_dir.exists():
            print(f"Warning: {source_dir} not found, skipping...")
            continue
            
        images = list(source_dir.glob("*.JPG")) + list(source_dir.glob("*.jpg"))
        print(f"Found {len(images)} images for {coin_type}")
        
        # Split into train/val (80/20)
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Process training images
        for i, img_path in enumerate(train_images):
            # Copy image
            new_img_name = f"{coin_type}_{i:03d}.jpg"
            shutil.copy2(img_path, dataset_dir / "train" / "images" / new_img_name)
            
            # Create label file
            label_name = f"{coin_type}_{i:03d}.txt"
            label_path = dataset_dir / "train" / "labels" / label_name
            
            # Create bounding box annotation (assuming coin fills most of the image)
            with open(label_path, 'w') as f:
                # Class ID, center_x, center_y, width, height (normalized)
                f.write(f"{class_mapping[coin_type]} 0.5 0.5 0.8 0.8\n")
        
        # Process validation images
        for i, img_path in enumerate(val_images):
            # Copy image
            new_img_name = f"{coin_type}_val_{i:03d}.jpg"
            shutil.copy2(img_path, dataset_dir / "val" / "images" / new_img_name)
            
            # Create label file
            label_name = f"{coin_type}_val_{i:03d}.txt"
            label_path = dataset_dir / "val" / "labels" / label_name
            
            # Create bounding box annotation
            with open(label_path, 'w') as f:
                f.write(f"{class_mapping[coin_type]} 0.5 0.5 0.8 0.8\n")
    
    # Create dataset.yaml file
    dataset_config = {
        'path': str(dataset_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': 4,  # number of classes
        'names': ['rupee_1', 'rupee_2', 'rupee_5', 'rupee_10']
    }
    
    with open('dataset.yaml', 'w') as f:
        yaml.dump(dataset_config, f)
    
    print("Dataset preparation complete!")
    print(f"Training images: {len(list((dataset_dir / 'train' / 'images').glob('*.jpg')))}")
    print(f"Validation images: {len(list((dataset_dir / 'val' / 'images').glob('*.jpg')))}")
    
    return 'dataset.yaml'

def train_model():
    """Train YOLO model"""
    print("Starting YOLO model training...")
    
    # Initialize YOLO model
    model = YOLO('yolov8n.pt')  # Use nano model for faster training
    
    # Train the model
    results = model.train(
        data='dataset.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        device='cpu',  # Use CPU since we don't have GPU
        project='coin_training',
        name='indian_coins',
        save=True,
        verbose=True
    )
    
    print("Training completed!")
    return results

def main():
    """Main training pipeline"""
    try:
        # Prepare dataset
        dataset_yaml = prepare_dataset()
        
        # Train model
        results = train_model()
        
        # Save the best model
        best_model_path = "coin_training/indian_coins/weights/best.pt"
        if os.path.exists(best_model_path):
            shutil.copy2(best_model_path, "trained_coin_model.pt")
            print(f"Best model saved as: trained_coin_model.pt")
        
        print("Training pipeline completed successfully!")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
