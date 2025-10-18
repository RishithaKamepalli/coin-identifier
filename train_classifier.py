#!/usr/bin/env python3
"""
Train a coin classifier using computer vision features from the
indian_coins_dataset.
"""
import os
import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
from feature_extraction import extract_features_from_path


def extract_features(image_path):
    """Delegate to shared extractor (fixed-size, no size leakage)."""
    return extract_features_from_path(image_path)


def load_dataset():
    """Load the coin dataset and extract features"""
    print("Loading dataset and extracting features...")
    
    # Define class mapping
    class_mapping = {
        'rupee_1': 0,
        'rupee_2': 1,
        'rupee_5': 2,
        'rupee_10': 3
    }
    
    coin_types = ['rupee_1', 'rupee_2', 'rupee_5', 'rupee_10']
    
    X = []  # features
    y = []  # labels
    
    for coin_type in coin_types:
        source_dir = Path(f"indian_coins_dataset/{coin_type}")
        if not source_dir.exists():
            print(f"Warning: {source_dir} not found, skipping...")
            continue
            
        images = (
            list(source_dir.glob("*.JPG")) + list(source_dir.glob("*.jpg"))
        )
        print(f"Processing {len(images)} images for {coin_type}")
        
        for img_path in images:
            features = extract_features(img_path)
            if features is not None:
                X.append(features)
                y.append(class_mapping[coin_type])
    
    return np.array(X), np.array(y), class_mapping


def train_classifier():
    """Train the coin classifier"""
    print("Training coin classifier...")
    
    # Load dataset
    X, y, class_mapping = load_dataset()
    
    if len(X) == 0:
        print("No features extracted! Check your dataset.")
        return None
    
    print(f"Extracted features from {len(X)} images")
    print(f"Feature vector size: {X.shape[1]}")
    
    # Report class distribution
    unique, counts = np.unique(y, return_counts=True)
    inv_map = {v: k for k, v in class_mapping.items()}
    print("Class distribution:")
    for u, c in zip(unique, counts):
        print(f"  {inv_map.get(int(u), u)}: {int(c)}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train Random Forest classifier
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.3f}")
    
    # Print classification report
    class_names = list(class_mapping.keys())
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Save the model
    model_path = "coin_classifier.pkl"
    joblib.dump(clf, model_path)
    
    # Save class mapping
    mapping_path = "class_mapping.pkl"
    with open(mapping_path, 'wb') as f:
        pickle.dump(class_mapping, f)
    
    print(f"Model saved as: {model_path}")
    print(f"Class mapping saved as: {mapping_path}")
    
    return clf, class_mapping


def main():
    """Main training pipeline"""
    try:
        # Train classifier
        clf, class_mapping = train_classifier()
        
        if clf is not None:
            print("Training completed successfully!")
            
            # Test with a sample
            print("\nTesting with sample images...")
            test_images = []
            for coin_type in ['rupee_1', 'rupee_2', 'rupee_5', 'rupee_10']:
                source_dir = Path(f"indian_coins_dataset/{coin_type}")
                if source_dir.exists():
                    images = (
                        list(source_dir.glob("*.JPG"))
                        + list(source_dir.glob("*.jpg"))
                    )
                    if images:
                        test_images.append((images[0], coin_type))
            
            for img_path, true_label in test_images:
                features = extract_features(img_path)
                if features is not None:
                    prediction = clf.predict([features])[0]
                    keys = list(class_mapping.keys())
                    values = list(class_mapping.values())
                    predicted_label = keys[values.index(prediction)]
                    print(
                        f"Image: {img_path.name}, True: {true_label}, "
                        f"Predicted: {predicted_label}"
                    )
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
