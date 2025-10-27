import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys

def load_model(model_path='skin_disease_model.h5'):
    """
    Load the trained skin disease classification model
    """
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found.")
        print("Please train the model first using 'skin_disease_classifier.py'")
        return None
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def preprocess_image(image_path, img_height=224, img_width=224):
    """
    Preprocess an image for prediction
    """
    try:
        # Load image
        img = Image.open(image_path)
        # Convert to RGB if necessary (in case of RGBA or grayscale)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        # Resize image
        img = img.resize((img_width, img_height))
        # Convert to array
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        # Expand dimensions to create batch dimension
        img_array = tf.expand_dims(img_array, 0)
        # Normalize pixel values
        img_array /= 255.0
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def predict_skin_disease(model, image_path, class_names):
    """
    Predict the skin disease for an image
    """
    # Preprocess the image
    processed_img = preprocess_image(image_path)
    if processed_img is None:
        return None, None
    
    try:
        # Make prediction
        predictions = model.predict(processed_img)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx] * 100
        
        return predicted_class, confidence
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None, None

def get_class_names():
    """
    Get class names from the training directory
    """
    train_dir = "train"
    if not os.path.exists(train_dir):
        print("Training directory not found. Using default class names.")
        # These are the class names from the dataset
        return [
            "Acne and Rosacea Photos",
            "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
            "Atopic Dermatitis Photos",
            "Bullous Disease Photos",
            "Cellulitis Impetigo and other Bacterial Infections",
            "Eczema Photos",
            "Exanthems and Drug Eruptions",
            "Hair Loss Photos Alopecia and other Hair Diseases",
            "Herpes HPV and other STDs Photos",
            "Light Diseases and Disorders of Pigmentation",
            "Lupus and other Connective Tissue diseases",
            "Melanoma Skin Cancer Nevi and Moles",
            "Nail Fungus and other Nail Disease",
            "Poison Ivy Photos and other Contact Dermatitis",
            "Psoriasis pictures Lichen Planus and related diseases",
            "Scabies Lyme Disease and other Infestations and Bites",
            "Seborrheic Keratoses and other Benign Tumors",
            "Systemic Disease",
            "Tinea Ringworm Candidiasis and other Fungal Infections",
            "Urticaria Hives",
            "Vascular Tumors",
            "Vasculitis Photos",
            "Warts Molluscum and other Viral Infections"
        ]
    
    class_names = sorted(os.listdir(train_dir))
    return class_names

def main():
    # Check if image path is provided
    if len(sys.argv) < 2:
        print("Usage: python predict_skin_disease.py <image_path>")
        print("Example: python predict_skin_disease.py my_skin_image.jpg")
        return
    
    image_path = sys.argv[1]
    
    # Check if image file exists
    if not os.path.exists(image_path):
        print(f"Image file '{image_path}' not found.")
        return
    
    # Load the trained model
    model = load_model()
    if model is None:
        return
    
    # Get class names
    class_names = get_class_names()
    
    # Predict skin disease
    predicted_class, confidence = predict_skin_disease(model, image_path, class_names)
    
    if predicted_class is not None:
        print(f"\nPrediction Results:")
        print(f"Predicted Class: {predicted_class}")
        print(f"Confidence: {confidence:.2f}%")
    else:
        print("Prediction failed.")

if __name__ == "__main__":
    main()