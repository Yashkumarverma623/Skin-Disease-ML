import os
import io
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
from werkzeug.utils import secure_filename
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = 'skin_disease_model_improved.h5'
FALLBACK_MODEL_PATH = 'skin_disease_model.h5'
IMG_HEIGHT = 224
IMG_WIDTH = 224
model = None

# Class names (must match training order)
CLASS_NAMES = [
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

def load_model():
    """Load the trained model with error handling"""
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            logger.info(f"Model loaded successfully from {MODEL_PATH}")
            return True
        elif os.path.exists('skin_disease_model.h5'):
            model = tf.keras.models.load_model('skin_disease_model.h5')
            logger.info("Loaded fallback model: skin_disease_model.h5")
            return True
        else:
            logger.error(f"Model file not found. Please train the model first.")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image):
    """Preprocess image for model prediction with enhanced error handling"""
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
        
        # Convert to array and normalize
        image_array = tf.keras.preprocessing.image.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)
        image_array = image_array / 255.0
        
        return image_array
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        return None

def get_top_predictions(predictions, top_k=5):
    """Get top K predictions with confidence scores"""
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    top_predictions = []
    
    for idx in top_indices:
        top_predictions.append({
            'class': CLASS_NAMES[idx],
            'confidence': float(predictions[0][idx]),
            'confidence_percentage': f"{predictions[0][idx] * 100:.2f}%"
        })
    
    return top_predictions

def predict_skin_disease(image):
    """Predict skin disease with enhanced analysis"""
    try:
        # Preprocess the image
        processed_image = preprocess_image(image)
        if processed_image is None:
            return None
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx])
        
        # Get top 5 predictions
        top_predictions = get_top_predictions(predictions, top_k=5)
        
        # Confidence level assessment
        if confidence >= 0.8:
            confidence_level = "High"
        elif confidence >= 0.5:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'confidence_percentage': f"{confidence * 100:.2f}%",
            'confidence_level': confidence_level,
            'top_5_predictions': top_predictions,
            'all_predictions': {
                CLASS_NAMES[i]: float(predictions[0][i]) 
                for i in range(len(CLASS_NAMES))
            },
            'recommendation': get_recommendation(confidence)
        }
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return None

def get_recommendation(confidence):
    """Provide recommendation based on confidence level"""
    if confidence >= 0.8:
        return "High confidence prediction. However, always consult a healthcare professional for medical advice."
    elif confidence >= 0.5:
        return "Moderate confidence. Consider the top predictions and consult a dermatologist for accurate diagnosis."
    else:
        return "Low confidence prediction. Please consult a healthcare professional for proper diagnosis."

@app.route('/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'num_classes': len(CLASS_NAMES),
        'image_size': f"{IMG_WIDTH}x{IMG_HEIGHT}",
        'api_version': '2.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint with enhanced error handling"""
    try:
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided',
                'message': 'Please upload an image file with key "image"'
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                'error': 'No image file selected',
                'message': 'Please select a valid image file'
            }), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                'error': 'Invalid file type',
                'message': f'Allowed types: {", ".join(ALLOWED_EXTENSIONS)}',
                'received': file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'unknown'
            }), 400
        
        # Read and process the image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Validate image
        if image.width < 50 or image.height < 50:
            return jsonify({
                'error': 'Image too small',
                'message': 'Image must be at least 50x50 pixels'
            }), 400
        
        # Make prediction
        result = predict_skin_disease(image)
        
        if result is None:
            return jsonify({
                'error': 'Prediction failed',
                'message': 'Unable to process the image. Please try with a different image.'
            }), 500
        
        result['status'] = 'success'
        result['image_info'] = {
            'original_size': f"{image.width}x{image.height}",
            'format': image.format,
            'mode': image.mode
        }
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in prediction endpoint: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500

@app.route('/predict_base64', methods=['POST'])
def predict_base64():
    """Prediction endpoint for base64 encoded images"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'error': 'No image data provided',
                'message': 'Please provide base64 encoded image in "image" field'
            }), 400
        
        # Decode base64 image
        import base64
        try:
            # Remove data URL prefix if present
            image_data = data['image']
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            return jsonify({
                'error': 'Invalid base64 image',
                'message': str(e)
            }), 400
        
        # Validate image
        if image.width < 50 or image.height < 50:
            return jsonify({
                'error': 'Image too small',
                'message': 'Image must be at least 50x50 pixels'
            }), 400
        
        # Make prediction
        result = predict_skin_disease(image)
        
        if result is None:
            return jsonify({
                'error': 'Prediction failed',
                'message': 'Unable to process the image'
            }), 500
        
        result['status'] = 'success'
        result['image_info'] = {
            'original_size': f"{image.width}x{image.height}",
            'format': image.format,
            'mode': image.mode
        }
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in base64 prediction endpoint: {str(e)}")
        return jsonify({
            'error': 'Internal server error',
            'message': str(e)
        }), 500

@app.route('/classes', methods=['GET'])
def get_classes():
    """Get list of all skin disease classes"""
    return jsonify({
        'classes': CLASS_NAMES,
        'count': len(CLASS_NAMES),
        'categories': {
            'infectious': [
                'Cellulitis Impetigo and other Bacterial Infections',
                'Herpes HPV and other STDs Photos',
                'Tinea Ringworm Candidiasis and other Fungal Infections',
                'Warts Molluscum and other Viral Infections'
            ],
            'inflammatory': [
                'Acne and Rosacea Photos',
                'Atopic Dermatitis Photos',
                'Eczema Photos',
                'Psoriasis pictures Lichen Planus and related diseases'
            ],
            'tumors': [
                'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions',
                'Melanoma Skin Cancer Nevi and Moles',
                'Seborrheic Keratoses and other Benign Tumors',
                'Vascular Tumors'
            ]
        }
    })

@app.route('/model_info', methods=['GET'])
def get_model_info():
    """Get detailed model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_name': 'Improved Skin Disease Classifier',
        'architecture': 'EfficientNetB3 with custom classifier',
        'input_size': f"{IMG_WIDTH}x{IMG_HEIGHT}x3",
        'num_classes': len(CLASS_NAMES),
        'total_parameters': model.count_params() if hasattr(model, 'count_params') else 'N/A',
        'features': [
            'Two-phase training (freeze + fine-tune)',
            'Enhanced data augmentation',
            'Class weight balancing',
            'Advanced regularization',
            'Top-K predictions',
            'Confidence level assessment'
        ]
    })

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'error': 'File too large',
        'message': 'Maximum file size is 16MB'
    }), 413

if __name__ == '__main__':
    print("="*60)
    print("Improved Skin Disease Classification API Server")
    print("="*60)
    
    # Load the model
    if load_model():
        print("\nEndpoints:")
        print("  - GET  /health       : Health check")
        print("  - GET  /classes      : List all disease classes")
        print("  - GET  /model_info   : Model information")
        print("  - POST /predict      : Predict from image file")
        print("  - POST /predict_base64 : Predict from base64 image")
        print("\n" + "="*60)
        print("Starting server on http://0.0.0.0:5000")
        print("="*60)
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        logger.error("Failed to load model. Exiting.")
        print("\nPlease train the model first using improved_classifier.py")