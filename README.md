# Skin Disease Classifier

This project implements a machine learning model to classify skin diseases from images using deep learning techniques.

## Dataset

The model is trained on a comprehensive dataset of skin disease images organized into 23 categories:

1. Acne and Rosacea Photos
2. Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions
3. Atopic Dermatitis Photos
4. Bullous Disease Photos
5. Cellulitis Impetigo and other Bacterial Infections
6. Eczema Photos
7. Exanthems and Drug Eruptions
8. Hair Loss Photos Alopecia and other Hair Diseases
9. Herpes HPV and other STDs Photos
10. Light Diseases and Disorders of Pigmentation
11. Lupus and other Connective Tissue diseases
12. Melanoma Skin Cancer Nevi and Moles
13. Nail Fungus and other Nail Disease
14. Poison Ivy Photos and other Contact Dermatitis
15. Psoriasis pictures Lichen Planus and related diseases
16. Scabies Lyme Disease and other Infestations and Bites
17. Seborrheic Keratoses and other Benign Tumors
18. Systemic Disease
19. Tinea Ringworm Candidiasis and other Fungal Infections
20. Urticaria Hives
21. Vascular Tumors
22. Vasculitis Photos
23. Warts Molluscum and other Viral Infections

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

To train the skin disease classifier:

```bash
python skin_disease_classifier.py
```

This script will:
1. Load and preprocess the training data
2. Build a deep learning model using transfer learning with MobileNetV2
3. Train the model on the skin disease dataset
4. Evaluate the model on the test set
5. Generate performance metrics and visualizations
6. Save the trained model as `skin_disease_model.h5`

### Making Predictions

After training, you can use the model to classify new skin images:

```bash
python predict_skin_disease.py path/to/your/skin/image.jpg
```

### Web Interface

For a user-friendly interface, open `skin_analysis.html` in a web browser. This interface allows you to:
1. Upload skin images via drag-and-drop or file selection
2. View the uploaded image
3. Analyze the image to detect potential skin conditions
4. View results with confidence percentages

### API Server

To expose the model as a REST API:

```bash
python api_server.py
```

The API will be available at `http://localhost:5000`. See `API_DOCUMENTATION.md` for detailed API usage.

## Model Architecture

The model uses transfer learning with MobileNetV2 as the base model:
- Base model: MobileNetV2 (pre-trained on ImageNet)
- Custom top layers: Global Average Pooling + Dropout + Dense layer
- Output: 23 classes with softmax activation
- Loss function: Categorical Crossentropy
- Optimizer: Adam

## Performance

The model includes:
- Training/validation accuracy and loss plots
- Confusion matrix visualization
- Detailed classification report

## Files

- `skin_disease_classifier.py`: Main training script
- `predict_skin_disease.py`: Inference script for classifying new images
- `requirements.txt`: Required Python packages
- `skin_analysis.html`: Web interface for skin disease analysis
- `skin_analysis.css`: Styling for the web interface
- `skin_analysis.js`: Functionality for the web interface
- `api_server.py`: REST API server for the model
- `api_client_example.py`: Example client for the API
- `API_DOCUMENTATION.md`: Detailed API documentation
- `skin_disease_model.h5`: Trained model (generated after training)
- `training_history.png`: Training/validation curves (generated after training)
- `confusion_matrix.png`: Confusion matrix visualization (generated after training)

## Notes

- The model uses data augmentation to improve generalization
- Early stopping and learning rate reduction are implemented to prevent overfitting
- The model is designed for educational and research purposes only
- This is not a substitute for professional medical diagnosis