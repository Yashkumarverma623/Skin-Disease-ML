# Skin Disease Classification API Documentation

This API exposes a trained machine learning model for skin disease classification. It accepts image uploads, processes them using the trained model, and returns the predicted skin disease class along with confidence scores.

## Base URL

```
http://localhost:5000
```

## Endpoints

### 1. Health Check

Check if the API is running and the model is loaded.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### 2. Get Classes

Retrieve the list of all skin disease classes the model can predict.

**Endpoint:** `GET /classes`

**Response:**
```json
{
  "classes": [
    "Acne and Rosacea Photos",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions",
    // ... other classes
  ],
  "count": 23
}
```

### 3. Predict from File

Predict skin disease from an uploaded image file.

**Endpoint:** `POST /predict`

**Request:**
- Content-Type: `multipart/form-data`
- Body: Form data with key `image` containing the image file

**Response:**
```json
{
  "status": "success",
  "predicted_class": "Acne and Rosacea Photos",
  "confidence": 0.9567,
  "all_predictions": {
    "Acne and Rosacea Photos": 0.9567,
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions": 0.0123,
    // ... other classes with their confidence scores
  }
}
```

### 4. Predict from Base64

Predict skin disease from a base64 encoded image.

**Endpoint:** `POST /predict_base64`

**Request:**
- Content-Type: `application/json`
- Body:
```json
{
  "image": "base64_encoded_image_string"
}
```

**Response:**
```json
{
  "status": "success",
  "predicted_class": "Acne and Rosacea Photos",
  "confidence": 0.9567,
  "all_predictions": {
    "Acne and Rosacea Photos": 0.9567,
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions": 0.0123,
    // ... other classes with their confidence scores
  }
}
```

## Error Responses

All error responses follow this format:

```json
{
  "error": "Error description"
}
```

Common HTTP status codes:
- `400`: Bad Request (missing file, invalid file type, etc.)
- `500`: Internal Server Error (model loading failed, prediction error, etc.)

## Supported Image Formats

- PNG
- JPG/JPEG
- GIF

## Setup and Deployment

### Prerequisites

1. Python 3.7+
2. Required Python packages (install with `pip install -r requirements.txt`)

### Running the API Server

1. Ensure the trained model file `skin_disease_model.h5` is in the same directory
2. Run the server:
   ```bash
   python api_server.py
   ```
3. The API will be available at `http://localhost:5000`

### Deployment

For production deployment, consider using:
- Gunicorn: `gunicorn -w 4 -b 0.0.0.0:5000 api_server:app`
- Docker containerization
- Cloud platforms (AWS, Google Cloud, Azure)

## Example Usage

### Python Client

```python
import requests

# Predict from file
with open('skin_image.jpg', 'rb') as f:
    files = {'image': f}
    response = requests.post('http://localhost:5000/predict', files=files)
    result = response.json()
    print(f"Predicted: {result['predicted_class']} (Confidence: {result['confidence']:.2%})")
```

### cURL

```bash
# Health check
curl http://localhost:5000/health

# Predict from file
curl -X POST -F "image=@skin_image.jpg" http://localhost:5000/predict

# Get classes
curl http://localhost:5000/classes
```

### JavaScript (Fetch API)

```javascript
// Predict from base64
const imageFile = document.querySelector('input[type="file"]').files[0];
const reader = new FileReader();

reader.onload = function(e) {
    const base64Image = e.target.result.split(',')[1];
    
    fetch('http://localhost:5000/predict_base64', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({image: base64Image})
    })
    .then(response => response.json())
    .then(data => {
        console.log(`Predicted: ${data.predicted_class} (Confidence: ${(data.confidence * 100).toFixed(2)}%)`);
    });
};

reader.readAsDataURL(imageFile);
```

## Notes

- The model was trained on 23 different skin disease categories
- Predictions include confidence scores for all classes
- This API is for demonstration purposes only and should not be used for medical diagnosis
- For production use, consider adding authentication, rate limiting, and input validation