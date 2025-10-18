# Coin Identifier Application

A web application that identifies Indian currency coins. At runtime it first tries to load a trained scikit-learn classifier (RandomForest) from `coin_classifier.pkl` + `class_mapping.pkl`; if unavailable, it falls back to a heuristic computer-vision analysis. The UI supports both file upload and webcam capture with confidence scoring.

## Features

- 🪙 **Coin Detection**: Identifies Indian currency coins using a trained classifier or a CV heuristic fallback
- 📷 **Multiple Input Methods**: Upload images or capture from webcam
- 🎯 **Confidence Scoring**: Shows detection confidence with visual indicators
- 📱 **Responsive Design**: Works on desktop and mobile devices
- ⚡ **Real-time Processing**: Fast prediction without page reloads
- 🎨 **Modern UI**: Beautiful and intuitive user interface

## Technology Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Model (runtime)**: RandomForest (scikit-learn) features over OpenCV/PIL
- **Fallback**: Heuristic CV analysis when the classifier isn't available
- **Image Processing**: OpenCV, PIL (Pillow)
- **Optional training**: Ultralytics YOLO for object detection (see `train_model.py`), not required to run the app

## Prerequisites

- Python 3.8 or higher
- Webcam (optional, for live capture)
- Modern web browser with JavaScript enabled

## Installation

1. **Clone or download the project**
   ```bash
   cd /path/to/your/project
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. (Recommended) Train or provide a classifier
   - Option A: Provide the trained artifacts `coin_classifier.pkl` and `class_mapping.pkl` in project root
   - Option B: Train on your dataset by running `python train_classifier.py` (expects `indian_coins_dataset/...`) and it will produce those two files
   - Note: YOLO weights (`best.pt`) are only used by `train_model.py` and are not required to run the web app

## Usage

1. **Start the Flask application**
   ```bash
   python app.py
   ```

2. **Open your web browser**
   - Navigate to `http://localhost:8080`
   - The application will automatically try to load the trained classifier, otherwise runs in CV-fallback mode

3. **Identify coins**
   - **Upload Image**: Drag and drop an image or click to browse
   - **Webcam Capture**: Click "Start Camera" to enable webcam, then "Capture" to take a photo
   - **Predict**: Click "Identify Coin" to analyze the image
   - **View Results**: See the detected coin type and confidence score

## API Endpoints

### `GET /`
Serves the main application page.

### `POST /predict`
Accepts image data and returns coin detection results.

**Request Formats:**
- **File Upload**: `multipart/form-data` with `image` field
- **Base64**: JSON with `image` field containing base64-encoded image

**Response Format:**
```json
{
  "coin_type": "1 Rupee",
  "confidence": 0.95,
  "detections": [
    {
      "coin_type": "1 Rupee",
      "confidence": 0.95,
      "bbox": {
        "x1": 100.0,
        "y1": 150.0,
        "x2": 200.0,
        "y2": 250.0
      }
    }
  ]
}
```

### `GET /health`
Health check endpoint that returns application status.

## File Structure

```
Coin/
├── app.py                 # Flask backend application
├── best.pt               # Optional: YOLO weights (not required at runtime)
├── coin_classifier.pkl   # Trained RandomForest classifier (created by train_classifier.py)
├── class_mapping.pkl     # Mapping dict for classes (created by train_classifier.py)
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html       # Main HTML template
├── static/
│   ├── style.css        # CSS styles
│   └── script.js        # JavaScript functionality
└── README.md            # This file
```

## Configuration

### Model Loading
On startup, the app tries to load the scikit-learn classifier artifacts. If they are missing or fail to load, it gracefully falls back to heuristic CV analysis so you can still try the UI.

### File Size Limits
- Maximum file size: 16MB
- Supported formats: JPEG, PNG, GIF, BMP, WebP

### Webcam Settings
- Default resolution: 640x480
- Fallback to available camera settings if ideal resolution not supported

## Troubleshooting

### Common Issues

1. **Model not loading**
   - Ensure `best.pt` file exists in the project root
   - Check file permissions
   - Verify PyTorch installation

2. **Webcam not working**
   - Check browser permissions for camera access
   - Ensure HTTPS is used (required for webcam in most browsers)
   - Try refreshing the page

3. **Prediction errors**
   - Check image format and size
   - Ensure image contains visible coins
   - Verify network connection

4. **Dependencies issues**
   - Update pip: `pip install --upgrade pip`
   - Reinstall requirements: `pip install -r requirements.txt --force-reinstall`

### Browser Compatibility

- **Chrome**: Full support (recommended)
- **Firefox**: Full support
- **Safari**: Full support
- **Edge**: Full support
- **Mobile browsers**: Limited webcam support

## Development

### Running in Development Mode
```bash
python app.py
```
The application runs with debug mode enabled by default.

### Production Deployment
For production deployment:
1. Set `debug=False` in `app.py`
2. Use a production WSGI server like Gunicorn
3. Configure proper security headers
4. Use HTTPS for webcam functionality

### Model Training Options
You have two independent paths:

1) Classical ML classifier (used at runtime)
   - Use `train_classifier.py` to extract features and train a RandomForest. It outputs `coin_classifier.pkl` and `class_mapping.pkl` which the app loads.

2) YOLO object detector (optional, for experimentation)
   - `train_model.py` prepares a YOLO dataset from `indian_coins_dataset` and trains with Ultralytics. This is optional and not wired into the Flask app by default.

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## Support

For support and questions:
- Check the troubleshooting section above
- Review the browser console for JavaScript errors
- Check the Flask application logs for backend errors
- Ensure all dependencies are properly installed
