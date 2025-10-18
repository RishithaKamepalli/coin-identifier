// Global variables
let webcamStream = null;
let currentImageData = null;

// DOM elements
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const webcam = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const resultSection = document.getElementById('resultSection');
const resultDisplay = document.getElementById('resultDisplay');
const loading = document.getElementById('loading');

// Buttons
const startWebcamBtn = document.getElementById('startWebcam');
const captureBtn = document.getElementById('captureBtn');
const stopWebcamBtn = document.getElementById('stopWebcam');
const predictBtn = document.getElementById('predictBtn');
const clearBtn = document.getElementById('clearBtn');

// Event listeners
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
});

function initializeEventListeners() {
    // File input handling
    fileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop handling
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    uploadArea.addEventListener('click', () => fileInput.click());
    
    // Webcam controls
    startWebcamBtn.addEventListener('click', startWebcam);
    captureBtn.addEventListener('click', captureFromWebcam);
    stopWebcamBtn.addEventListener('click', stopWebcam);
    
    // Action buttons
    predictBtn.addEventListener('click', predictCoin);
    clearBtn.addEventListener('click', clearAll);
}

// File handling functions
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
        displayImagePreview(file);
    }
}

function handleDragOver(event) {
    event.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
    
    const files = event.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('image/')) {
        displayImagePreview(files[0]);
    }
}

function displayImagePreview(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        previewImage.src = e.target.result;
        previewSection.style.display = 'block';
        resultSection.style.display = 'none';
        currentImageData = file;
    };
    reader.readAsDataURL(file);
}

// Webcam functions
async function startWebcam() {
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 640 },
                height: { ideal: 480 }
            } 
        });
        
        webcam.srcObject = webcamStream;
        
        startWebcamBtn.disabled = true;
        captureBtn.disabled = false;
        stopWebcamBtn.disabled = false;
        
        showNotification('Camera started successfully!', 'success');
    } catch (error) {
        console.error('Error accessing webcam:', error);
        showNotification('Failed to access camera. Please check permissions.', 'error');
    }
}

function captureFromWebcam() {
    if (!webcamStream) return;
    
    const context = canvas.getContext('2d');
    canvas.width = webcam.videoWidth;
    canvas.height = webcam.videoHeight;
    
    context.drawImage(webcam, 0, 0);
    
    canvas.toBlob(function(blob) {
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            previewSection.style.display = 'block';
            resultSection.style.display = 'none';
            currentImageData = e.target.result;
        };
        reader.readAsDataURL(blob);
    }, 'image/jpeg', 0.8);
    
    showNotification('Image captured successfully!', 'success');
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
        webcam.srcObject = null;
        
        startWebcamBtn.disabled = false;
        captureBtn.disabled = true;
        stopWebcamBtn.disabled = true;
        
        showNotification('Camera stopped.', 'info');
    }
}

// Prediction function
async function predictCoin() {
    if (!currentImageData) {
        showNotification('Please select or capture an image first.', 'error');
        return;
    }
    
    showLoading(true);
    resultSection.style.display = 'block';
    
    try {
        const formData = new FormData();
        
        if (currentImageData instanceof File) {
            formData.append('image', currentImageData);
        } else {
            // Handle base64 data
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    image: currentImageData
                })
            });
            
            const result = await response.json();
            displayResults(result);
            return;
        }
        
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        displayResults(result);
        
    } catch (error) {
        console.error('Prediction error:', error);
        showNotification('Failed to process image. Please try again.', 'error');
        displayResults({ error: 'Network error occurred' });
    } finally {
        showLoading(false);
    }
}

function displayResults(result) {
    resultDisplay.innerHTML = '';
    
    if (result.error) {
        resultDisplay.innerHTML = `
            <div class="error-message">
                <strong>Error:</strong> ${result.error}
            </div>
        `;
        return;
    }

    // Surface warnings (e.g., model/feature mismatch fallback)
    if (result.warning) {
        showNotification(result.warning, 'warning');
        resultDisplay.innerHTML += `
            <div class="result-item" style="border-left-color: #ffc107; background: #fff3cd;">
                <div class="coin-type">⚠️ Notice</div>
                <div class="confidence">${result.warning}</div>
            </div>
        `;
    }
    
    if (result.detections && result.detections.length > 0) {
        result.detections.forEach((detection, index) => {
            const confidencePercentage = (detection.confidence * 100).toFixed(1);
            const confidenceColor = getConfidenceColor(detection.confidence);
            
            resultDisplay.innerHTML += `
                <div class="result-item">
                    <div class="coin-type">${detection.coin_type}</div>
                    <div class="confidence">Confidence: ${confidencePercentage}%</div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${confidencePercentage}%; background-color: ${confidenceColor};"></div>
                    </div>
                </div>
            `;
        });
        
        // Highlight the best detection
        if (result.coin_type && result.confidence) {
            const bestConfidence = (result.confidence * 100).toFixed(1);
            resultDisplay.innerHTML = `
                <div class="result-item" style="border-left-color: #28a745; background: #d4edda;">
                    <div class="coin-type">🎯 Best Match: ${result.coin_type}</div>
                    <div class="confidence">Confidence: ${bestConfidence}%</div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${bestConfidence}%; background-color: #28a745;"></div>
                    </div>
                </div>
            ` + resultDisplay.innerHTML;
        }
        
        showNotification('Coin identification completed!', 'success');
    } else {
        resultDisplay.innerHTML = `
            <div class="result-item">
                <div class="coin-type">No coins detected</div>
                <div class="confidence">Please try with a clearer image</div>
            </div>
        `;
        showNotification('No coins detected in the image.', 'warning');
    }
}

function getConfidenceColor(confidence) {
    if (confidence >= 0.8) return '#28a745'; // Green
    if (confidence >= 0.6) return '#ffc107'; // Yellow
    return '#dc3545'; // Red
}

function showLoading(show) {
    loading.style.display = show ? 'block' : 'none';
    predictBtn.disabled = show;
}

function clearAll() {
    // Clear file input
    fileInput.value = '';
    
    // Hide sections
    previewSection.style.display = 'none';
    resultSection.style.display = 'none';
    
    // Clear image data
    currentImageData = null;
    
    // Stop webcam if running
    stopWebcam();
    
    showNotification('Cleared successfully!', 'info');
}

// Notification system
function showNotification(message, type = 'info') {
    // Remove existing notifications
    const existingNotifications = document.querySelectorAll('.notification');
    existingNotifications.forEach(notification => notification.remove());
    
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    // Add styles
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 20px;
        border-radius: 10px;
        color: white;
        font-weight: bold;
        z-index: 1000;
        animation: slideIn 0.3s ease;
        max-width: 300px;
        word-wrap: break-word;
    `;
    
    // Set background color based on type
    const colors = {
        success: '#28a745',
        error: '#dc3545',
        warning: '#ffc107',
        info: '#17a2b8'
    };
    notification.style.backgroundColor = colors[type] || colors.info;
    
    document.body.appendChild(notification);
    
    // Auto remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// Add CSS animations for notifications
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);

// Handle page visibility change to stop webcam when tab is not active
document.addEventListener('visibilitychange', function() {
    if (document.hidden && webcamStream) {
        stopWebcam();
    }
});

// Cleanup on page unload
window.addEventListener('beforeunload', function() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
    }
});
