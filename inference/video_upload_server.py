#!/usr/bin/env python3
"""
Simple Web Interface for Video Upload and Inference
Run this script and access via web browser to upload videos
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime
import threading
import time

# Try to import Flask, provide instructions if not available
try:
    from flask import Flask, render_template_string, request, jsonify, send_from_directory
    from werkzeug.utils import secure_filename
except ImportError:
    print("=" * 60)
    print("Flask is required for web interface")
    print("=" * 60)
    print("Install with: pip3 install flask")
    print("Or use command-line interface: video_inference.py")
    sys.exit(1)

# Add parent directory to path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_script_dir)
sys.path.insert(0, _parent_dir)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output_videos'
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Store processing status
processing_status = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def process_video_async(video_path, engine_path, conf_threshold, job_id):
    """Process video in background thread"""
    try:
        processing_status[job_id]['status'] = 'processing'
        processing_status[job_id]['message'] = 'Starting inference...'
        
        # Generate output path
        video_name = Path(video_path).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{video_name}_annotated_{timestamp}.mp4")
        
        # Run video inference
        cmd = [
            sys.executable,
            os.path.join(_script_dir, 'video_inference.py'),
            '--video', video_path,
            '--engine', engine_path,
            '--conf', str(conf_threshold),
            '--output', output_path,
            '--json'
        ]
        
        processing_status[job_id]['message'] = 'Running inference...'
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if result.returncode == 0:
            processing_status[job_id]['status'] = 'completed'
            processing_status[job_id]['message'] = 'Processing completed successfully!'
            processing_status[job_id]['output_video'] = output_path
            processing_status[job_id]['output_json'] = output_path.replace('.mp4', '_detections.json')
        else:
            processing_status[job_id]['status'] = 'error'
            processing_status[job_id]['message'] = f'Error: {result.stderr[:200]}'
    
    except subprocess.TimeoutExpired:
        processing_status[job_id]['status'] = 'error'
        processing_status[job_id]['message'] = 'Processing timeout (exceeded 1 hour)'
    except Exception as e:
        processing_status[job_id]['status'] = 'error'
        processing_status[job_id]['message'] = f'Error: {str(e)}'


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Fabric Defect Detection - Video Upload</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 50px auto;
            padding: 20px;
            background: #f5f5f5;
        }
        .container {
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            text-align: center;
        }
        .upload-area {
            border: 2px dashed #ccc;
            border-radius: 10px;
            padding: 40px;
            text-align: center;
            margin: 20px 0;
            background: #fafafa;
        }
        .upload-area.dragover {
            border-color: #4CAF50;
            background: #e8f5e9;
        }
        input[type="file"] {
            margin: 10px 0;
        }
        button {
            background: #4CAF50;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            margin: 10px 5px;
        }
        button:hover {
            background: #45a049;
        }
        button:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .status {
            margin: 20px 0;
            padding: 15px;
            border-radius: 5px;
            display: none;
        }
        .status.processing {
            background: #fff3cd;
            border: 1px solid #ffc107;
            display: block;
        }
        .status.completed {
            background: #d4edda;
            border: 1px solid #28a745;
            display: block;
        }
        .status.error {
            background: #f8d7da;
            border: 1px solid #dc3545;
            display: block;
        }
        .progress {
            width: 100%;
            height: 20px;
            background: #f0f0f0;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        .progress-bar {
            height: 100%;
            background: #4CAF50;
            width: 0%;
            transition: width 0.3s;
        }
        .download-links {
            margin-top: 20px;
        }
        .download-links a {
            display: inline-block;
            margin: 5px;
            padding: 10px 20px;
            background: #007bff;
            color: white;
            text-decoration: none;
            border-radius: 5px;
        }
        .download-links a:hover {
            background: #0056b3;
        }
        .config {
            margin: 20px 0;
            padding: 15px;
            background: #f8f9fa;
            border-radius: 5px;
        }
        .config label {
            display: block;
            margin: 10px 0 5px 0;
            font-weight: bold;
        }
        .config input {
            width: 100%;
            padding: 8px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎥 Fabric Defect Detection</h1>
        <p style="text-align: center; color: #666;">Upload a video file to detect fabric defects</p>
        
        <div class="config">
            <label>Model Engine File:</label>
            <input type="text" id="engine_path" value="models/best_model_20251118_154646.engine" placeholder="models/model.engine">
            
            <label>Confidence Threshold:</label>
            <input type="number" id="conf_threshold" value="0.3" min="0" max="1" step="0.1">
        </div>
        
        <div class="upload-area" id="uploadArea">
            <p>📁 Drag and drop video file here or click to browse</p>
            <input type="file" id="fileInput" accept="video/*" style="display: none;">
            <button onclick="document.getElementById('fileInput').click()">Choose Video File</button>
        </div>
        
        <div id="fileInfo" style="margin: 20px 0; display: none;">
            <p><strong>Selected file:</strong> <span id="fileName"></span></p>
            <p><strong>Size:</strong> <span id="fileSize"></span></p>
        </div>
        
        <div style="text-align: center;">
            <button id="uploadBtn" onclick="uploadVideo()" disabled>Upload & Process</button>
            <button onclick="checkStatus()">Refresh Status</button>
        </div>
        
        <div id="status" class="status"></div>
        
        <div id="downloadLinks" class="download-links" style="display: none;"></div>
    </div>
    
    <script>
        let currentJobId = null;
        
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        const uploadBtn = document.getElementById('uploadBtn');
        const fileInfo = document.getElementById('fileInfo');
        
        // File selection
        fileInput.addEventListener('change', function(e) {
            handleFile(e.target.files[0]);
        });
        
        // Drag and drop
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            handleFile(e.dataTransfer.files[0]);
        });
        
        uploadArea.addEventListener('click', function() {
            fileInput.click();
        });
        
        function handleFile(file) {
            if (!file) return;
            
            if (!file.type.startsWith('video/')) {
                alert('Please select a video file');
                return;
            }
            
            document.getElementById('fileName').textContent = file.name;
            document.getElementById('fileSize').textContent = formatFileSize(file.size);
            fileInfo.style.display = 'block';
            uploadBtn.disabled = false;
        }
        
        function formatFileSize(bytes) {
            if (bytes === 0) return '0 Bytes';
            const k = 1024;
            const sizes = ['Bytes', 'KB', 'MB', 'GB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
        }
        
        function uploadVideo() {
            const file = fileInput.files[0];
            if (!file) {
                alert('Please select a video file');
                return;
            }
            
            const formData = new FormData();
            formData.append('video', file);
            formData.append('engine', document.getElementById('engine_path').value);
            formData.append('conf', document.getElementById('conf_threshold').value);
            
            uploadBtn.disabled = true;
            uploadBtn.textContent = 'Uploading...';
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    currentJobId = data.job_id;
                    document.getElementById('status').className = 'status processing';
                    document.getElementById('status').textContent = 'Upload successful! Processing video...';
                    checkStatus();
                } else {
                    alert('Upload failed: ' + data.message);
                    uploadBtn.disabled = false;
                    uploadBtn.textContent = 'Upload & Process';
                }
            })
            .catch(error => {
                alert('Error: ' + error);
                uploadBtn.disabled = false;
                uploadBtn.textContent = 'Upload & Process';
            });
        }
        
        function checkStatus() {
            if (!currentJobId) return;
            
            fetch('/status/' + currentJobId)
            .then(response => response.json())
            .then(data => {
                const statusDiv = document.getElementById('status');
                statusDiv.className = 'status ' + data.status;
                statusDiv.textContent = data.message;
                
                if (data.status === 'completed') {
                    const linksDiv = document.getElementById('downloadLinks');
                    linksDiv.innerHTML = '<h3>Download Results:</h3>';
                    if (data.output_video) {
                        linksDiv.innerHTML += '<a href="/download/' + data.output_video + '">Download Annotated Video</a>';
                    }
                    if (data.output_json) {
                        linksDiv.innerHTML += '<a href="/download/' + data.output_json + '">Download Detection JSON</a>';
                    }
                    linksDiv.style.display = 'block';
                    uploadBtn.disabled = false;
                    uploadBtn.textContent = 'Upload & Process';
                } else if (data.status === 'error') {
                    uploadBtn.disabled = false;
                    uploadBtn.textContent = 'Upload & Process';
                } else {
                    // Still processing, check again in 2 seconds
                    setTimeout(checkStatus, 2000);
                }
            })
            .catch(error => {
                console.error('Status check error:', error);
            });
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        return jsonify({'success': False, 'message': 'No file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'message': 'Invalid file type'}), 400
    
    engine_path = request.form.get('engine', 'models/best_model_20251118_154646.engine')
    conf_threshold = float(request.form.get('conf', 0.3))
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{filename}"
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(video_path)
    
    # Create job ID
    job_id = f"job_{timestamp}"
    processing_status[job_id] = {
        'status': 'queued',
        'message': 'Video uploaded, queued for processing',
        'video_path': video_path,
        'engine_path': engine_path,
        'conf_threshold': conf_threshold
    }
    
    # Start processing in background thread
    thread = threading.Thread(
        target=process_video_async,
        args=(video_path, engine_path, conf_threshold, job_id)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'job_id': job_id,
        'message': 'Video uploaded successfully'
    })


@app.route('/status/<job_id>')
def get_status(job_id):
    if job_id not in processing_status:
        return jsonify({'status': 'not_found', 'message': 'Job not found'}), 404
    
    return jsonify(processing_status[job_id])


@app.route('/download/<filename>')
def download_file(filename):
    # Security: only allow downloads from output folder
    safe_filename = os.path.basename(filename)
    if safe_filename.startswith('..') or '/' in safe_filename:
        return "Invalid filename", 400
    
    # Try output folder first, then uploads
    if os.path.exists(os.path.join(app.config['OUTPUT_FOLDER'], safe_filename)):
        return send_from_directory(app.config['OUTPUT_FOLDER'], safe_filename)
    elif os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)):
        return send_from_directory(app.config['UPLOAD_FOLDER'], safe_filename)
    else:
        return "File not found", 404


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Video upload web server for fabric defect detection')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind to (default: 5000)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Fabric Defect Detection - Video Upload Server")
    print("=" * 60)
    print(f"Server starting on http://{args.host}:{args.port}")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Output folder: {app.config['OUTPUT_FOLDER']}")
    print("=" * 60)
    print("\nOpen your web browser and navigate to the URL above")
    print("Press Ctrl+C to stop the server\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()

