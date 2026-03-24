const uploadZone = document.getElementById('upload-zone');
const imageUpload = document.getElementById('image-upload');
const previewImg = document.getElementById('preview-img');
const uploadPlaceholder = document.getElementById('upload-placeholder');

const webcamBtn = document.getElementById('webcam-btn');
const webcamVideo = document.getElementById('webcam-video');
const webcamCanvas = document.getElementById('webcam-canvas');
const captureBtn = document.getElementById('capture-btn');

const resultsGrid = document.getElementById('results-grid');
const heatmapImg = document.getElementById('heatmap-img');
const gtResultImg = document.getElementById('gt-result-img');
const loader = document.getElementById('loader');
const emptyState = document.getElementById('empty-state');
const metricsCard = document.getElementById('metrics-card');
const decisionBadge = document.getElementById('decision-badge');
const scoreVal = document.getElementById('score-val');

let webcamStream = null;

// File Upload Events
uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.style.borderColor = '#38bdf8'; });
uploadZone.addEventListener('dragleave', () => { uploadZone.style.borderColor = ''; });
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault(); uploadZone.style.borderColor = '';
    if (e.dataTransfer.files.length) { 
        imageUpload.files = e.dataTransfer.files; 
        handleProcess(imageUpload.files[0]); 
    }
});

uploadZone.addEventListener('click', (e) => {
    if(e.target === webcamBtn || e.target === captureBtn) return;
    if(webcamStream) return; // Don't allow click upload while webcam is active
    imageUpload.click();
});
imageUpload.addEventListener('change', () => handleProcess(imageUpload.files[0]));


// Webcam Events
webcamBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
        webcamVideo.srcObject = webcamStream;
        webcamVideo.style.display = 'block';
        captureBtn.style.display = 'block';
        uploadPlaceholder.style.display = 'none';
        previewImg.style.display = 'none';
    } catch (err) {
        alert("Webcam access denied or not available. " + err);
    }
});

captureBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    if (!webcamStream) return;
    
    // Draw current frame to canvas
    webcamCanvas.width = webcamVideo.videoWidth;
    webcamCanvas.height = webcamVideo.videoHeight;
    const ctx = webcamCanvas.getContext('2d');
    ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
    
    // Convert to Blob
    webcamCanvas.toBlob(blob => {
        // Stop Stream
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
        webcamVideo.style.display = 'none';
        captureBtn.style.display = 'none';
        
        // Show static preview
        const fileUrl = URL.createObjectURL(blob);
        previewImg.src = fileUrl;
        previewImg.style.display = 'block';
        
        handleProcess(blob);
    }, 'image/jpeg', 0.95);
});


async function handleProcess(fileOrBlob) {
    if (!fileOrBlob) return;

    // Show Preview if dropped or uploaded from file
    if(fileOrBlob.name) {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewImg.style.display = 'block';
            uploadPlaceholder.style.display = 'none';
        };
        reader.readAsDataURL(fileOrBlob);
    }

    // Reset Result UI
    emptyState.style.display = 'none';
    resultsGrid.style.display = 'none';
    metricsCard.style.display = 'none';
    loader.style.display = 'flex';

    const formData = new FormData();
    formData.append('file', fileOrBlob, 'upload.jpg');

    try {
        const res = await fetch('https://pranayr710-defect-api.hf.space/api/inspect', { method: 'POST', body: formData });
        const data = await res.json();

        if (data.error) {
            alert("Model Error: " + data.error);
            loader.style.display = 'none';
            emptyState.style.display = 'block';
            return;
        }

        // Hide Loader
        loader.style.display = 'none';

        // Display Heatmap
        heatmapImg.src = data.heatmap;
        heatmapImg.style.display = 'block';
        
        // Display AI Generated Binary Mask
        if (data.binary_mask) {
            gtResultImg.src = data.binary_mask;
            gtResultImg.style.display = 'block';
        }

        resultsGrid.style.display = 'grid';

        // Display Metrics
        metricsCard.style.display = 'flex';
        
        const isDefect = data.decision !== 'NORMAL';
        decisionBadge.textContent = isDefect ? 'DEFECTIVE' : 'NORMAL';
        decisionBadge.className = 'badge-status ' + (isDefect ? 'defective' : 'normal');
        
        scoreVal.textContent = data.score.toFixed(4) + ` / Threshold: ${data.threshold.toFixed(4)}`;

    } catch (err) {
        alert("Wait a moment! The Hugging Face backend is starting up or disconnected. Check progress here: https://huggingface.co/spaces/pranayr710/defect-api");
        loader.style.display = 'none';
        emptyState.style.display = 'block';
    }
}
