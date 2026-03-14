/* ============================================================
   AI Ultra Eye Disease Diagnostic System - Dashboard JavaScript
   ============================================================ */

const API_BASE = "";

// ---- State ----
let webcamStream = null;
let webcamActive = false;
let webcamInterval = null;

// ---- DOM Ready ----
document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initUpload();
    initWebcam();
    loadHistory();
    checkServerStatus();
});

// ---- Tabs ----
function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
            document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
            btn.classList.add("active");
            document.getElementById(btn.dataset.tab).classList.add("active");
        });
    });
}

// ---- Server Status ----
async function checkServerStatus() {
    try {
        const res = await fetch(`${API_BASE}/api/status`);
        const data = await res.json();
        document.getElementById("server-status").textContent = "System Online";
        document.querySelector(".status-dot").style.background = "#4caf50";
    } catch {
        document.getElementById("server-status").textContent = "System Offline";
        document.querySelector(".status-dot").style.background = "#f44336";
    }
}

// ---- Image Upload ----
function initUpload() {
    const dropZone = document.getElementById("upload-area");
    const fileInput = document.getElementById("file-input");

    dropZone.addEventListener("click", () => fileInput.click());

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
}

async function handleFileUpload(file) {
    if (!file.type.startsWith("image/")) {
        alert("Please upload an image file.");
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById("upload-preview").innerHTML = `<img src="${e.target.result}" alt="Uploaded image">`;
    };
    reader.readAsDataURL(file);

    // Analyze
    showLoading("Analyzing image...");
    const patientId = document.getElementById("patient-id").value || "";
    const formData = new FormData();
    formData.append("file", file);
    formData.append("patient_id", patientId);

    try {
        const res = await fetch(`${API_BASE}/api/predict-eyes`, {
            method: "POST",
            body: formData,
        });
        const data = await res.json();
        displayResults(data);
    } catch (err) {
        alert("Analysis failed: " + err.message);
    } finally {
        hideLoading();
    }
}

function displayResults(data) {
    const resultsSection = document.getElementById("results-section");
    resultsSection.classList.remove("hidden");

    // Left Eye
    const leftContainer = document.getElementById("left-eye-result");
    if (data.left_eye) {
        leftContainer.innerHTML = renderEyeResult("Left Eye", data.left_eye, data.left_crop_b64, data.left_heatmap_b64);
    } else {
        leftContainer.innerHTML = '<div class="image-placeholder">Left eye not detected</div>';
    }

    // Right Eye
    const rightContainer = document.getElementById("right-eye-result");
    if (data.right_eye) {
        rightContainer.innerHTML = renderEyeResult("Right Eye", data.right_eye, data.right_crop_b64, data.right_heatmap_b64);
    } else {
        rightContainer.innerHTML = '<div class="image-placeholder">Right eye not detected</div>';
    }

    // Comparison
    const compContainer = document.getElementById("comparison-result");
    if (data.comparison) {
        const cls = data.comparison.status === "match" ? "match" : "mismatch";
        compContainer.innerHTML = `<div class="comparison-banner ${cls}">${data.comparison.message}</div>`;
    } else {
        compContainer.innerHTML = "";
    }
}

function renderEyeResult(title, result, cropB64, heatmapB64) {
    const isNormal = result.disease === "Normal";
    const cardClass = isNormal ? "normal" : "disease";
    const confClass = result.confidence >= 80 ? "high" : result.confidence >= 50 ? "medium" : "low";

    let imagesHtml = "";
    if (cropB64) {
        imagesHtml += `
            <div class="image-display" id="${title.replace(' ', '-').toLowerCase()}-original">
                <img src="data:image/png;base64,${cropB64}" alt="${title}">
            </div>`;
    }
    if (heatmapB64) {
        imagesHtml += `
            <div class="image-display" id="${title.replace(' ', '-').toLowerCase()}-heatmap" style="margin-top:8px;">
                <img src="data:image/png;base64,${heatmapB64}" alt="${title} Heatmap">
            </div>
            <div style="text-align:center;font-size:0.75rem;color:#9e9e9e;margin-top:4px;">Grad-CAM Heatmap</div>`;
    }

    let predsHtml = "";
    if (result.all_predictions) {
        predsHtml = '<ul class="prediction-list">';
        const sorted = Object.entries(result.all_predictions).sort((a, b) => b[1] - a[1]);
        for (const [name, conf] of sorted) {
            predsHtml += `
                <li class="prediction-item">
                    <span class="prediction-name">${name}</span>
                    <span class="prediction-value">${conf.toFixed(1)}%</span>
                </li>`;
        }
        predsHtml += "</ul>";
    }

    return `
        <h3 style="font-size:1rem;font-weight:600;margin-bottom:12px;color:var(--primary);">${title}</h3>
        ${imagesHtml}
        <div class="result-card ${cardClass}" style="margin-top:12px;">
            <div class="result-disease">${result.disease}</div>
            <div class="result-confidence">Confidence: ${result.confidence.toFixed(1)}%</div>
            <div class="confidence-bar">
                <div class="confidence-fill ${confClass}" style="width:${result.confidence}%"></div>
            </div>
        </div>
        ${predsHtml}
    `;
}

// ---- Generate Report ----
async function generateReport() {
    const fileInput = document.getElementById("file-input");
    if (!fileInput.files || fileInput.files.length === 0) {
        alert("Please upload an image first.");
        return;
    }

    showLoading("Generating PDF report...");
    const patientId = document.getElementById("patient-id").value || "";
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("patient_id", patientId);

    try {
        const res = await fetch(`${API_BASE}/api/report`, {
            method: "POST",
            body: formData,
        });
        const data = await res.json();

        if (data.report_path) {
            const reportBtn = document.getElementById("download-report-btn");
            reportBtn.classList.remove("hidden");
            reportBtn.onclick = () => {
                window.open(`${API_BASE}/${data.report_path}`, "_blank");
            };
            alert("Report generated successfully!");
            loadHistory(); // Refresh history
        }
    } catch (err) {
        alert("Report generation failed: " + err.message);
    } finally {
        hideLoading();
    }
}

// ---- Webcam ----
function initWebcam() {
    // Buttons wired via onclick in HTML
}

async function startWebcam() {
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: "user" },
        });
        const video = document.getElementById("webcam-video");
        video.srcObject = webcamStream;
        webcamActive = true;
        document.getElementById("webcam-start-btn").classList.add("hidden");
        document.getElementById("webcam-stop-btn").classList.remove("hidden");
        document.getElementById("webcam-capture-btn").classList.remove("hidden");
        document.getElementById("webcam-overlay-text").textContent = "Camera Active";
    } catch (err) {
        alert("Cannot access webcam: " + err.message);
    }
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach((t) => t.stop());
        webcamStream = null;
    }
    webcamActive = false;
    if (webcamInterval) {
        clearInterval(webcamInterval);
        webcamInterval = null;
    }
    document.getElementById("webcam-start-btn").classList.remove("hidden");
    document.getElementById("webcam-stop-btn").classList.add("hidden");
    document.getElementById("webcam-capture-btn").classList.add("hidden");
    document.getElementById("webcam-overlay-text").textContent = "Camera Off";
}

async function captureAndAnalyze() {
    if (!webcamActive) return;

    const video = document.getElementById("webcam-video");
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
        showLoading("Analyzing webcam frame...");
        const formData = new FormData();
        formData.append("file", blob, "webcam_frame.jpg");

        try {
            const res = await fetch(`${API_BASE}/api/predict-eyes`, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();
            displayWebcamResults(data);
        } catch (err) {
            console.error("Webcam analysis error:", err);
        } finally {
            hideLoading();
        }
    }, "image/jpeg", 0.9);
}

function startContinuousAnalysis() {
    if (webcamInterval) {
        clearInterval(webcamInterval);
        webcamInterval = null;
        document.getElementById("webcam-continuous-btn").textContent = "Start Continuous";
        return;
    }
    webcamInterval = setInterval(captureAndAnalyze, 3000);
    document.getElementById("webcam-continuous-btn").textContent = "Stop Continuous";
}

function displayWebcamResults(data) {
    const container = document.getElementById("webcam-results");

    let html = "";

    if (data.left_eye) {
        const isNormal = data.left_eye.disease === "Normal";
        html += `
            <div class="result-card ${isNormal ? 'normal' : 'disease'}" style="margin-bottom:8px;">
                <div class="result-disease">Left: ${data.left_eye.disease}</div>
                <div class="result-confidence">${data.left_eye.confidence.toFixed(1)}%</div>
            </div>`;
        if (data.left_heatmap_b64) {
            html += `<div class="image-display" style="margin-bottom:8px;">
                <img src="data:image/png;base64,${data.left_heatmap_b64}" alt="Left Heatmap">
            </div>`;
        }
    }

    if (data.right_eye) {
        const isNormal = data.right_eye.disease === "Normal";
        html += `
            <div class="result-card ${isNormal ? 'normal' : 'disease'}" style="margin-bottom:8px;">
                <div class="result-disease">Right: ${data.right_eye.disease}</div>
                <div class="result-confidence">${data.right_eye.confidence.toFixed(1)}%</div>
            </div>`;
        if (data.right_heatmap_b64) {
            html += `<div class="image-display" style="margin-bottom:8px;">
                <img src="data:image/png;base64,${data.right_heatmap_b64}" alt="Right Heatmap">
            </div>`;
        }
    }

    if (data.comparison) {
        const cls = data.comparison.status === "match" ? "match" : "mismatch";
        html += `<div class="comparison-banner ${cls}">${data.comparison.message}</div>`;
    }

    if (!data.left_eye && !data.right_eye) {
        html = '<div class="image-placeholder">No eyes detected in frame. Please position your face clearly.</div>';
    }

    container.innerHTML = html;
}

// ---- Webcam Report Generation ----
async function generateWebcamReport() {
    if (!webcamActive) {
        alert("Please start the webcam first.");
        return;
    }

    const video = document.getElementById("webcam-video");
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
        showLoading("Generating PDF report from webcam...");
        const patientId = document.getElementById("webcam-patient-id").value || "";
        const formData = new FormData();
        formData.append("file", blob, "webcam_capture.jpg");
        formData.append("patient_id", patientId);

        try {
            const res = await fetch(`${API_BASE}/api/report`, {
                method: "POST",
                body: formData,
            });
            const data = await res.json();

            if (data.report_path) {
                window.open(`${API_BASE}/${data.report_path}`, "_blank");
                alert("Report generated successfully!");
                loadHistory();
            }
        } catch (err) {
            alert("Report generation failed: " + err.message);
        } finally {
            hideLoading();
        }
    }, "image/jpeg", 0.9);
}

// ---- History ----
async function loadHistory() {
    try {
        const res = await fetch(`${API_BASE}/api/history`);
        const data = await res.json();
        renderHistory(data.history || []);
    } catch {
        console.log("Could not load history");
    }
}

function renderHistory(history) {
    const tbody = document.getElementById("history-body");

    if (!history || history.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="6" style="text-align:center;padding:40px;">
                    <div class="empty-state">
                        <div class="empty-icon">&#128203;</div>
                        <p>No scan history yet. Upload an image or use the webcam to start.</p>
                    </div>
                </td>
            </tr>`;
        return;
    }

    tbody.innerHTML = history
        .reverse()
        .map((record) => {
            const leftDisease = record.left_eye?.disease || "N/A";
            const rightDisease = record.right_eye?.disease || "N/A";
            const leftBadge = getBadgeClass(leftDisease);
            const rightBadge = getBadgeClass(rightDisease);
            const date = new Date(record.timestamp).toLocaleString();
            const reportLink = record.report_path
                ? `<a href="${API_BASE}/${record.report_path}" target="_blank" class="btn btn-outline" style="font-size:0.75rem;padding:4px 8px;">Download PDF</a>`
                : "N/A";

            return `
                <tr>
                    <td>${record.patient_id || "N/A"}</td>
                    <td>${date}</td>
                    <td><span class="badge ${leftBadge}">${leftDisease}</span></td>
                    <td><span class="badge ${rightBadge}">${rightDisease}</span></td>
                    <td>${reportLink}</td>
                </tr>`;
        })
        .join("");
}

function getBadgeClass(disease) {
    if (disease === "Normal") return "badge-success";
    if (disease === "N/A" || disease === "Not Detected") return "";
    return "badge-danger";
}

// ---- Loading ----
function showLoading(text) {
    const overlay = document.getElementById("loading-overlay");
    document.getElementById("loading-text").textContent = text || "Processing...";
    overlay.classList.remove("hidden");
}

function hideLoading() {
    document.getElementById("loading-overlay").classList.add("hidden");
}
