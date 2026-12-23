let mediaRecorder = null;
let chunks = [];
let audioBlob = null;
let timer = null;
let seconds = 0;

const recordButton = document.getElementById("recordButton");
const stopButton = document.getElementById("stopButton");
const clearButton = document.getElementById("clearButton");
const analyzeButton = document.getElementById("analyzeButton");
const player = document.getElementById("player");
const duration = document.getElementById("duration");
const canvas = document.getElementById("waveCanvas");
const ctx = canvas.getContext("2d");

async function setStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    document.getElementById("connectionText").textContent = "LOCAL SYSTEM ONLINE";
    document.getElementById("connectionDot").style.background = "#42d5a1";
    document.getElementById("modelName").textContent = data.model;
    document.getElementById("precision").textContent = data.precision;
    document.getElementById("backend").textContent = data.backend;
    document.getElementById("modelSize").textContent = `${data.size_mb} MB`;
  } catch (_) {
    document.getElementById("connectionText").textContent = "BACKEND OFFLINE";
  }
}

recordButton.onclick = async () => {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    alert("Microphone recording is not supported by this browser.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    chunks = [];
    mediaRecorder.ondataavailable = event => chunks.push(event.data);
    mediaRecorder.onstop = () => {
      audioBlob = new Blob(chunks, { type: mediaRecorder.mimeType || "audio/webm" });
      player.src = URL.createObjectURL(audioBlob);
      analyzeButton.disabled = false;
      drawPlaceholder();
      stream.getTracks().forEach(track => track.stop());
    };
    mediaRecorder.start();
    recordButton.disabled = true;
    stopButton.disabled = false;
    seconds = 0;
    timer = setInterval(() => {
      seconds++;
      duration.textContent = `00:${String(seconds).padStart(2,"0")}`;
      if (seconds >= 10) mediaRecorder.stop();
    }, 1000);
  } catch (error) {
    alert("Microphone permission denied or unavailable.");
  }
};

stopButton.onclick = () => {
  if (mediaRecorder?.state === "recording") mediaRecorder.stop();
  clearInterval(timer);
  recordButton.disabled = false;
  stopButton.disabled = true;
};

clearButton.onclick = () => {
  audioBlob = null;
  player.removeAttribute("src");
  player.load();
  analyzeButton.disabled = true;
  duration.textContent = "00:00";
  document.getElementById("prediction").textContent = "WAITING";
  document.getElementById("statusRing").className = "status-ring";
  drawPlaceholder();
};

document.getElementById("fileInput").onchange = event => {
  const file = event.target.files[0];
  if (!file) return;
  audioBlob = file;
  player.src = URL.createObjectURL(file);
  analyzeButton.disabled = false;
  drawPlaceholder();
};

analyzeButton.onclick = async () => {
  if (!audioBlob) return;
  analyzeButton.disabled = true;
  analyzeButton.textContent = "ANALYZING...";
  const form = new FormData();
  form.append("file", audioBlob, audioBlob.name || "recording.webm");
  try {
    const res = await fetch("/api/analyze", { method:"POST", body:form });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    const abnormal = data.prediction === "ABNORMAL";
    document.getElementById("prediction").textContent = data.prediction;
    document.getElementById("statusRing").className = `status-ring ${abnormal ? "abnormal" : "normal"}`;
    document.getElementById("score").textContent = data.anomaly_score.toFixed(3);
    document.getElementById("confidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;
    document.getElementById("processing").textContent = `${data.processing_time_ms.toFixed(1)} ms`;
    document.getElementById("interpretation").textContent = data.interpretation;
    addHistory(data.prediction, data.anomaly_score);
  } catch (error) {
    alert(error.message);
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "ANALYZE SOUND";
  }
};

function addHistory(prediction, score) {
  const list = document.getElementById("historyList");
  if (list.querySelector("p")) list.innerHTML = "";
  const item = document.createElement("div");
  item.className = "history-item";
  item.innerHTML = `<span class="${prediction.toLowerCase()}">${prediction}</span><span>${Number(score).toFixed(3)}</span>`;
  list.prepend(item);
}

function drawPlaceholder() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.scale(dpr,dpr);
  ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
  ctx.strokeStyle = "#31d7f4";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let x=0;x<canvas.clientWidth;x+=4) {
    const y = canvas.clientHeight/2 + Math.sin(x/18)*8 + Math.sin(x/7)*3;
    x ? ctx.lineTo(x,y) : ctx.moveTo(x,y);
  }
  ctx.stroke();
}

window.onresize = drawPlaceholder;
setStatus();
drawPlaceholder();
