// The browser half: pick or shoot a sketch, send it, show what came back.
const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), video = $("video");
const shootBar = $("shoot-bar"), busy = $("busy"), errorBox = $("error");
const result = $("result"), frame = $("frame");

let current = null;
let stream = null;

$("pick").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) send(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((name) =>
  drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((name) =>
  drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) send(file);
});
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) send(item.getAsFile());
});

$("shoot").addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    video.srcObject = stream;
    video.hidden = false;
    shootBar.hidden = false;
    await video.play();
  } catch (err) {
    showError("مش قادر أفتح الكاميرا: " + err.message + ". جرّب تختار صورة من الجهاز.");
  }
});

$("cancel").addEventListener("click", stopCamera);

$("capture").addEventListener("click", () => {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    stopCamera();
    if (blob) send(blob, "camera.jpg");
  }, "image/jpeg", 0.92);
});

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.hidden = true;
  shootBar.hidden = true;
}

async function send(blob, name = "sketch.png") {
  busy.hidden = false;
  errorBox.hidden = true;
  result.hidden = true;
  const body = new FormData();
  body.append("file", blob, name);
  try {
    const response = await fetch("/api/convert", { method: "POST", body });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || response.statusText);
    }
    show(await response.json());
  } catch (err) {
    showError(err.message);
  } finally {
    busy.hidden = true;
  }
}

function show(data) {
  current = data;
  result.hidden = false;
  $("sketch-img").src = data.sketch_url + "?t=" + Date.now();
  $("overlay-img").src = data.overlay_url + "?t=" + Date.now();
  $("download").href = data.download_url;
  $("open-tab").href = data.page_url;
  frame.src = data.page_url + "?t=" + Date.now();
  const summary = data.summary;
  const t = summary.timings_ms || {};
  $("stats").innerHTML = [
    ["العناصر", summary.counts.elements],
    ["الصناديق", summary.counts.boxes],
    ["اللغة", summary.direction === "rtl" ? "عربي (RTL)" : "English"],
    ["زمن التحويل", Math.round(t.total || 0) + " ms"],
  ].map(([label, value]) => `<div class="stat"><b>${value}</b>${label}</div>`).join("");
  buildLabels(data);
  result.scrollIntoView({ behavior: "smooth", block: "start" });
}

function buildLabels(data) {
  const list = $("label-list");
  list.innerHTML = "";
  const editable = (data.summary.elements || []).filter(
    (el) => !["divider", "card"].includes(el.kind)
  );
  editable.forEach((el) => {
    const row = document.createElement("div");
    row.className = "label-row";
    const tag = document.createElement("span");
    tag.textContent = `${el.id} · ${el.kind}`;
    const input = document.createElement("input");
    input.value = data.texts[String(el.id)] || "";
    input.placeholder = "اكتب النص هنا";
    input.addEventListener("change", () => relabel(el.id, input.value));
    row.append(tag, input);
    list.append(row);
  });
}

let relabelTimer = null;
function relabel(id, value) {
  if (!current) return;
  current.texts[String(id)] = value;
  clearTimeout(relabelTimer);
  relabelTimer = setTimeout(async () => {
    try {
      const response = await fetch(`/api/relabel/${current.id}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(current.texts),
      });
      if (response.ok) frame.src = current.page_url + "?t=" + Date.now();
    } catch (err) {
      showError(err.message);
    }
  }, 400);
}

function showError(message) {
  errorBox.hidden = false;
  $("error-text").textContent = message;
}
