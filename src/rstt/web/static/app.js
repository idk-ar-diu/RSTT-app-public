const SETTINGS_KEY = "rstt-web-settings-v2";
const HISTORY_KEY = "rstt-web-history-v2";

const els = {
  modeInput: document.getElementById("modeInput"),
  historyLimitInput: document.getElementById("historyLimitInput"),
  autoCopyInput: document.getElementById("autoCopyInput"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  manualBtn: document.getElementById("manualBtn"),
  muteBtn: document.getElementById("muteBtn"),
  copyBtn: document.getElementById("copyBtn"),
  copyAllBtn: document.getElementById("copyAllBtn"),
  exportBtn: document.getElementById("exportBtn"),
  clearBtn: document.getElementById("clearBtn"),
  finalText: document.getElementById("finalText"),
  historyList: document.getElementById("historyList"),
  historyCount: document.getElementById("historyCount"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  statusHint: document.getElementById("statusHint"),
  networkBadge: document.getElementById("networkBadge"),
  modeBadge: document.getElementById("modeBadge"),
  defaultSummary: document.getElementById("defaultSummary"),
};

let mediaStream = null;
let mediaRecorder = null;
let socket = null;
let historyItems = [];
let currentSessionMode = "auto";
let isMuted = false;
let resolvedDefaults = {};

function updateStatus(state, hint) {
  const statusMap = {
    idle: ["Idle", "idle"],
    connecting: ["Connecting", "connecting"],
    listening: ["Recording", "streaming"],
    muted: ["Muted", "muted"],
    stopping: ["Stopping", "stopping"],
    error: ["Error", "error"],
  };
  const [text, badge] = statusMap[state] || statusMap.idle;
  els.statusText.textContent = text;
  els.statusHint.textContent = hint;
  els.networkBadge.textContent = badge;
  els.statusDot.dataset.state = state;
}

function persistHistory() {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(historyItems));
}

function renderHistory() {
  els.historyList.innerHTML = "";
  els.historyCount.textContent = `${historyItems.length} items`;
  historyItems.forEach((item) => {
    const row = document.createElement("button");
    row.className = "history-item";
    row.type = "button";
    row.textContent = item;
    row.addEventListener("click", () => {
      els.finalText.value = item;
    });
    els.historyList.appendChild(row);
  });
}

function trimHistory(limit) {
  historyItems = historyItems.slice(0, Math.max(1, Number(limit || 200)));
}

function addHistoryItem(text) {
  historyItems.unshift(text);
  trimHistory(els.historyLimitInput.value);
  persistHistory();
  renderHistory();
}

function syncModeLabel() {
  els.modeBadge.textContent = els.modeInput.value;
}

function updateDefaultSummary() {
  const model = resolvedDefaults.model || "built-in default";
  const availableModels = Array.isArray(resolvedDefaults.available_models)
    ? resolvedDefaults.available_models.filter(Boolean)
    : [];
  const language = resolvedDefaults.language || "auto";
  const device = resolvedDefaults.device || "auto";
  const modelText = availableModels.length > 1
    ? `${model} (also: ${availableModels.filter((item) => item !== model).join(", ")})`
    : model;
  els.defaultSummary.textContent = `Model: ${modelText} | Language: ${language} | Device: ${device}`;
}

function collectSettings(modeOverride) {
  return {
    ...resolvedDefaults,
    mode: modeOverride || els.modeInput.value,
    auto_copy: els.autoCopyInput.checked,
    history_limit: Number(els.historyLimitInput.value || resolvedDefaults.history_limit || 200),
  };
}

function saveSettings() {
  localStorage.setItem(
    SETTINGS_KEY,
    JSON.stringify({
      mode: els.modeInput.value,
      auto_copy: els.autoCopyInput.checked,
      history_limit: Number(els.historyLimitInput.value || 200),
    }),
  );
  trimHistory(els.historyLimitInput.value);
  persistHistory();
  renderHistory();
}

function fillSettings(data) {
  els.modeInput.value = data.mode || "auto";
  els.autoCopyInput.checked = Boolean(data.auto_copy);
  els.historyLimitInput.value = data.history_limit ?? 200;
  syncModeLabel();
}

async function loadDefaults() {
  const response = await fetch("/api/defaults");
  if (!response.ok) {
    throw new Error(`Defaults request failed: ${response.status}`);
  }
  const defaults = await response.json();
  resolvedDefaults = defaults;
  updateDefaultSummary();
  const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "null");
  fillSettings({ ...defaults, ...(saved || {}) });
  historyItems = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  trimHistory(els.historyLimitInput.value);
  renderHistory();
}

function getWebSocketUrl() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${location.host}/ws/transcribe`;
}

function pickMimeType() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  return candidates.find((item) => MediaRecorder.isTypeSupported(item)) || "";
}

function startRecorder() {
  if (!mediaStream || mediaRecorder) {
    return;
  }
  const mimeType = pickMimeType();
  mediaRecorder = mimeType
    ? new MediaRecorder(mediaStream, { mimeType })
    : new MediaRecorder(mediaStream);

  mediaRecorder.addEventListener("dataavailable", async (event) => {
    if (!event.data || event.data.size === 0 || socket?.readyState !== WebSocket.OPEN) {
      return;
    }
    const buffer = await event.data.arrayBuffer();
    socket.send(buffer);
  });

  mediaRecorder.start(250);
  els.startBtn.disabled = true;
  els.stopBtn.disabled = false;
  els.manualBtn.disabled = true;
}

function cleanupStream() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  mediaRecorder = null;

  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
  }
  mediaStream = null;

  if (socket && socket.readyState === WebSocket.OPEN) {
    const activeSocket = socket;
    socket = null;
    activeSocket.close();
  } else {
    socket = null;
  }

  els.startBtn.disabled = false;
  els.stopBtn.disabled = true;
  els.manualBtn.disabled = false;
  els.muteBtn.classList.remove("is-active");
  els.muteBtn.textContent = "Mute Mic";
  isMuted = false;
  currentSessionMode = els.modeInput.value;
}

async function connectSession(mode) {
  saveSettings();
  const settings = collectSettings(mode);

  currentSessionMode = mode;
  updateStatus("connecting", "Requesting microphone access and opening websocket.");
  els.modeBadge.textContent = mode;

  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  socket = new WebSocket(getWebSocketUrl());

  socket.addEventListener("message", async (event) => {
    const payload = JSON.parse(event.data);

    if (payload.type === "partial") {
      return;
    }

    if (payload.type === "final") {
      const finalText = payload.text || payload.raw_text || "";
      els.finalText.value = finalText;
      addHistoryItem(finalText);
      if (settings.auto_copy) {
        await navigator.clipboard.writeText(finalText);
      }
      return;
    }

    if (payload.type === "status") {
      const nextState = payload.muted ? "muted" : "listening";
      updateStatus(nextState, `Mode=${currentSessionMode}`);
      startRecorder();
      return;
    }

    if (payload.type === "done") {
      updateStatus("idle", "Recording stopped.");
      cleanupStream();
      return;
    }

    if (payload.type === "error") {
      updateStatus("error", payload.detail);
      cleanupStream();
    }
  });

  socket.addEventListener("open", () => {
    socket.send(JSON.stringify({ type: "start", ...settings }));
  });

  socket.addEventListener("close", () => {
    cleanupStream();
  });

  socket.addEventListener("error", () => {
    updateStatus("error", "WebSocket connection failed.");
    cleanupStream();
  });
}

async function stopStreaming() {
  updateStatus("stopping", "Requesting final transcription.");
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
  }
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "end" }));
  } else {
    cleanupStream();
  }
}

async function toggleMute() {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  isMuted = !isMuted;
  socket.send(JSON.stringify({ type: "mute", muted: isMuted }));
  els.muteBtn.classList.toggle("is-active", isMuted);
  els.muteBtn.textContent = isMuted ? "Unmute Mic" : "Mute Mic";
  updateStatus(isMuted ? "muted" : "listening", isMuted ? "Mic muted on server." : "Mic active.");
}

async function copyCurrentText() {
  await navigator.clipboard.writeText(els.finalText.value || "");
}

async function copyAllText() {
  await navigator.clipboard.writeText(historyItems.join("\n"));
}

function exportText() {
  const text = historyItems.join("\n\n");
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `rstt-history-${new Date().toISOString().replace(/[:.]/g, "-")}.txt`;
  link.click();
  URL.revokeObjectURL(url);
}

function clearHistory() {
  historyItems = [];
  persistHistory();
  renderHistory();
  els.finalText.value = "";
}

els.modeInput.addEventListener("change", syncModeLabel);
els.saveSettingsBtn.addEventListener("click", saveSettings);
els.startBtn.addEventListener("click", () => {
  connectSession("auto").catch((error) => {
    updateStatus("error", error.message || String(error));
    cleanupStream();
  });
});
els.manualBtn.addEventListener("click", () => {
  connectSession("manual").catch((error) => {
    updateStatus("error", error.message || String(error));
    cleanupStream();
  });
});
els.stopBtn.addEventListener("click", () => {
  stopStreaming().catch((error) => {
    updateStatus("error", error.message || String(error));
    cleanupStream();
  });
});
els.muteBtn.addEventListener("click", () => {
  toggleMute().catch((error) => {
    updateStatus("error", error.message || String(error));
  });
});
els.copyBtn.addEventListener("click", () => {
  copyCurrentText().catch(() => {});
});
els.copyAllBtn.addEventListener("click", () => {
  copyAllText().catch(() => {});
});
els.exportBtn.addEventListener("click", exportText);
els.clearBtn.addEventListener("click", clearHistory);

loadDefaults()
  .then(() => {
    updateStatus("idle", "Ready to start.");
  })
  .catch((error) => {
    updateStatus("error", error.message || String(error));
  });
