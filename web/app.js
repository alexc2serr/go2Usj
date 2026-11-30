/**
 * Panel de Control en Tiempo Real - Unitree Go2 AI Voice Assistant
 * Conecta por WebSockets con FastAPI, renderiza onda de audio a 60 FPS,
 * soporta Push-to-Talk (barra espaciadora o botón), grabación WAV en navegador
 * o micrófono directo del servidor, y botón de Parada de Emergencia (ESC).
 */

(() => {
  // Referencias del DOM
  const wsDot = document.getElementById("ws-dot");
  const wsStatusText = document.getElementById("ws-status-text");
  const robotDot = document.getElementById("robot-dot");
  const robotModeText = document.getElementById("robot-mode-text");
  const batteryPill = document.getElementById("battery-pill");
  const batteryText = document.getElementById("battery-text");
  const emergencyBtn = document.getElementById("emergency-btn");

  const emotionBadge = document.getElementById("emotion-badge");
  const robotAvatar = document.getElementById("robot-avatar");
  const postureLabel = document.getElementById("posture-label");
  const actionLabel = document.getElementById("action-label");
  const rpyLabel = document.getElementById("rpy-label");
  const imuAccelVal = document.getElementById("imu-accel-val");
  const tempVal = document.getElementById("temp-val");

  const simulateTouchBtn = document.getElementById("simulate-touch-btn");
  const batterySlider = document.getElementById("battery-slider");
  const batterySliderVal = document.getElementById("battery-slider-val");

  const sttStatePill = document.getElementById("stt-state-pill");
  const waveformCanvas = document.getElementById("waveform-canvas");
  const waveformSourceLabel = document.getElementById("waveform-source-label");
  const liveWhisperText = document.getElementById("live-whisper-text");
  const pttBtn = document.getElementById("ptt-btn");
  const pttMainLabel = document.getElementById("ptt-main-label");
  const pttSubLabel = document.getElementById("ptt-sub-label");
  const vadBtn = document.getElementById("vad-btn");
  const useServerMicCheckbox = document.getElementById("use-server-mic-checkbox");

  const mobileInfoBtn = document.getElementById("mobile-info-btn");
  const mobileUrlBadge = document.getElementById("mobile-url-badge");
  const mobileModal = document.getElementById("mobile-modal");
  const closeMobileModal = document.getElementById("close-mobile-modal");
  const mobileHttpsLink = document.getElementById("mobile-https-link");
  const mobileAltIps = document.getElementById("mobile-alt-ips");

  // Referencias Visión Artificial (Fase 2)
  const visionBadge = document.getElementById("vision-badge");
  const visionStreamImg = document.getElementById("vision-stream-img");
  const visionPlaceholder = document.getElementById("vision-placeholder");
  const visionFacesCount = document.getElementById("vision-faces-count");
  const visionDistanceLabel = document.getElementById("vision-distance-label");
  const visionCmdLabel = document.getElementById("vision-cmd-label");
  const visionObjectsList = document.getElementById("vision-objects-list");
  const visionModeButtons = document.getElementById("vision-mode-buttons");
  const btnRelockTarget = document.getElementById("btn-relock-target");
  const btnCycleTarget = document.getElementById("btn-cycle-target");
  const objectSearchSelect = document.getElementById("object-search-select");
  const btnSearchObject = document.getElementById("btn-search-object");

  // Referencias Patrulla e Incidencias OT
  const otCountBadge = document.getElementById("ot-count-badge");
  const otIncidentsList = document.getElementById("ot-incidents-list");
  const btnOtCapture = document.getElementById("btn-ot-capture");
  const btnOtClear = document.getElementById("btn-ot-clear");
  const otPhotoModal = document.getElementById("ot-photo-modal");
  const closeOtModal = document.getElementById("close-ot-modal");
  const otModalTitle = document.getElementById("ot-modal-title");
  const otModalImg = document.getElementById("ot-modal-img");
  const otModalMeta = document.getElementById("ot-modal-meta");

  let otIncidentsState = [];

  const activePersonaTag = document.getElementById("active-persona-tag");
  const activeActionChips = document.getElementById("active-action-chips");
  const robotSpeechText = document.getElementById("robot-speech-text");
  const chatHistory = document.getElementById("chat-history");
  const textCommandForm = document.getElementById("text-command-form");
  const textCommandInput = document.getElementById("text-command-input");

  const personalitySelector = document.getElementById("personality-selector");
  const tricksGrid = document.getElementById("tricks-grid");
  const btnFrontJump = document.getElementById("btn-front-jump");
  const jumpSafetyHint = document.getElementById("jump-safety-hint");
  const ttsAudioPlayer = document.getElementById("tts-audio-player");

  // Estado local
  let ws = null;
  let isRecordingPTT = false;
  let minSafeJumpBattery = 25;
  let currentAudioLevel = 0.02;
  let currentAudioSource = "idle";

  // Grabación de audio en el navegador (Web Audio API -> WAV 16kHz PCM)
  let browserAudioCtx = null;
  let browserMediaStream = null;
  let browserScriptProcessor = null;
  let browserPcmChunks = [];

  // ==========================================================================
  // CONEXIÓN WEBSOCKET EN TIEMPO REAL
  // ==========================================================================
  function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      wsDot.className = "dot";
      wsStatusText.textContent = "WebSocket: En línea";
    };

    ws.onclose = () => {
      wsDot.className = "dot offline";
      wsStatusText.textContent = "WebSocket: Reconectando...";
      setTimeout(connectWebSocket, 2000);
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleServerEvent(msg.type, msg.data);
      } catch (err) {
        console.error("Error procesando mensaje WS:", err);
      }
    };
  }

  function sendWsMessage(type, data = {}) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type, data }));
    }
  }

  function handleServerEvent(type, data) {
    switch (type) {
      case "initial_state":
        if (data.min_safe_jump_battery) {
          minSafeJumpBattery = data.min_safe_jump_battery;
        }
        if (data.mobile_access) {
          updateMobileModalInfo(data.mobile_access);
        }
        if (data.vision) {
          updateVisionUI(data.vision);
        }
        if (Array.isArray(data.ot_incidents)) {
          otIncidentsState = data.ot_incidents;
          renderOtIncidents();
        }
        if (data.telemetry) updateTelemetryUI(data.telemetry);
        if (data.personality_id) highlightPersonality(data.personality_id);
        if (Array.isArray(data.history)) {
          chatHistory.innerHTML = "";
          data.history.forEach((turn) => {
            appendChatBubble("user", turn.user, "Usuario");
            appendChatBubble("assistant", turn.assistant, "Unitree Go2");
          });
        }
        break;

      case "telemetry":
        updateTelemetryUI(data);
        break;

      case "audio_level":
        currentAudioLevel = Math.max(0.02, Number(data.level || 0));
        currentAudioSource = data.source || "mic";
        waveformSourceLabel.textContent =
          currentAudioSource === "tts"
            ? "SEÑAL DE AUDIO · VOZ NEURONAL ROBOT"
            : "SEÑAL DE AUDIO · MICRÓFONO EN VIVO";
        break;

      case "stt_status":
        updateSttStatus(data.state, data.message);
        break;

      case "transcription":
        liveWhisperText.textContent = `"${data.text}"`;
        appendChatBubble("user", data.text, data.source === "text" ? "Teclado" : "Voz (Whisper)");
        break;

      case "assistant_response":
        handleAssistantResponse(data);
        break;

      case "action_progress":
        updateActionChipProgress(data);
        break;

      case "personality_changed":
        highlightPersonality(data.personality_id);
        break;

      case "vision_status":
        updateVisionUI(data);
        break;

      case "ot_incident":
        otIncidentsState.unshift(data);
        if (otIncidentsState.length > 20) otIncidentsState.pop();
        renderOtIncidents();
        break;

      case "ot_incidents_cleared":
        otIncidentsState = [];
        renderOtIncidents();
        break;

      case "imu_touch_event":
        liveWhisperText.textContent = `🖐️ [Sensor IMU: Toque detectado en el lomo (Δ=${data.delta_accel} m/s²)]`;
        break;

      case "emergency_alert":
        handleEmergencyAlert(data);
        break;
    }
  }

  // ==========================================================================
  // ACTUALIZACIÓN DE TELEMETRÍA Y SEGURIDAD
  // ==========================================================================
  const POSTURE_MAP = {
    standing: "De pie (Standing)",
    sitting: "Sentado (Sitting)",
    down: "Agachado (StandDown)",
    emergency_stopped: "PARADA SEGURA (BalanceStand)",
  };

  function updateTelemetryUI(t) {
    const modeLabel = (t.mode || "mock").toUpperCase();
    robotModeText.textContent = `MODO: ${modeLabel}`;
    robotDot.className = t.mode === "webrtc" ? "dot" : "dot mock";

    // Batería y bloqueo de seguridad para saltos (<25%)
    const bat = Number(t.battery_level ?? 90);
    batteryText.textContent = `${bat}%`;
    batterySlider.value = bat;
    batterySliderVal.textContent = `${bat}%`;

    const isLowBat = bat < minSafeJumpBattery;
    batteryPill.classList.toggle("low-battery", isLowBat);
    btnFrontJump.disabled = isLowBat;
    jumpSafetyHint.classList.toggle("locked", isLowBat);
    jumpSafetyHint.textContent = isLowBat
      ? `⚠️ Salto bloqueado (Bat < ${minSafeJumpBattery}%)`
      : `Salto seguro (≥${minSafeJumpBattery}% bat.)`;

    // Postura, acción actual y animador del simulador visual
    postureLabel.textContent = POSTURE_MAP[t.posture] || t.posture;
    actionLabel.textContent = t.current_action === "idle" ? "En reposo" : t.current_action;
    robotAvatar.setAttribute("data-action", t.current_action || "idle");
    robotAvatar.setAttribute("data-posture", t.posture || "standing");
    if (t.led_color) {
      robotAvatar.setAttribute("data-led", t.led_color);
    }

    if (rpyLabel && Array.isArray(t.imu_rpy) && t.imu_rpy.length === 3) {
      const toDeg = (rad) => ((Number(rad) || 0) * (180 / Math.PI)).toFixed(1) + "°";
      rpyLabel.textContent = `${toDeg(t.imu_rpy[0])}, ${toDeg(t.imu_rpy[1])}, ${toDeg(t.imu_rpy[2])}`;
    }

    // IMU y Temperatura
    if (Array.isArray(t.imu_accel) && t.imu_accel.length === 3) {
      const [ax, ay, az] = t.imu_accel;
      imuAccelVal.textContent = `X: ${Number(ax).toFixed(2)} | Y: ${Number(ay).toFixed(2)} | Z: ${Number(az).toFixed(2)}`;
    }
    if (t.temperature_c !== undefined) {
      tempVal.textContent = `${Number(t.temperature_c).toFixed(1)} °C`;
    }
  }

  function handleAssistantResponse(data) {
    robotSpeechText.textContent = `"${data.speech}"`;

    // Actualizar emoción del visor del robot
    const emotion = data.emotion || "happy";
    robotAvatar.setAttribute("data-emotion", emotion);
    emotionBadge.textContent = `${emotion.toUpperCase()} · ${data.personality_name || "IA"}`;

    // Renderizar chips de acciones físicas
    activeActionChips.innerHTML = "";
    const actions = data.actions || [];
    const labels = data.action_labels || actions;
    actions.forEach((act, idx) => {
      const chip = document.createElement("span");
      chip.className = "action-chip";
      chip.dataset.action = act;
      chip.textContent = `⚡ ${labels[idx] || act}`;
      activeActionChips.appendChild(chip);
    });

    if (data.source === "imu_touch" || data.source === "manual") {
      appendChatBubble("user", data.user_text, data.source === "imu_touch" ? "Sensor IMU" : "Panel Manual");
    }
    appendChatBubble(
      "assistant",
      `${data.speech} [${actions.join(" → ")}]`,
      data.personality_name || "Unitree Go2"
    );

    // Reproducir audio TTS también en el navegador si el usuario tiene el volumen del navegador activo
    if (data.audio_base64) {
      try {
        ttsAudioPlayer.src = `data:${data.audio_mime || "audio/mpeg"};base64,${data.audio_base64}`;
        ttsAudioPlayer.volume = 0.25; // Volumen suave de apoyo (pygame ya suena en el servidor)
        ttsAudioPlayer.play().catch(() => {});
      } catch (_) {}
    }
  }

  function updateActionChipProgress(data) {
    if (data.status === "started" && data.action) {
      robotAvatar.setAttribute("data-action", data.action);
      actionLabel.textContent = data.label || data.action;
    } else if (data.status === "completed") {
      robotAvatar.setAttribute("data-action", "idle");
      actionLabel.textContent = "En reposo";
    }
    const chips = activeActionChips.querySelectorAll(`.action-chip[data-action="${data.action}"]`);
    chips.forEach((chip) => {
      if (data.status === "started") {
        chip.classList.add("running");
      } else if (data.status === "completed") {
        chip.classList.remove("running");
        chip.classList.add("done");
      } else if (data.status === "blocked_low_battery") {
        chip.classList.remove("running");
        chip.textContent = `🔒 ${data.label || data.action} (Batería baja)`;
      }
    });
  }

  function handleEmergencyAlert(data) {
    try {
      ttsAudioPlayer.pause();
      ttsAudioPlayer.currentTime = 0;
    } catch (_) {}
    robotAvatar.setAttribute("data-emotion", "emergency");
    emotionBadge.textContent = "🛑 EMERGENCIA · DETENIDO";
    robotSpeechText.textContent = `"${data.message}"`;
    appendChatBubble("assistant", data.message, "SISTEMA DE SEGURIDAD");
  }

  function updateSttStatus(state, message) {
    sttStatePill.textContent = message || state;
    const isListening = state === "listening_ptt" || state === "listening_vad";
    sttStatePill.classList.toggle("active-mic", isListening);
    pttBtn.classList.toggle("recording", state === "listening_ptt");
    if (pttMainLabel) {
      pttMainLabel.textContent =
        state === "listening_ptt"
          ? "🔴 GRABANDO VOZ... (TOCA PARA ENVIAR)"
          : "🎙️ TOCA O MANTÉN PARA HABLAR";
    }
  }

  function updateVisionUI(v) {
    if (!v || !visionBadge) return;
    const enabled = Boolean(v.enabled && v.mode !== "off");
    const modeNames = {
      off: "CÁMARA OFF",
      camera_only: "📷 SOLO CÁMARA",
      watch_me: "👀 MODO MÍRAME",
      follow_me: "🏃 MODO SÍGUEME",
      find_object: `🔎 BUSCANDO ${(v.search_object_target || "OBJETO").toUpperCase()}`,
      patrol_ot: "🏭 PATRULLA OT ACTIVA",
    };
    visionBadge.textContent = modeNames[v.mode] || v.mode.toUpperCase();
    visionBadge.classList.toggle("online", enabled);

    if (enabled) {
      if (visionStreamImg.hidden || !visionStreamImg.src.includes("/api/vision/stream")) {
        visionStreamImg.src = `/api/vision/stream?t=${Date.now()}`;
        visionStreamImg.hidden = false;
        visionPlaceholder.hidden = true;
      }
    } else {
      visionStreamImg.hidden = true;
      visionStreamImg.removeAttribute("src");
      visionPlaceholder.hidden = false;
    }

    const pCount = v.persons_detected ?? v.faces_detected ?? 0;
    if (visionFacesCount) visionFacesCount.textContent = String(pCount);
    if (visionDistanceLabel) visionDistanceLabel.textContent = v.distance_label || "--";
    if (visionCmdLabel) visionCmdLabel.textContent = v.active_command || "En espera";
    if (visionObjectsList) {
      visionObjectsList.textContent =
        Array.isArray(v.objects_summary) && v.objects_summary.length > 0
          ? v.objects_summary.join(" · ")
          : enabled
          ? "Escaneando..."
          : "Cámara apagada";
    }

    if (visionModeButtons) {
      visionModeButtons.querySelectorAll(".vmode-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.vmode === (v.mode || "off"));
      });
    }
  }

  function renderOtIncidents() {
    if (!otIncidentsList) return;
    if (otCountBadge) otCountBadge.textContent = String(otIncidentsState.length);

    if (otIncidentsState.length === 0) {
      otIncidentsList.innerHTML =
        '<p class="ot-empty-msg">Sin incidencias registradas. Activa <strong>🏭 Patrulla</strong> o busca un objeto para registrar evidencias automáticas.</p>';
      return;
    }

    otIncidentsList.innerHTML = "";
    otIncidentsState.forEach((inc) => {
      const item = document.createElement("div");
      item.className = `ot-incident-item cat-${inc.category || "manual_inspection"}`;
      const imgSrc = `data:image/jpeg;base64,${inc.image_base64}`;
      item.innerHTML = `
        <img src="${imgSrc}" alt="${escapeHtml(inc.title)}" class="ot-thumb" />
        <div class="ot-item-info">
          <div class="ot-item-title">${escapeHtml(inc.title)}</div>
          <div class="ot-item-meta">${escapeHtml(inc.timestamp_str)} · 🔋${inc.battery_level}% · 🌡️${inc.temperature_c}°C</div>
        </div>
      `;
      item.addEventListener("click", () => {
        if (!otPhotoModal) return;
        otModalTitle.textContent = inc.title;
        otModalImg.src = imgSrc;
        otModalMeta.textContent = `[${inc.timestamp_str}] ${inc.detail} | Batería: ${inc.battery_level}% | Temp: ${inc.temperature_c}°C`;
        otPhotoModal.hidden = false;
      });
      otIncidentsList.appendChild(item);
    });
  }

  function updateMobileModalInfo(mobileAccess) {
    if (!mobileAccess || !mobileAccess.https_url) return;
    mobileUrlBadge.textContent = `Móvil: ${mobileAccess.primary_ip}:${mobileAccess.https_port}`;
    mobileHttpsLink.href = mobileAccess.https_url;
    mobileHttpsLink.textContent = mobileAccess.https_url;

    if (Array.isArray(mobileAccess.all_ips) && mobileAccess.all_ips.length > 1) {
      const extras = mobileAccess.all_ips
        .slice(1)
        .map((ip) => `https://${ip}:${mobileAccess.https_port}`)
        .join("  |  ");
      mobileAltIps.textContent = `Otras IPs del PC: ${extras}`;
    } else {
      mobileAltIps.textContent = "";
    }

    // Si el usuario abrió desde el móvil por HTTP sin cifrar (puerto 8000), redirigir a HTTPS (8443)
    // para que Chrome/Safari habiliten el micrófono del móvil (navigator.mediaDevices)
    const isLocalhost =
      window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    if (!isLocalhost && window.location.protocol === "http:") {
      const targetHttps = `https://${window.location.hostname}:${mobileAccess.https_port}`;
      if (pttSubLabel) {
        pttSubLabel.innerHTML = `⚠️ Para usar el micrófono del móvil abre: <a href="${targetHttps}" style="color:#00f0ff;font-weight:bold;">${targetHttps}</a>`;
      }
    }
  }

  function appendChatBubble(role, text, author) {
    if (!text) return;
    const div = document.createElement("div");
    div.className = `chat-bubble ${role}`;
    const timeStr = new Date().toLocaleTimeString("es-ES", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    div.innerHTML = `
      <div class="bubble-meta">
        <strong>${author}</strong>
        <span>${timeStr}</span>
      </div>
      <div>${escapeHtml(text)}</div>
    `;
    chatHistory.appendChild(div);
    chatHistory.scrollTop = chatHistory.scrollHeight;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  // ==========================================================================
  // GRABACIÓN DE VOZ PUSH-TO-TALK (NAVEGADOR O SERVIDOR)
  // ==========================================================================
  async function startPTT() {
    if (isRecordingPTT) return;
    isRecordingPTT = true;
    pttBtn.classList.add("recording");
    updateSttStatus("listening_ptt", "🎙️ Escuchando... (suelta para enviar)");

    if (useServerMicCheckbox.checked) {
      sendWsMessage("ptt_start");
      return;
    }

    try {
      browserMediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      browserAudioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      const source = browserAudioCtx.createMediaStreamSource(browserMediaStream);
      browserScriptProcessor = browserAudioCtx.createScriptProcessor(2048, 1, 1);
      browserPcmChunks = [];

      browserScriptProcessor.onaudioprocess = (e) => {
        if (!isRecordingPTT) return;
        const input = e.inputBuffer.getChannelData(0);
        browserPcmChunks.push(new Float32Array(input));

        // Calcular RMS para animar la onda de audio en vivo
        let sum = 0;
        for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
        const rms = Math.sqrt(sum / input.length);
        currentAudioLevel = Math.min(1.0, Math.max(0.03, rms * 10));
        currentAudioSource = "mic";
      };

      source.connect(browserScriptProcessor);
      browserScriptProcessor.connect(browserAudioCtx.destination);
    } catch (err) {
      console.warn("No se pudo acceder al micrófono del navegador, usando micrófono del servidor:", err);
      useServerMicCheckbox.checked = true;
      sendWsMessage("ptt_start");
    }
  }

  async function stopPTT() {
    if (!isRecordingPTT) return;
    isRecordingPTT = false;
    pttBtn.classList.remove("recording");
    currentAudioLevel = 0.02;

    if (useServerMicCheckbox.checked) {
      sendWsMessage("ptt_stop");
      return;
    }

    try {
      if (browserScriptProcessor) browserScriptProcessor.disconnect();
      if (browserMediaStream) browserMediaStream.getTracks().forEach((t) => t.stop());
      const sampleRate = browserAudioCtx ? browserAudioCtx.sampleRate : 16000;
      if (browserAudioCtx) await browserAudioCtx.close();

      if (browserPcmChunks.length === 0) {
        updateSttStatus("idle", "Listo");
        return;
      }

      const wavBlob = encodeWAV(browserPcmChunks, sampleRate);
      browserPcmChunks = [];

      updateSttStatus("transcribing", "🧠 Transcribiendo con Faster-Whisper...");
      const formData = new FormData();
      formData.append("file", wavBlob, "voice_command.wav");

      await fetch("/api/audio/upload", {
        method: "POST",
        body: formData,
      });
    } catch (err) {
      console.error("Error enviando audio PTT:", err);
      updateSttStatus("idle", "Error al procesar audio");
    }
  }

  function encodeWAV(chunks, sampleRate) {
    const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
    const buffer = new ArrayBuffer(44 + totalLength * 2);
    const view = new DataView(buffer);

    const writeString = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };

    writeString(0, "RIFF");
    view.setUint32(4, 36 + totalLength * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, totalLength * 2, true);

    let offset = 44;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  // ==========================================================================
  // RENDERIZADO DE ONDA DE AUDIO (CANVAS 60 FPS)
  // ==========================================================================
  const ctx = waveformCanvas.getContext("2d");
  let phase = 0;

  function drawWaveform() {
    const w = waveformCanvas.width;
    const h = waveformCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const bars = 44;
    const barWidth = (w - bars * 4) / bars;
    const centerY = h / 2;
    phase += 0.14;

    for (let i = 0; i < bars; i++) {
      const wave = Math.sin(phase + i * 0.35) * Math.cos(phase * 0.6 - i * 0.18);
      const amp = Math.max(4, Math.abs(wave) * currentAudioLevel * (h * 0.85) + 4);

      ctx.fillStyle =
        currentAudioSource === "tts"
          ? "rgba(168, 85, 247, 0.88)"
          : isRecordingPTT
          ? "rgba(239, 68, 68, 0.9)"
          : "rgba(0, 240, 255, 0.8)";

      const x = i * (barWidth + 4) + 4;
      const y = centerY - amp / 2;
      ctx.beginPath();
      ctx.roundRect(x, y, barWidth, amp, 3);
      ctx.fill();
    }

    // Decaimiento suave del nivel visual
    currentAudioLevel = Math.max(0.025, currentAudioLevel * 0.93);
    requestAnimationFrame(drawWaveform);
  }

  // ==========================================================================
  // EVENT LISTENERS (BOTONES, MODO MÓVIL TAP-TO-TALK Y ATAJOS DE TECLADO)
  // ==========================================================================
  emergencyBtn.addEventListener("click", () => {
    fetch("/api/emergency-stop", { method: "POST" });
  });

  if (mobileInfoBtn && mobileModal) {
    mobileInfoBtn.addEventListener("click", () => {
      mobileModal.hidden = false;
    });
    closeMobileModal.addEventListener("click", () => {
      mobileModal.hidden = true;
    });
    mobileModal.addEventListener("click", (e) => {
      if (e.target === mobileModal) mobileModal.hidden = true;
    });
  }

  // En móvil y ratón: Soportar TANTO "Tocar 1 vez para empezar / Tocar otra vez para enviar"
  // COMO "Mantener pulsado (> 350 ms) y soltar para enviar"
  let pressTimestamp = 0;

  pttBtn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    // Desbloquear reproductor de audio en iOS/Android con el gesto táctil
    try {
      ttsAudioPlayer.play().then(() => ttsAudioPlayer.pause()).catch(() => {});
    } catch (_) {}

    if (!isRecordingPTT) {
      pressTimestamp = Date.now();
      startPTT();
    } else {
      // Ya estaba grabando en modo Tap-to-Talk -> al tocar de nuevo se detiene y envía
      pressTimestamp = 0;
      stopPTT();
    }
  });

  window.addEventListener("pointerup", () => {
    if (isRecordingPTT && pressTimestamp > 0) {
      const heldMs = Date.now() - pressTimestamp;
      // Si mantuvo pulsado más de 400 ms, funciona como walkie-talkie (suelta y envía).
      // Si fue un toque rápido (< 400 ms), queda grabando en manos libres hasta el siguiente toque.
      if (heldMs > 400) {
        pressTimestamp = 0;
        stopPTT();
      }
    }
  });

  // Push-to-Talk con BARRA ESPACIADORA y Parada de Emergencia con ESC
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      fetch("/api/emergency-stop", { method: "POST" });
      return;
    }
    if (e.code === "Space" && document.activeElement !== textCommandInput) {
      e.preventDefault();
      if (!e.repeat) startPTT();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && document.activeElement !== textCommandInput) {
      e.preventDefault();
      stopPTT();
    }
  });

  vadBtn.addEventListener("click", () => {
    sendWsMessage("vad_listen");
  });

  textCommandForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = textCommandInput.value.trim();
    if (!text) return;
    sendWsMessage("text_command", { text });
    textCommandInput.value = "";
  });

  // Selector de personalidad
  personalitySelector.addEventListener("click", (e) => {
    const btn = e.target.closest(".persona-btn");
    if (!btn) return;
    const pid = btn.dataset.id;
    sendWsMessage("set_personality", { personality_id: pid });
  });

  function highlightPersonality(pid) {
    const buttons = personalitySelector.querySelectorAll(".persona-btn");
    buttons.forEach((btn) => {
      const isMatch = btn.dataset.id === pid;
      btn.classList.toggle("active", isMatch);
      if (isMatch) {
        const name = btn.querySelector("strong").textContent;
        const emoji = btn.querySelector(".persona-emoji").textContent;
        activePersonaTag.textContent = `${emoji} ${name}`;
      }
    });
  }

  // Botones de modo de visión artificial ("Off", "Ver", "Mírame", "Sígueme")
  if (visionModeButtons) {
    visionModeButtons.addEventListener("click", (e) => {
      const btn = e.target.closest(".vmode-btn");
      if (!btn) return;
      const mode = btn.dataset.vmode;
      sendWsMessage("set_vision_mode", { mode });
    });
  }

  if (btnRelockTarget) {
    btnRelockTarget.addEventListener("click", () => {
      sendWsMessage("vision_lock_target", { cycle: false });
    });
  }

  if (btnCycleTarget) {
    btnCycleTarget.addEventListener("click", () => {
      sendWsMessage("vision_lock_target", { cycle: true });
    });
  }

  if (btnSearchObject && objectSearchSelect) {
    btnSearchObject.addEventListener("click", () => {
      sendWsMessage("start_object_search", { object_name: objectSearchSelect.value });
    });
  }

  if (btnOtCapture) {
    btnOtCapture.addEventListener("click", () => {
      sendWsMessage("ot_capture_manual");
    });
  }

  if (btnOtClear) {
    btnOtClear.addEventListener("click", () => {
      sendWsMessage("ot_clear_incidents");
    });
  }

  if (otPhotoModal && closeOtModal) {
    closeOtModal.addEventListener("click", () => {
      otPhotoModal.hidden = true;
    });
    otPhotoModal.addEventListener("click", (e) => {
      if (e.target === otPhotoModal) otPhotoModal.hidden = true;
    });
  }

  // Botones rápidos de trucos
  tricksGrid.addEventListener("click", (e) => {
    const btn = e.target.closest(".trick-btn");
    if (!btn || btn.disabled) return;
    const action = btn.dataset.action;
    sendWsMessage("manual_action", { action });
  });

  // Simular toque físico en el lomo (IMU)
  simulateTouchBtn.addEventListener("click", () => {
    sendWsMessage("simulate_touch");
  });

  // Slider de batería simulada
  batterySlider.addEventListener("input", () => {
    batterySliderVal.textContent = `${batterySlider.value}%`;
  });

  batterySlider.addEventListener("change", () => {
    fetch("/api/mock/battery", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ battery_level: Number(batterySlider.value) }),
    });
  });

  // Iniciar conexión y animación
  connectWebSocket();
  requestAnimationFrame(drawWaveform);
})();
