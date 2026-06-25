(function () {
  const $ = (id) => document.getElementById(id);

  const els = {
    currentTime: $("currentTime"),
    todayInspectionCount: $("todayInspectionCount"),
    totalInspectionCount: $("totalInspectionCount"),
    defectCount: $("defectCount"),
    highRiskCount: $("highRiskCount"),
    pendingRecordCount: $("pendingRecordCount"),
    avgConfidence: $("avgConfidence"),
    simulationBadge: $("simulationBadge"),
    imageInput: $("imageInput"),
    imagePickerLabel: $("imagePickerLabel"),
    startDetectBtn: $("startDetectBtn"),
    selectedImagesStatus: $("selectedImagesStatus"),
    video: $("cameraVideo"),
    canvas: $("captureCanvas"),
    serverStream: $("serverCameraStream"),
    originalImage: $("originalImage"),
    originalPlaceholder: $("originalPlaceholder"),
    resultPager: $("resultPager"),
    prevResultBtn: $("prevResultBtn"),
    nextResultBtn: $("nextResultBtn"),
    resultPageLabel: $("resultPageLabel"),
    resultPageNumbers: $("resultPageNumbers"),
    resultImage: $("resultImage"),
    resultPlaceholder: $("resultPlaceholder"),
    openCameraBtn: $("openCameraBtn"),
    snapshotBtn: $("snapshotBtn"),
    startRealtimeBtn: $("startRealtimeBtn"),
    stopRealtimeBtn: $("stopRealtimeBtn"),
    voiceCommandBtn: $("voiceCommandBtn"),
    speakResultBtn: $("speakResultBtn"),
    voiceStatus: $("voiceStatus"),
    riskBadge: $("riskBadge"),
    imageSource: $("imageSource"),
    deviceName: $("deviceName"),
    faultName: $("faultName"),
    confidence: $("confidence"),
    riskLevel: $("riskLevel"),
    processingStatus: $("processingStatus"),
    detectTime: $("detectTime"),
    adviceSummary: $("adviceSummary"),
    displayedAdvice: $("displayedAdvice"),
    adviceSourceBadge: $("adviceSourceBadge"),
    copyAdviceBtn: $("copyAdviceBtn"),
    speakAdviceBtn: $("speakAdviceBtn"),
    riskChart: $("riskChart"),
    faultChart: $("faultChart"),
    refreshRecordsBtn: $("refreshRecordsBtn"),
    recordsBody: $("recordsBody"),
    selectAllRecords: $("selectAllRecords"),
    recordStatusFilter: $("recordStatusFilter"),
    recordRiskFilter: $("recordRiskFilter"),
    deleteSelectedRecordsBtn: $("deleteSelectedRecordsBtn")
  };

  const fallbackRecords = [];
  const PROCESSING_STATUSES = ["待处理", "已处理", "无需处理"];

  let cameraStream = null;
  let realtimeTimer = null;
  let detecting = false;
  let cameraMode = "browser";
  let currentResult = null;
  let selectedFiles = [];
  let batchResults = [];
  let currentResultIndex = 0;
  let recognition = null;
  let voiceSupported = false;
  let riskChartInstance = null;
  let faultChartInstance = null;

  function readInitialResult() {
    const node = $("initial-result-data");
    if (!node) return null;
    try {
      return JSON.parse(node.textContent || "null");
    } catch (err) {
      return null;
    }
  }

  function updateClock() {
    els.currentTime.textContent = new Date().toLocaleString("zh-CN", { hour12: false });
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function setText(element, value) {
    if (element) element.textContent = value || "-";
  }

  function defaultProcessingStatus(riskLevel) {
    return riskLevel === "正常" ? "无需处理" : "待处理";
  }

  function riskColor(resultOrLevel) {
    const level = typeof resultOrLevel === "string" ? resultOrLevel : (resultOrLevel && resultOrLevel.risk_level) || "";
    const color = resultOrLevel && typeof resultOrLevel === "object" ? resultOrLevel.risk_color : "";
    if (color) return color;
    if (level === "正常") return "green";
    if (level === "低风险") return "yellow";
    if (level === "中风险") return "orange";
    if (level === "高风险") return "red";
    return "default";
  }

  function riskBadgeHtml(level) {
    return `<span class="risk-badge risk-${riskColor(level)}">${escapeHtml(level || "-")}</span>`;
  }

  function showImage(image, placeholder, url) {
    if (!url) {
      image.hidden = true;
      placeholder.hidden = false;
      return;
    }
    image.src = url;
    image.hidden = false;
    placeholder.hidden = true;
  }

  function firstValue(...values) {
    return values.find((value) => String(value || "").trim()) || "";
  }

  function isUnknownDevice(value) {
    return ["unknown", "unknown_device", "pending_device"].includes(String(value || "").trim().toLowerCase());
  }

  function displayConfidence(value, faultRaw = "") {
    const text = String(value ?? "").trim();
    if (!text || text === "0" || text === "0.0" || text === "0.000" || text === "-" || String(faultRaw || "").toLowerCase() === "pending_review") {
      return "-";
    }
    return text;
  }

  function cacheBust(url) {
    if (!url || url.startsWith("blob:") || url.startsWith("data:")) return url;
    return `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
  }

  function getOriginalImageUrl(result) {
    return firstValue(
      result.original_image_url,
      result.original_url,
      result.image_url,
      result.source_image,
      result.upload_url,
      result.image
    );
  }

  function getDetectedImageUrl(result) {
    return firstValue(
      result.result_image_url,
      result.detected_image_url,
      result.detected_url,
      result.output_image,
      result.result_url,
      result.result_image
    );
  }

  function getAdviceText(result) {
    if (!result) return "";
    if (result.llm_available === true && String(result.llm_advice || "").trim()) return result.llm_advice;
    if (["pending", "loading"].includes(result.qwen_status)) return "正在生成 Qwen 维修建议，请稍候。若 60 秒内未生成，将自动显示规则知识库建议。";
    return firstValue(result.generated_report, result.advice_summary, result.advice, result.advice_text, "提交人工复核");
  }

  function getAdviceSource(result) {
    if (result && result.llm_available === true && String(result.llm_advice || "").trim()) return "Qwen LoRA";
    if (result && ["pending", "loading"].includes(result.qwen_status)) return "正在生成 Qwen 建议...";
    if (result && result.qwen_status === "disabled") return "Qwen 建议暂不可用，已使用规则知识库兜底";
    if (result && ["timeout", "timeout_or_failed", "failed", "unavailable", "parse_failed"].includes(result.qwen_status)) {
      return "Qwen 超时，已使用规则建议";
    }
    return firstValue(result && result.advice_source, "规则知识库兜底");
  }

  function getDeviceType(result) {
    if (isUnknownDevice(result.device_raw_label) || isUnknownDevice(result.device_name_cn) || isUnknownDevice(result.device_type)) return "设备待确认";
    return firstValue(result.device_name_cn, result.device_type, result.device_raw_label);
  }

  function getFaultLabel(result) {
    return firstValue(result.fault_name_cn, result.fault_type, result.fault_raw_label);
  }

  function normalizeResult(result) {
    const riskLevel = result.risk_level || "";
    const faultRaw = String(result.fault_raw_label || "").toLowerCase();
    const faultPending = ["pending_review", "unknown", "unconfirmed"].includes(faultRaw);
    const devicePending = isUnknownDevice(result.device_raw_label) || isUnknownDevice(result.device_name_cn) || isUnknownDevice(result.device_type);
    const failed = result.ok === false || result.error;
    return {
      ...result,
      device_name_cn: devicePending ? "设备待确认" : result.device_name_cn,
      device_type: devicePending ? "设备待确认" : result.device_type,
      confidence: displayConfidence(result.confidence, result.fault_raw_label),
      fault_name_cn: failed ? "检测失败" : (faultPending ? "待模型确认" : result.fault_name_cn),
      fault_type: failed ? "检测失败" : (faultPending ? "待模型确认" : result.fault_type),
      risk_level: failed ? "待复核" : (faultPending && !riskLevel ? "中风险" : riskLevel),
      processing_status: result.processing_status || (failed ? "待处理" : defaultProcessingStatus(faultPending && !riskLevel ? "中风险" : riskLevel))
    };
  }

  function getDisplayedAdvice(result) {
    return {
      text: getAdviceText(result) || "检测完成后生成维修建议。",
      source: getAdviceSource(result)
    };
  }

  function updateAdviceSourceBadge(source, hasResult) {
    if (!els.adviceSourceBadge) return;
    els.adviceSourceBadge.textContent = hasResult ? `来源：${source}` : "未生成";
    els.adviceSourceBadge.className = hasResult && source === "Qwen LoRA" ? "source-qwen" : "source-rule";
  }

  function updateResult(rawResult, options = {}) {
    batchResults = [rawResult || {}];
    currentResultIndex = 0;
    renderInspectionResult(0, options);
  }

  function renderInspectionResult(index, options = {}) {
    if (!batchResults.length) {
      updatePager();
      return;
    }
    currentResultIndex = Math.max(0, Math.min(index, batchResults.length - 1));
    const result = normalizeResult(batchResults[currentResultIndex] || {});
    const displayedAdvice = getDisplayedAdvice(result);
    currentResult = result;
    console.log("[detect] frontend result", {
      raw: result,
      index: currentResultIndex,
      total: batchResults.length,
      device_type: result.device_raw_label || getDeviceType(result),
      fault_label: result.fault_raw_label || getFaultLabel(result),
      risk_level: result.risk_level,
      confidence: result.confidence,
      advice_source: displayedAdvice.source
    });

    showImage(els.originalImage, els.originalPlaceholder, getOriginalImageUrl(result));
    showImage(els.resultImage, els.resultPlaceholder, cacheBust(getDetectedImageUrl(result)));

    els.simulationBadge.hidden = !result.simulated;
    els.riskBadge.className = `risk-badge risk-${riskColor(result)}`;
    els.riskBadge.textContent = result.risk_level || "未知";

    setText(els.imageSource, result.image_source || "上传图片");
    setText(els.deviceName, getDeviceType(result));
    setText(els.faultName, getFaultLabel(result));
    setText(els.confidence, displayConfidence(result.confidence, result.fault_raw_label));
    setText(els.riskLevel, result.risk_level);
    setText(els.processingStatus, result.processing_status);
    setText(els.detectTime, result.time || result.record_time || "-");
    setText(els.displayedAdvice, displayedAdvice.text);
    updateAdviceSourceBadge(displayedAdvice.source, true);

    els.copyAdviceBtn.disabled = !displayedAdvice.text;
    els.speakAdviceBtn.disabled = els.copyAdviceBtn.disabled;

    updatePager();
    if (result.db_saved === false) {
      setSelectionStatus("检测完成，但数据库记录保存失败。", true);
    }
    if (options.refreshRecords) {
      loadRecords();
      loadDashboardStats();
    }
    if (options.autoHighRiskAlert && String(result.risk_level || "").includes("高")) {
      speakText("检测到高风险缺陷，请及时人工复核。");
    }
  }

  function setSelectionStatus(message, isError = false) {
    els.selectedImagesStatus.textContent = message;
    els.selectedImagesStatus.style.color = isError ? "#fecaca" : "";
  }

  function updateSelectedImagesStatus() {
    selectedFiles = Array.from(els.imageInput.files || []);
    const count = selectedFiles.length;
    setSelectionStatus(count ? `已选择 ${count} 张图片。` : "等待选择图片。");
  }

  async function runImageDetect() {
    selectedFiles = Array.from(els.imageInput.files || []);
    if (!selectedFiles.length) {
      setSelectionStatus("请先选择图片。", true);
      return;
    }
    if (detecting) return;
    detecting = true;
    batchResults = [];
    currentResultIndex = 0;
    updatePager();
    els.startDetectBtn.disabled = true;
    setSelectionStatus(`正在检测 0 / ${selectedFiles.length} ...`);
    let success = 0;
    let failed = 0;
    try {
      for (let index = 0; index < selectedFiles.length; index += 1) {
        const file = selectedFiles[index];
        const formData = new FormData();
        formData.append("images", file);
        setSelectionStatus(`正在检测 ${index} / ${selectedFiles.length} ...`);
        const startedAt = performance.now();
        console.log("[detect] frontend calling /api/batch_detect", { index: index + 1, total: selectedFiles.length, filename: file.name });
        try {
          const response = await fetch("/api/batch_detect", {
            method: "POST",
            body: formData
          });
          console.log(`[detect] /api/batch_detect item ${index + 1} cost: ${((performance.now() - startedAt) / 1000).toFixed(2)}s`);
          const data = await response.json();
          console.log("[detect] backend batch item response", data);
          if (!data.ok || !(data.results || []).length) {
            throw new Error(data.error || (data.errors && data.errors[0] && data.errors[0].error) || "检测失败");
          }
          const result = data.results[0];
          batchResults.push(result);
          success += 1;
          currentResultIndex = batchResults.length - 1;
          renderInspectionResult(currentResultIndex, { autoHighRiskAlert: index === 0 });
          requestQwenAdvice(currentResultIndex);
        } catch (err) {
          failed += 1;
          const objectUrl = URL.createObjectURL(file);
          batchResults.push({
            ok: false,
            original_url: objectUrl,
            image_source: "批量上传",
            fault_raw_label: "detect_failed",
            fault_name_cn: "检测失败",
            fault_type: "检测失败",
            risk_level: "待复核",
            confidence: "-",
            processing_status: "待处理",
            advice_summary: "该图片检测失败，请检查图片格式或稍后重试。",
            advice: "该图片检测失败，请检查图片格式或稍后重试。",
            advice_source: "规则知识库兜底",
            error: err.message || "检测失败"
          });
          currentResultIndex = batchResults.length - 1;
          renderInspectionResult(currentResultIndex);
        }
        setSelectionStatus(`正在检测 ${index + 1} / ${selectedFiles.length} ...`);
      }
      if (batchResults.length) renderInspectionResult(0);
      setSelectionStatus(`检测完成：成功 ${success} 张，失败 ${failed} 张。`, failed > 0);
      loadRecords();
      loadDashboardStats();
    } catch (err) {
      setSelectionStatus("检测失败，请稍后重试。", true);
    } finally {
      detecting = false;
      els.startDetectBtn.disabled = false;
    }
  }

  function buildQwenPayload(result) {
    return {
      device_raw_label: result.device_raw_label || "",
      device_name_cn: result.device_name_cn || result.device_type || "",
      device_type: result.device_type || result.device_name_cn || "",
      fault_raw_label: result.fault_raw_label || "",
      fault_name_cn: result.fault_name_cn || result.fault_type || "",
      fault_type: result.fault_type || result.fault_name_cn || "",
      risk_level: result.risk_level || "",
      confidence: result.confidence || "",
      processing_status: result.processing_status || "",
      device_confidence: result.device_confidence || "",
      anomaly_confidence: result.anomaly_confidence || "",
      classifier_confidence: result.classifier_confidence || ""
    };
  }

  async function requestQwenAdvice(index) {
    const result = batchResults[index];
    if (!result || result.ok === false || result.qwen_requested || result.llm_available === true) return;
    if (result.qwen_available === false) {
      batchResults[index] = {
        ...result,
        qwen_requested: true,
        qwen_status: "disabled",
        qwen_message: "Qwen 建议暂不可用，已使用规则知识库兜底。"
      };
      if (currentResultIndex === index) renderInspectionResult(index);
      return;
    }

    batchResults[index] = {
      ...result,
      qwen_requested: true,
      qwen_status: "loading"
    };
    if (currentResultIndex === index) renderInspectionResult(index);

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 60000);
    try {
      console.log("[qwen] frontend calling /api/qwen_repair_advice", { index, payload: buildQwenPayload(batchResults[index]) });
      const response = await fetch("/api/qwen_repair_advice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildQwenPayload(batchResults[index])),
        signal: controller.signal
      });
      const data = await response.json();
      console.log("[qwen] backend response", { index, data });
      batchResults[index] = {
        ...batchResults[index],
        llm_available: data.llm_available === true,
        llm_advice: data.llm_advice || batchResults[index].llm_advice || "",
        llm_model: data.llm_model || "",
        advice_source: data.advice_source || (data.llm_available ? "Qwen LoRA" : "规则知识库兜底"),
        qwen_status: data.qwen_status || (data.llm_available ? "ready" : "failed"),
        qwen_message: data.message || ""
      };
    } catch (err) {
      batchResults[index] = {
        ...batchResults[index],
        llm_available: false,
        advice_source: "规则知识库兜底",
        qwen_status: err.name === "AbortError" ? "timeout" : "failed",
        qwen_message: "Qwen 超时或不可用，已使用规则建议。"
      };
    } finally {
      window.clearTimeout(timeoutId);
      if (currentResultIndex === index) renderInspectionResult(index);
    }
  }

  function updatePager() {
    if (!els.resultPager) return;
    const total = batchResults.length;
    els.resultPager.hidden = total <= 1;
    if (total <= 1) return;
    els.resultPageLabel.textContent = `${currentResultIndex + 1} / ${total}`;
    els.prevResultBtn.disabled = currentResultIndex <= 0;
    els.nextResultBtn.disabled = currentResultIndex >= total - 1;
    els.resultPageNumbers.innerHTML = batchResults.map((_, index) => (
      `<button type="button" class="page-number${index === currentResultIndex ? " active" : ""}" data-page-index="${index}">${index + 1}</button>`
    )).join("");
    els.resultPageNumbers.querySelectorAll("button[data-page-index]").forEach((button) => {
      button.addEventListener("click", () => renderInspectionResult(Number(button.dataset.pageIndex)));
    });
  }

  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      openServerCamera();
      return;
    }
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      cameraMode = "browser";
      els.video.srcObject = cameraStream;
      els.video.hidden = false;
      els.serverStream.hidden = true;
      els.originalImage.hidden = true;
      els.originalPlaceholder.hidden = true;
      els.snapshotBtn.disabled = false;
      els.startRealtimeBtn.disabled = false;
      els.openCameraBtn.disabled = true;
      setVoiceStatus("摄像头已接入，可抓拍检测或开始实时巡检。");
    } catch (err) {
      openServerCamera();
    }
  }

  function openServerCamera() {
    cameraMode = "server";
    els.video.hidden = true;
    els.originalImage.hidden = true;
    els.serverStream.src = `/camera_feed?t=${Date.now()}`;
    els.serverStream.hidden = false;
    els.originalPlaceholder.hidden = true;
    cameraStream = true;
    els.snapshotBtn.disabled = false;
    els.startRealtimeBtn.disabled = false;
    els.openCameraBtn.disabled = true;
    setVoiceStatus("已接入开发板摄像头，可执行抓拍或实时巡检。");
  }

  function captureFrame() {
    if (!els.video.videoWidth || !els.video.videoHeight) {
      throw new Error("摄像头画面尚未就绪");
    }
    els.canvas.width = els.video.videoWidth;
    els.canvas.height = els.video.videoHeight;
    els.canvas.getContext("2d").drawImage(els.video, 0, 0, els.canvas.width, els.canvas.height);
    return els.canvas.toDataURL("image/jpeg", 0.85);
  }

  async function detectCurrentFrame() {
    if (detecting) return;
    detecting = true;
    els.snapshotBtn.disabled = true;
    setVoiceStatus("正在执行检测...");
    try {
      let response;
      const startedAt = performance.now();
      if (cameraMode === "server") {
        console.log("[detect] frontend calling /api/detect_server_camera");
        response = await fetch("/api/detect_server_camera", { method: "POST" });
      } else {
        console.log("[detect] frontend calling /api/detect_frame");
        response = await fetch("/api/detect_frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: captureFrame() })
        });
      }
      console.log(`[detect] camera detect cost: ${((performance.now() - startedAt) / 1000).toFixed(2)}s`);
      const data = await response.json();
      if (!data.ok) throw new Error(data.error || "检测失败");
      batchResults = [data.result];
      currentResultIndex = 0;
      renderInspectionResult(0, { autoHighRiskAlert: true, refreshRecords: true });
      requestQwenAdvice(0);
      setVoiceStatus("检测完成。");
    } catch (err) {
      setVoiceStatus("检测失败，请检查摄像头后重试。", "error");
    } finally {
      detecting = false;
      els.snapshotBtn.disabled = !cameraStream;
    }
  }

  function startRealtime() {
    if (!cameraStream || realtimeTimer) return;
    els.startRealtimeBtn.disabled = true;
    els.stopRealtimeBtn.disabled = false;
    setVoiceStatus("实时巡检已启动。");
    detectCurrentFrame();
    realtimeTimer = setInterval(detectCurrentFrame, 3000);
  }

  function stopRealtime() {
    if (realtimeTimer) {
      clearInterval(realtimeTimer);
      realtimeTimer = null;
    }
    els.startRealtimeBtn.disabled = !cameraStream;
    els.stopRealtimeBtn.disabled = true;
    setVoiceStatus("实时巡检已停止。");
  }

  async function copyAdvice() {
    const text = getCurrentAdviceText();
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setVoiceStatus("维修建议已复制。");
  }

  function getCurrentAdviceText() {
    if (!currentResult) return "";
    return getDisplayedAdvice(currentResult).text || "";
  }

  function buildResultSpeech() {
    if (!currentResult) return "当前还没有检测结果。";
    const device = getDeviceType(currentResult) || "设备待确认";
    const fault = currentResult.fault_name_cn || currentResult.fault_type || "未知故障";
    const risk = currentResult.risk_level || "未知风险";
    const status = currentResult.processing_status || defaultProcessingStatus(risk);
    const advice = currentResult.advice_summary || currentResult.advice || "建议人工复核。";
    return `最近一次检测结果：设备为${device}，故障为${fault}，风险等级为${risk}，处理状态为${status}。${advice}`;
  }

  function speakResult() {
    speakText(buildResultSpeech());
  }

  function speakAdvice() {
    speakText(getCurrentAdviceText());
  }

  function speakText(text) {
    if (!text) return;
    if (!window.speechSynthesis) {
      setVoiceStatus("当前浏览器不支持语音播报。", "warning");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "zh-CN";
    window.speechSynthesis.speak(utterance);
  }

  function setVoiceStatus(message, level = "") {
    els.voiceStatus.textContent = message;
    els.voiceStatus.className = `voice-status${level ? ` ${level}` : ""}`;
  }

  function initVoiceRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      voiceSupported = false;
      els.voiceCommandBtn.disabled = true;
      setVoiceStatus("当前浏览器不支持语音识别，可继续使用按钮操作。", "warning");
      return;
    }
    voiceSupported = true;
    recognition = new SpeechRecognition();
    recognition.lang = "zh-CN";
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.onstart = () => {
      els.voiceCommandBtn.classList.add("listening");
      setVoiceStatus("正在监听语音指令...");
    };
    recognition.onresult = (event) => {
      const command = Array.from(event.results)
        .map((result) => result[0] && result[0].transcript)
        .filter(Boolean)
        .join("")
        .replace(/\s+/g, "");
      handleVoiceCommand(command);
    };
    recognition.onerror = () => setVoiceStatus("语音识别失败，请使用按钮操作。", "error");
    recognition.onend = () => els.voiceCommandBtn.classList.remove("listening");
  }

  function startVoiceCommand() {
    if (!voiceSupported || !recognition) {
      setVoiceStatus("当前浏览器不支持语音识别。", "warning");
      return;
    }
    try {
      recognition.start();
    } catch (err) {
      setVoiceStatus("语音识别暂时无法启动。", "error");
    }
  }

  function handleVoiceCommand(command) {
    if (command.includes("开始实时巡检")) return startRealtime();
    if (command.includes("停止巡检")) return stopRealtime();
    if (command.includes("开始检测")) return cameraStream ? detectCurrentFrame() : runImageDetect();
    if (command.includes("选择图片") || command.includes("上传检测")) return focusImageArea();
    if (command.includes("播报结果")) return speakResult();
    setVoiceStatus(`未匹配指令：${command}`, "warning");
  }

  function focusImageArea() {
    els.imagePickerLabel.scrollIntoView({ behavior: "smooth", block: "center" });
    els.imagePickerLabel.focus({ preventScroll: true });
    setVoiceStatus("已定位到图像采集与检测区域。");
  }

  function statusOptions(selected) {
    return PROCESSING_STATUSES.map((status) => (
      `<option value="${status}"${status === selected ? " selected" : ""}>${status}</option>`
    )).join("");
  }

  function recordImage(record) {
    return record.result_url || record.image_url || record.original_url || "";
  }

  function showRecordInDetect(record) {
    if (!record) return;
    batchResults = [{
      ...record,
      original_url: record.original_url || record.image_url || "",
      result_url: record.result_url || record.image_url || "",
      image_source: record.image_source || "历史记录",
      qwen_available: true,
      qwen_requested: false,
      qwen_status: "pending",
      llm_available: false,
      llm_advice: "",
      advice_source: "Qwen LoRA"
    }];
    currentResultIndex = 0;
    renderInspectionResult(0);
    requestQwenAdvice(0);
    document.getElementById("detect")?.scrollIntoView({ behavior: "smooth", block: "start" });
    setVoiceStatus("已将历史记录展示到图像检测区域。");
  }

  function renderRecords(records) {
    if (!records.length) {
      els.recordsBody.innerHTML = '<tr><td colspan="9">暂无巡检记录。</td></tr>';
      return;
    }
    els.recordsBody.innerHTML = records.map((record) => {
      const status = record.processing_status || defaultProcessingStatus(record.risk_level);
      const imageUrl = recordImage(record);
      const recordJson = escapeHtml(JSON.stringify(record));
      return `
        <tr data-record-json="${recordJson}">
          <td><input type="checkbox" class="record-checkbox" value="${escapeHtml(record.id)}" aria-label="选择记录"></td>
          <td>${escapeHtml(record.record_time || "-")}</td>
          <td>${imageUrl ? `<button type="button" class="thumb-button show-record" aria-label="在检测区查看历史记录"><img class="thumb" src="${escapeHtml(imageUrl)}" alt="巡检图像"></button>` : "-"}</td>
          <td>${escapeHtml(isUnknownDevice(record.device_raw_label) || isUnknownDevice(record.device_name_cn) || isUnknownDevice(record.device_type) ? "设备待确认" : (record.device_name_cn || record.device_type || "-"))}</td>
          <td>${escapeHtml(record.fault_name_cn || record.fault_type || "-")}</td>
          <td>${escapeHtml(displayConfidence(record.confidence, record.fault_raw_label))}</td>
          <td>${riskBadgeHtml(record.risk_level)}</td>
          <td>
            <select class="status-select" data-id="${escapeHtml(record.id)}">
              ${statusOptions(status)}
            </select>
          </td>
          <td><button type="button" class="table-action danger delete-record" data-id="${escapeHtml(record.id)}">删除</button></td>
        </tr>
      `;
    }).join("");
    bindRecordRowActions();
  }

  function filteredRecords(records) {
    const statusFilter = els.recordStatusFilter.value;
    const riskFilter = els.recordRiskFilter.value;
    return records.filter((record) => {
      const status = record.processing_status || defaultProcessingStatus(record.risk_level);
      const statusOk = !statusFilter || status === statusFilter;
      const riskOk = !riskFilter || record.risk_level === riskFilter;
      return statusOk && riskOk;
    });
  }

  async function loadRecords() {
    try {
      const response = await fetch("/api/records?limit=500");
      const data = await response.json();
      if (!data.ok) throw new Error("records failed");
      renderRecords(filteredRecords(data.records || []));
    } catch (err) {
      renderRecords(fallbackRecords);
    }
  }

  function bindRecordRowActions() {
    els.recordsBody.querySelectorAll(".status-select").forEach((select) => {
      select.addEventListener("change", () => updateRecordStatus(select.dataset.id, select.value));
    });
    els.recordsBody.querySelectorAll(".delete-record").forEach((button) => {
      button.addEventListener("click", () => deleteRecord(button.dataset.id));
    });
    els.recordsBody.querySelectorAll(".show-record").forEach((button) => {
      button.addEventListener("click", () => {
        const row = button.closest("tr");
        try {
          showRecordInDetect(JSON.parse(row?.dataset.recordJson || "{}"));
        } catch (err) {
          setVoiceStatus("历史记录读取失败。", "error");
        }
      });
    });
    if (els.selectAllRecords) els.selectAllRecords.checked = false;
  }

  async function updateRecordStatus(id, status) {
    try {
      const response = await fetch(`/api/records/${encodeURIComponent(id)}/status`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ processing_status: status })
      });
      const data = await response.json();
      if (!data.ok) throw new Error(data.error || "状态保存失败");
      setVoiceStatus("处理状态已保存。");
      loadDashboardStats();
    } catch (err) {
      setVoiceStatus(err.message || "处理状态保存失败。", "error");
      loadRecords();
    }
  }

  async function deleteRecord(id) {
    if (!window.confirm("确认删除这条历史记录？")) return;
    try {
      const response = await fetch(`/api/records/${encodeURIComponent(id)}`, { method: "DELETE" });
      const data = await response.json();
      if (!data.ok) throw new Error(data.error || "删除失败");
      setVoiceStatus("历史记录已删除。");
      loadRecords();
      loadDashboardStats();
    } catch (err) {
      setVoiceStatus(err.message || "历史记录删除失败。", "error");
    }
  }

  async function deleteSelectedRecords() {
    const ids = Array.from(els.recordsBody.querySelectorAll(".record-checkbox:checked")).map((box) => Number(box.value));
    if (!ids.length) {
      setVoiceStatus("请先选择要删除的历史记录。", "warning");
      return;
    }
    if (!window.confirm(`确认删除选中的 ${ids.length} 条历史记录？`)) return;
    try {
      const response = await fetch("/api/records/delete_batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids })
      });
      const data = await response.json();
      if (!data.ok) throw new Error(data.error || "批量删除失败");
      setVoiceStatus(`已删除 ${data.deleted || 0} 条历史记录。`);
      loadRecords();
      loadDashboardStats();
    } catch (err) {
      setVoiceStatus(err.message || "批量删除失败。", "error");
    }
  }

  async function loadDashboardStats() {
    try {
      const response = await fetch("/api/dashboard_stats");
      const data = await response.json();
      if (!data.ok) throw new Error("stats failed");
      updateStats(data.stats);
    } catch (err) {
      updateFallbackStats();
    }
  }

  function updateStats(stats) {
    setText(els.todayInspectionCount, String(stats.today_count || 0));
    setText(els.totalInspectionCount, String(stats.total_count || 0));
    setText(els.defectCount, String(stats.defect_count || 0));
    setText(els.highRiskCount, String(stats.high_risk_count || 0));
    setText(els.pendingRecordCount, String(stats.pending_record_count || 0));
    setText(els.avgConfidence, Number(stats.avg_confidence || 0).toFixed(3));
    renderCharts(stats.risk_distribution || [], stats.fault_distribution || []);
  }

  function updateFallbackStats() {
    setText(els.todayInspectionCount, "0");
    setText(els.totalInspectionCount, "0");
    setText(els.defectCount, "0");
    setText(els.highRiskCount, "0");
    setText(els.pendingRecordCount, "0");
    setText(els.avgConfidence, "0.000");
    renderCharts([], []);
  }

  function renderCharts(riskDistribution, faultDistribution) {
    if (!window.Chart || !els.riskChart || !els.faultChart) return;
    const riskLabels = riskDistribution.map((item) => item.name);
    const riskValues = riskDistribution.map((item) => item.value);
    const faultLabels = faultDistribution.map((item) => item.name);
    const faultValues = faultDistribution.map((item) => item.value);

    if (riskChartInstance) riskChartInstance.destroy();
    if (faultChartInstance) faultChartInstance.destroy();

    riskChartInstance = new Chart(els.riskChart, {
      type: "doughnut",
      data: {
        labels: riskLabels,
        datasets: [{
          data: riskValues,
          backgroundColor: ["#22c55e", "#f97316", "#ef4444", "#64748b"]
        }]
      },
      options: chartOptions()
    });

    faultChartInstance = new Chart(els.faultChart, {
      type: "bar",
      data: {
        labels: faultLabels,
        datasets: [{
          label: "数量",
          data: faultValues,
          backgroundColor: "#38bdf8"
        }]
      },
      options: chartOptions()
    });
  }

  function chartOptions() {
    return {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: "#dbeafe" }
        }
      },
      scales: {
        x: { ticks: { color: "#dbeafe" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y: { ticks: { color: "#dbeafe", precision: 0 }, grid: { color: "rgba(148,163,184,0.12)" } }
      }
    };
  }

  function bindEvents() {
    els.imageInput.addEventListener("change", updateSelectedImagesStatus);
    els.startDetectBtn.addEventListener("click", runImageDetect);
    els.openCameraBtn.addEventListener("click", openCamera);
    els.snapshotBtn.addEventListener("click", detectCurrentFrame);
    els.startRealtimeBtn.addEventListener("click", startRealtime);
    els.stopRealtimeBtn.addEventListener("click", stopRealtime);
    els.voiceCommandBtn.addEventListener("click", startVoiceCommand);
    els.speakResultBtn.addEventListener("click", speakResult);
    els.copyAdviceBtn.addEventListener("click", copyAdvice);
    els.speakAdviceBtn.addEventListener("click", speakAdvice);
    els.prevResultBtn.addEventListener("click", () => renderInspectionResult(currentResultIndex - 1));
    els.nextResultBtn.addEventListener("click", () => renderInspectionResult(currentResultIndex + 1));
    els.refreshRecordsBtn.addEventListener("click", loadRecords);
    els.recordStatusFilter.addEventListener("change", loadRecords);
    els.recordRiskFilter.addEventListener("change", loadRecords);
    els.deleteSelectedRecordsBtn.addEventListener("click", deleteSelectedRecords);
    els.selectAllRecords.addEventListener("change", () => {
      els.recordsBody.querySelectorAll(".record-checkbox").forEach((box) => {
        box.checked = els.selectAllRecords.checked;
      });
    });
  }

  function init() {
    bindEvents();
    updateClock();
    setInterval(updateClock, 1000);
    renderRecords(fallbackRecords);
    updateFallbackStats();
    const initialResult = readInitialResult();
    if (initialResult) {
      updateResult(initialResult, { autoHighRiskAlert: true });
    }
    initVoiceRecognition();
    loadRecords();
    loadDashboardStats();
  }

  init();
})();
