import { useEffect, useRef, useState } from "react";

const API_BASE = getApiBase();

const defaultStatuses = [
  { key: "api", label: "API", description: "Connection to the FastAPI service.", value: "Checking", tone: "idle" },
  { key: "dataset", label: "Dataset", description: "HAM10000 training CSV availability.", value: "Checking", tone: "idle" },
  { key: "ann", label: "ANN Model", description: "Flattened-pixel classifier readiness.", value: "Checking", tone: "idle" },
  { key: "cnn", label: "CNN Model", description: "Image-based classifier readiness.", value: "Checking", tone: "idle" },
];

const queueTimes = ["08:00", "08:20", "08:40", "09:00"];
const fallbackChart = [
  { code: "mel", name: "Melanoma", probability: 0.74 },
  { code: "bcc", name: "Basal cell carcinoma", probability: 0.58 },
  { code: "akiec", name: "Actinic keratoses", probability: 0.44 },
  { code: "bkl", name: "Benign keratosis-like lesions", probability: 0.31 },
  { code: "nv", name: "Melanocytic nevi", probability: 0.23 },
];

function App() {
  const fileInputRef = useRef(null);
  const [statuses, setStatuses] = useState(defaultStatuses);
  const [labels, setLabels] = useState([]);
  const [isLabelsLoading, setIsLabelsLoading] = useState(true);
  const [labelsError, setLabelsError] = useState("");
  const [selectedModel, setSelectedModel] = useState("ensemble");
  const [imageFile, setImageFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isStatusLoading, setIsStatusLoading] = useState(true);
  const [statusMessage, setStatusMessage] = useState("");
  const [predictMessage, setPredictMessage] = useState("Upload an image to begin.");
  const [prediction, setPrediction] = useState(null);
  const [trainingMessage, setTrainingMessage] = useState("Training has not started in this session.");
  const [trainingMetrics, setTrainingMetrics] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [isTraining, setIsTraining] = useState(false);

  useEffect(() => {
    loadSystemState();
    loadLabels();
  }, []);

  useEffect(() => {
    if (!imageFile) {
      setPreviewUrl("");
      return;
    }
    const nextPreviewUrl = URL.createObjectURL(imageFile);
    setPreviewUrl(nextPreviewUrl);
    return () => URL.revokeObjectURL(nextPreviewUrl);
  }, [imageFile]);

  async function loadSystemState() {
    setIsStatusLoading(true);
    setStatusMessage("");
    setStatuses((current) => current.map((status) => ({ ...status, value: "Checking", tone: "idle" })));
    try {
      const [healthResponse, modelStatusResponse] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/models/status`),
      ]);
      if (!healthResponse.ok || !modelStatusResponse.ok) {
        throw new Error("Unable to load backend state.");
      }
      const health = await healthResponse.json();
      const modelStatus = await modelStatusResponse.json();
      setStatuses([
        { key: "api", label: "API", description: "Connection to the FastAPI service.", value: "Online", tone: "ready" },
        { key: "dataset", label: "Dataset", description: "HAM10000 training CSV availability.", value: health.dataset_present ? "Ready" : "Missing", tone: health.dataset_present ? "ready" : "missing" },
        { key: "ann", label: "ANN Model", description: "Flattened-pixel classifier readiness.", value: modelStatus.ann_model_present ? "Ready" : "Missing", tone: modelStatus.ann_model_present ? "ready" : "missing" },
        { key: "cnn", label: "CNN Model", description: "Image-based classifier readiness.", value: modelStatus.cnn_model_present ? "Ready" : "Missing", tone: modelStatus.cnn_model_present ? "ready" : "missing" },
      ]);
      setStatusMessage("Backend state is current.");
    } catch {
      setStatuses([
        { key: "api", label: "API", description: "Connection to the FastAPI service.", value: "Offline", tone: "missing" },
        { key: "dataset", label: "Dataset", description: "HAM10000 training CSV availability.", value: "Unknown", tone: "idle" },
        { key: "ann", label: "ANN Model", description: "Flattened-pixel classifier readiness.", value: "Unknown", tone: "idle" },
        { key: "cnn", label: "CNN Model", description: "Image-based classifier readiness.", value: "Unknown", tone: "idle" },
      ]);
      setStatusMessage("Backend could not be reached.");
    } finally {
      setIsStatusLoading(false);
    }
  }

  async function loadLabels() {
    setIsLabelsLoading(true);
    setLabelsError("");
    try {
      const response = await fetch(`${API_BASE}/api/labels`);
      if (!response.ok) {
        throw new Error("Unable to load labels.");
      }
      setLabels(await response.json());
    } catch {
      setLabels([]);
      setLabelsError("Class labels are not available right now.");
    } finally {
      setIsLabelsLoading(false);
    }
  }

  function applySelectedFile(file) {
    setImageFile(file);
    setPrediction(null);
    setPredictMessage(file ? "Ready to run prediction." : "Upload an image to begin.");
    if (!file && fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function openFilePicker() {
    fileInputRef.current?.click();
  }

  function handleFileChange(event) {
    const [file] = event.target.files || [];
    applySelectedFile(file || null);
  }

  function handleUploadKeyDown(event) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openFilePicker();
    }
  }

  function handleDragOver(event) {
    event.preventDefault();
    if (!isDragging) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event) {
    event.preventDefault();
    if (event.currentTarget.contains(event.relatedTarget)) {
      return;
    }
    setIsDragging(false);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    const [file] = Array.from(event.dataTransfer.files || []).filter((item) => item.type.startsWith("image/"));
    if (!file) {
      setPredictMessage("Drop a PNG or JPG image file to continue.");
      return;
    }
    applySelectedFile(file);
  }

  async function handlePredict() {
    if (!imageFile) {
      setPredictMessage("Select an image before running prediction.");
      return;
    }
    setIsPredicting(true);
    setPredictMessage("Running prediction...");
    try {
      const formData = new FormData();
      formData.append("image", imageFile);
      const response = await fetch(`${API_BASE}/api/predict?model=${selectedModel}`, { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Prediction failed.");
      }
      setPrediction(payload);
      setPredictMessage("Prediction complete.");
    } catch (error) {
      setPredictMessage(error.message);
    } finally {
      setIsPredicting(false);
    }
  }

  async function handleTrain() {
    setIsTraining(true);
    setTrainingMetrics(null);
    setTrainingMessage("Training started. This can take a while.");
    try {
      const response = await fetch(`${API_BASE}/api/models/train`, { method: "POST" });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Training failed.");
      }
      setTrainingMessage(payload.message);
      setTrainingMetrics(payload);
      await loadSystemState();
    } catch (error) {
      setTrainingMessage(error.message);
    } finally {
      setIsTraining(false);
    }
  }

  const readyCount = statuses.filter((status) => status.tone === "ready").length;
  const topPrediction = prediction?.top_prediction;
  const chartEntries = prediction?.predictions?.slice(0, 5) || fallbackChart;
  const heroLabels = (labels.length ? labels : fallbackChart).slice(0, 4);
  const risk = getRiskProfile(topPrediction);

  return (
    <div className="min-h-screen bg-mist text-ink">
      <div className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top_left,rgba(255,255,255,0.75),transparent_34rem),radial-gradient(circle_at_85%_18%,rgba(134,214,29,0.18),transparent_18rem),radial-gradient(circle_at_15%_82%,rgba(82,113,87,0.14),transparent_22rem)]" />
        <div className="relative mx-auto max-w-[1440px] px-4 py-5 sm:px-6 lg:px-8">
          <input ref={fileInputRef} type="file" accept="image/*" onChange={handleFileChange} className="hidden" />

          <header className="flex flex-wrap items-center justify-between gap-4 animate-rise">
            <div className="rounded-full border border-white/70 bg-white/70 px-4 py-3 shadow-halo">
              <p className="text-[11px] uppercase tracking-[0.3em] text-sage">Skin Analysis Lab</p>
              <p className="mt-1 text-sm font-medium text-ink/80">Mobile-inspired AI lesion review</p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <div className="rounded-full border border-white/70 bg-white/70 px-4 py-3 shadow-halo">
                <p className="text-[11px] uppercase tracking-[0.22em] text-sage">System</p>
                <p className="mt-1 text-sm font-medium text-ink/80">{isStatusLoading ? "Refreshing..." : `${readyCount}/4 ready`}</p>
              </div>
              <button type="button" onClick={loadSystemState} className="rounded-full border border-white/70 bg-white/70 px-5 py-3 text-sm font-medium text-ink transition hover:-translate-y-0.5 hover:bg-white">
                Refresh system
              </button>
            </div>
          </header>

          <section className="relative mt-6 overflow-hidden rounded-[42px] border border-white/70 bg-white/45 p-5 shadow-soft backdrop-blur-2xl sm:p-8">
            <div className="relative grid gap-10 xl:grid-cols-[0.92fr_1.08fr] xl:items-center">
              <div className="max-w-2xl">
                <div className="inline-flex rounded-full border border-white/70 bg-white/80 px-4 py-2 text-xs uppercase tracking-[0.32em] text-sage">Inspired by your reference</div>
                <h1 className="mt-6 max-w-[11ch] font-display text-5xl leading-[0.92] sm:text-6xl lg:text-7xl">Softer clinical UI with mobile-card energy.</h1>
                <p className="mt-6 text-base leading-8 text-ink/70 sm:text-lg">Rounded phone shells, a brighter medical green accent, stacked stat cards, and a scan-first layout now shape the app while keeping your real backend workflow intact.</p>
                <div className="mt-7 flex flex-wrap gap-3">
                  <button type="button" onClick={openFilePicker} className="rounded-full bg-lime px-6 py-4 text-sm font-semibold text-forest shadow-halo transition hover:-translate-y-0.5">Upload lesion image</button>
                  <a href="#results" className="rounded-full border border-white/70 bg-white/80 px-6 py-4 text-sm font-semibold text-ink transition hover:-translate-y-0.5 hover:bg-white">Jump to analysis</a>
                </div>
                <div className="mt-8 grid gap-3 sm:grid-cols-3">
                  <MiniStat label="Ready systems" value={`${readyCount}/4`} />
                  <MiniStat label="Active model" value={selectedModel.toUpperCase()} dark />
                  <MiniStat label="Current scan" value={topPrediction ? formatProbability(topPrediction.probability) : "Idle"} />
                </div>
                <div className="mt-8 rounded-[32px] bg-forest p-6 text-white shadow-device">
                  <p className="text-xs uppercase tracking-[0.28em] text-white/55">Session pulse</p>
                  <h2 className="mt-3 font-display text-3xl">{topPrediction ? topPrediction.name : "Waiting for live scan"}</h2>
                  <p className="mt-4 text-sm leading-7 text-white/78">{topPrediction ? `${risk.note} Confidence: ${formatProbability(topPrediction.probability)}.` : "Drop in an image or browse from your device to populate live diagnosis output."}</p>
                  <div className="mt-5 flex flex-wrap gap-2">
                    {heroLabels.map((label) => (
                      <span key={label.code} className="rounded-full border border-white/10 bg-white/8 px-3 py-2 text-xs uppercase tracking-[0.2em] text-white/72">{label.code}</span>
                    ))}
                  </div>
                </div>
              </div>

              <div className="mx-auto grid w-full max-w-[760px] gap-4 sm:relative sm:block sm:min-h-[850px]">
                <PanelPhone className="sm:absolute sm:left-0 sm:top-[110px] sm:w-[235px] md:w-[250px] animate-float">
                  <p className="mt-4 text-sm font-semibold text-ink/75">Clinic checks</p>
                  <div className="mt-5 space-y-3">
                    {statuses.map((item, index) => (
                      <article key={item.key} className="rounded-[24px] border border-line/80 bg-white/80 p-3 shadow-halo">
                        <div className="flex gap-3">
                          <div className="pt-1 text-[11px] font-semibold uppercase tracking-[0.18em] text-sage">{queueTimes[index]}</div>
                          <div className="min-w-0 flex-1">
                            <div className="flex items-start justify-between gap-3">
                              <div className="min-w-0">
                                <p className="truncate text-sm font-semibold">{item.label}</p>
                                <p className="mt-1 text-[11px] leading-5 text-ink/55">{item.description}</p>
                              </div>
                              <span className={`mt-1 h-2.5 w-2.5 rounded-full ${toneDot(item.tone)}`} />
                            </div>
                            <p className={`mt-2 text-[11px] font-semibold uppercase tracking-[0.18em] ${toneText(item.tone)}`}>{item.value}</p>
                          </div>
                        </div>
                      </article>
                    ))}
                  </div>
                </PanelPhone>

                <PanelPhone className="sm:absolute sm:left-[28%] sm:top-0 sm:w-[300px] md:w-[328px] animate-float [animation-delay:320ms]">
                  <div className="mt-4 flex items-center justify-between">
                    <div>
                      <p className="text-xs uppercase tracking-[0.28em] text-sage">Live scanner</p>
                      <p className="mt-2 text-lg font-semibold">Lens capture</p>
                    </div>
                    <span className="rounded-full bg-white px-3 py-2 text-xs font-semibold uppercase tracking-[0.2em] text-sage shadow-halo">{selectedModel}</span>
                  </div>
                  <div role="button" tabIndex={0} onClick={openFilePicker} onKeyDown={handleUploadKeyDown} onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop} className={`mt-6 rounded-[34px] bg-[linear-gradient(180deg,#f8faf5_0%,#e7efe5_100%)] p-4 ${isDragging ? "ring-2 ring-lime/70 ring-offset-4 ring-offset-foam" : ""}`}>
                    <div className="relative flex h-[260px] items-center justify-center overflow-hidden rounded-[30px] bg-[radial-gradient(circle_at_50%_35%,rgba(134,214,29,0.3),transparent_32%),linear-gradient(180deg,#f7f8f4_0%,#ebefe6_100%)] shadow-halo sm:h-[320px]">
                      {previewUrl ? <img src={previewUrl} alt="Selected lesion" className="absolute inset-0 h-full w-full object-cover" /> : <div className="px-8 text-center text-sm leading-6 text-ink/62">Drop an image here or tap to browse from your device.</div>}
                      <div className="pointer-events-none absolute inset-6 rounded-[28px] border border-white/80" />
                      <ScanCorner className="left-7 top-7" />
                      <ScanCorner className="right-7 top-7 rotate-90" />
                      <ScanCorner className="bottom-7 left-7 -rotate-90" />
                      <ScanCorner className="bottom-7 right-7 rotate-180" />
                      <div className="pointer-events-none absolute left-8 right-8 top-1/2 h-[3px] -translate-y-1/2 rounded-full bg-white/90 shadow-[0_0_26px_rgba(255,255,255,0.95)] animate-scan" />
                    </div>
                  </div>
                  <div className="mt-5 grid gap-3 sm:grid-cols-[1fr_auto] sm:items-center">
                    <div>
                      <p className="text-sm font-semibold">{imageFile ? imageFile.name : "No image selected"}</p>
                      <p className="mt-1 text-sm leading-6 text-ink/58">{imageFile ? `${formatFileSize(imageFile.size)} loaded for ${selectedModel.toUpperCase()} inference.` : "Best results come from a clear lesion-centered image."}</p>
                    </div>
                    <button type="button" onClick={handlePredict} disabled={isPredicting} className="rounded-full bg-lime px-5 py-3 text-sm font-semibold text-forest transition hover:-translate-y-0.5 disabled:cursor-progress disabled:opacity-60">
                      {isPredicting ? "Scanning..." : "Run scan"}
                    </button>
                  </div>
                </PanelPhone>

                <article className="overflow-hidden rounded-[40px] border border-white/10 bg-forest p-4 text-white shadow-device backdrop-blur-xl sm:absolute sm:right-0 sm:top-[92px] sm:w-[250px] md:w-[272px] animate-float [animation-delay:560ms]">
                  <div className="flex items-center justify-between text-[11px] font-semibold">
                    <span>9:41</span>
                    <div className="h-5 w-14 rounded-full bg-white/12" />
                  </div>
                  <div className="mt-4 flex items-start justify-between gap-3">
                    <div>
                      <p className="text-xs uppercase tracking-[0.28em] text-white/45">Model stats</p>
                      <h3 className="mt-3 font-display text-3xl leading-tight">{topPrediction ? topPrediction.name : "Awaiting scan"}</h3>
                    </div>
                    <strong className="text-lg">{topPrediction ? formatProbability(topPrediction.probability) : "--"}</strong>
                  </div>
                  <div className="mt-5 rounded-[28px] bg-white p-4 text-ink">
                    <p className="text-sm font-semibold text-ink/70">Probability spread</p>
                    <div className="mt-5 flex h-36 items-end gap-2">
                      {chartEntries.map((entry, index) => (
                        <div key={entry.code} className="flex h-full flex-1 flex-col justify-end gap-2">
                          <div className={`w-full rounded-t-[16px] ${index === 0 ? "bg-lime" : index === 1 ? "bg-sage" : index === 2 ? "bg-blush" : "bg-stone-300"}`} style={{ height: `${Math.max(entry.probability * 100, 16)}%` }} />
                          <span className="text-center text-[10px] font-semibold uppercase tracking-[0.2em] text-ink/46">{entry.code}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </article>
              </div>
            </div>
          </section>

          <main className="mt-6 grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
            <section className="grid gap-6">
              <section className="rounded-[36px] bg-forest p-6 text-white shadow-device animate-rise">
                <div className="flex flex-col gap-5 lg:flex-row lg:items-start lg:justify-between">
                  <div className="max-w-2xl">
                    <p className="text-xs uppercase tracking-[0.3em] text-white/55">Scan console</p>
                    <h2 className="mt-3 font-display text-4xl leading-none">Ready for live lesion review.</h2>
                    <p className="mt-4 text-sm leading-7 text-white/74">{predictMessage}</p>
                  </div>
                  <div className="rounded-[26px] border border-white/10 bg-white/8 px-5 py-4">
                    <p className="text-xs uppercase tracking-[0.24em] text-white/46">Session status</p>
                    <p className="mt-3 text-sm text-white/82">{statusMessage || "Waiting for backend state"}</p>
                  </div>
                </div>
                <div className="mt-6 grid gap-4 lg:grid-cols-[1fr_auto]">
                  <div className="rounded-[30px] border border-white/10 bg-white/8 p-4">
                    <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
                      <div className="relative h-28 overflow-hidden rounded-[24px] bg-white/8 sm:w-36">
                        {previewUrl ? <img src={previewUrl} alt="Selected lesion" className="h-full w-full object-cover" /> : <div className="grid h-full place-items-center px-4 text-center text-sm text-white/58">Waiting for image</div>}
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="text-lg font-semibold">{imageFile ? imageFile.name : "No upload selected"}</p>
                        <p className="mt-2 text-sm leading-6 text-white/64">{imageFile ? `${formatFileSize(imageFile.size)} ready for ${selectedModel.toUpperCase()} prediction.` : "Use the scanner above or browse directly from here."}</p>
                        <div className="mt-4 flex flex-wrap gap-3">
                          {["ensemble", "cnn", "ann"].map((model) => (
                            <button key={model} type="button" onClick={() => setSelectedModel(model)} className={`rounded-full px-4 py-2 text-sm font-semibold transition ${selectedModel === model ? "bg-lime text-forest" : "border border-white/12 bg-white/8 text-white/78 hover:bg-white/14"}`}>
                              {model.toUpperCase()}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-1">
                    <button type="button" onClick={handlePredict} disabled={isPredicting} className="rounded-full bg-lime px-5 py-4 text-sm font-semibold text-forest transition hover:-translate-y-0.5 disabled:cursor-progress disabled:opacity-60">{isPredicting ? "Running..." : "Run prediction"}</button>
                    <button type="button" onClick={openFilePicker} className="rounded-full border border-white/14 bg-white/8 px-5 py-4 text-sm font-semibold text-white transition hover:-translate-y-0.5 hover:bg-white/12">Browse image</button>
                    <button type="button" onClick={() => applySelectedFile(null)} disabled={!imageFile || isPredicting} className="rounded-full border border-white/14 bg-transparent px-5 py-4 text-sm font-semibold text-white transition hover:-translate-y-0.5 hover:bg-white/8 disabled:cursor-not-allowed disabled:opacity-60">Clear</button>
                  </div>
                </div>
              </section>

              <section id="results" className="rounded-[36px] border border-white/70 bg-white/68 p-6 shadow-soft backdrop-blur-2xl animate-rise">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div>
                    <p className="text-xs uppercase tracking-[0.3em] text-sage">Analysis output</p>
                    <h2 className="mt-3 font-display text-4xl leading-none">Prediction details</h2>
                  </div>
                  <div className={`inline-flex w-fit rounded-full px-4 py-2 text-sm font-semibold ${riskBubble(risk.tone)}`}>{topPrediction ? risk.label : "Waiting for scan"}</div>
                </div>
                {prediction ? (
                  <div className="mt-6 grid gap-4 lg:grid-cols-[0.86fr_1.14fr]">
                    <article className="rounded-[30px] bg-[linear-gradient(145deg,#223029_0%,#314238_100%)] p-5 text-white shadow-device">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <span className="rounded-full border border-white/12 bg-white/8 px-3 py-1 text-xs uppercase tracking-[0.22em] text-white/72">{prediction.model.toUpperCase()}</span>
                        <strong className="text-3xl">{formatProbability(topPrediction.probability)}</strong>
                      </div>
                      <h3 className="mt-6 font-display text-5xl leading-none">{topPrediction.name}</h3>
                      <p className="mt-4 inline-flex rounded-full border border-white/12 px-3 py-1 text-xs uppercase tracking-[0.22em] text-white/70">{topPrediction.code}</p>
                      <p className="mt-5 text-sm leading-7 text-white/78">{topPrediction.description}</p>
                      <div className="mt-6 rounded-[24px] border border-white/10 bg-white/8 p-4">
                        <p className="text-sm text-white/58">Interpretation note</p>
                        <p className="mt-2 text-sm leading-7 text-white/82">{risk.note}</p>
                      </div>
                    </article>
                    <div className="grid gap-3">
                      {prediction.predictions.map((entry, index) => (
                        <article key={entry.code} className="rounded-[26px] border border-line bg-white/76 p-4">
                          <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                            <div>
                              <div className="flex items-center gap-3">
                                <span className="flex h-9 w-9 items-center justify-center rounded-full bg-[#eef3ea] text-sm font-semibold text-sage">0{index + 1}</span>
                                <div>
                                  <p className="text-base font-semibold">{entry.name}</p>
                                  <p className="mt-1 text-sm leading-6 text-ink/58">{entry.code.toUpperCase()} - {entry.description}</p>
                                </div>
                              </div>
                            </div>
                            <strong className="text-base">{formatProbability(entry.probability)}</strong>
                          </div>
                          <div className="mt-4 h-3 overflow-hidden rounded-full bg-[#e6ece3]">
                            <div className={`h-full rounded-full ${index === 0 ? "bg-lime" : index === 1 ? "bg-sage" : index === 2 ? "bg-blush" : "bg-stone-300"}`} style={{ width: `${Math.max(entry.probability * 100, 4)}%` }} />
                          </div>
                        </article>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="mt-6 rounded-[28px] border border-dashed border-line bg-white/58 px-6 py-12 text-center text-sm leading-7 text-ink/56">
                    {isPredicting ? "The model is processing your image. Results will appear here as soon as inference completes." : "Run a scan to populate the top diagnosis card, risk note, and ranked probability list."}
                  </div>
                )}
              </section>
            </section>

            <aside className="grid gap-6">
              <section className="rounded-[36px] border border-white/70 bg-white/68 p-6 shadow-soft backdrop-blur-2xl animate-rise">
                <p className="text-xs uppercase tracking-[0.3em] text-sage">Operations</p>
                <h2 className="mt-3 font-display text-4xl leading-none">System pulse</h2>
                <p className="mt-4 text-sm leading-7 text-ink/62">{isStatusLoading ? "Refreshing backend state..." : statusMessage}</p>
                <div className="mt-6 grid gap-3 sm:grid-cols-2">
                  {statuses.map((status) => <StatusCard key={status.key} status={status} />)}
                </div>
              </section>

              <section className="rounded-[36px] border border-white/70 bg-[#f3f6f0]/90 p-6 shadow-soft backdrop-blur-2xl animate-rise">
                <p className="text-xs uppercase tracking-[0.3em] text-sage">Training</p>
                <h2 className="mt-3 font-display text-4xl leading-none">Model studio</h2>
                <p className="mt-4 text-sm leading-7 text-ink/62">Retrain the stored ANN and CNN models with the current dataset, then refresh readiness automatically.</p>
                <button type="button" onClick={handleTrain} disabled={isTraining} className="mt-6 w-full rounded-full bg-forest px-5 py-4 text-sm font-semibold text-white transition hover:-translate-y-0.5 disabled:cursor-progress disabled:opacity-60">
                  {isTraining ? "Training models..." : "Train ANN and CNN"}
                </button>
                <p className="mt-4 text-sm leading-7 text-ink/60">{trainingMessage}</p>
                <div className="mt-5 grid gap-3">
                  {trainingMetrics ? (
                    <>
                      <MetricCard label="ANN metrics" values={trainingMetrics.ann} />
                      <MetricCard label="CNN metrics" values={trainingMetrics.cnn} />
                    </>
                  ) : (
                    <div className="rounded-[26px] border border-dashed border-line bg-white/72 px-5 py-6 text-sm leading-7 text-ink/52">Training metrics will appear here after the backend finishes a run.</div>
                  )}
                </div>
              </section>
            </aside>
          </main>

          <section id="library" className="mt-6 rounded-[36px] border border-white/70 bg-white/68 p-6 shadow-soft backdrop-blur-2xl animate-rise">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div>
                <p className="text-xs uppercase tracking-[0.3em] text-sage">Reference shelf</p>
                <h2 className="mt-3 font-display text-4xl leading-none">Supported lesion classes</h2>
              </div>
              <div className="rounded-full bg-[#eef3ea] px-4 py-2 text-sm text-ink/62">{isLabelsLoading ? "Loading labels..." : `${labels.length} classes`}</div>
            </div>
            <div className="mt-6 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {isLabelsLoading ? (
                Array.from({ length: 6 }).map((_, index) => <div key={index} className="h-44 animate-pulse rounded-[28px] border border-line bg-white/50" />)
              ) : labels.length > 0 ? (
                labels.map((label, index) => (
                  <article key={label.code} className="rounded-[28px] border border-line bg-white/78 p-5">
                    <div className="flex items-center justify-between gap-3">
                      <span className="rounded-full bg-[#eef3ea] px-3 py-2 text-xs font-semibold uppercase tracking-[0.22em] text-sage">{label.code}</span>
                      <span className="text-sm text-ink/42">0{index + 1}</span>
                    </div>
                    <h3 className="mt-5 font-display text-3xl leading-none">{label.name}</h3>
                    <p className="mt-4 text-sm leading-7 text-ink/58">{label.description}</p>
                  </article>
                ))
              ) : (
                <div className="rounded-[28px] border border-dashed border-line bg-white/62 px-5 py-6 text-sm leading-7 text-ink/56">{labelsError || "Class labels are not available right now."}</div>
              )}
            </div>
          </section>

          <footer className="pb-3 pt-7 text-center text-sm leading-7 text-ink/52">
            This interface is for model exploration only and does not replace clinical diagnosis.
          </footer>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ label, values }) {
  return (
    <article className="rounded-[26px] border border-line bg-white/76 p-4">
      <p className="text-sm font-semibold text-ink/72">{label}</p>
      <dl className="mt-4 grid gap-2 text-sm text-ink/58">
        {[
          ["Loss", values.loss],
          ["Accuracy", values.accuracy],
          ["Val loss", values.val_loss],
          ["Val accuracy", values.val_accuracy],
        ].map(([name, value]) => (
          <div key={name} className="flex items-center justify-between gap-4">
            <dt>{name}</dt>
            <dd className="font-semibold text-ink">{Number(value).toFixed(4)}</dd>
          </div>
        ))}
      </dl>
    </article>
  );
}

function MiniStat({ label, value, dark = false }) {
  return (
    <article className={`rounded-[28px] p-5 shadow-halo ${dark ? "bg-forest text-white" : "border border-white/70 bg-white/75 text-ink"}`}>
      <p className={`text-xs uppercase tracking-[0.28em] ${dark ? "text-white/48" : "text-sage"}`}>{label}</p>
      <p className="mt-3 text-2xl font-semibold">{value}</p>
    </article>
  );
}

function PanelPhone({ children, className = "" }) {
  return (
    <article className={`overflow-hidden rounded-[40px] border border-white/80 bg-[#fbfcf7]/92 p-4 shadow-device backdrop-blur-xl ${className}`}>
      <div className="flex items-center justify-between text-[11px] font-semibold">
        <span>9:41</span>
        <div className="h-5 w-14 rounded-full bg-stone-200/85" />
      </div>
      {children}
    </article>
  );
}

function ScanCorner({ className }) {
  return <div className={`pointer-events-none absolute h-11 w-11 border-l-[5px] border-t-[5px] border-white/80 ${className}`} />;
}

function StatusCard({ status }) {
  return (
    <article className="rounded-[26px] border border-line bg-white/78 p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm text-ink/48">{status.label}</p>
          <p className={`mt-3 text-xl font-semibold ${toneText(status.tone)}`}>{status.value}</p>
        </div>
        <span className={`mt-1 h-3 w-3 rounded-full ${toneDot(status.tone)}`} />
      </div>
      <p className="mt-3 text-sm leading-6 text-ink/58">{status.description}</p>
    </article>
  );
}

function formatProbability(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getRiskProfile(entry) {
  if (!entry) {
    return {
      label: "Awaiting scan",
      tone: "neutral",
      note: "Prediction output appears after upload and should always be reviewed alongside clinical judgment.",
    };
  }
  if (["mel", "bcc", "akiec"].includes(entry.code)) {
    return {
      label: "High review",
      tone: "alert",
      note: "The model leans toward a class that deserves prompt follow-up rather than casual monitoring.",
    };
  }
  if (["bkl", "vasc"].includes(entry.code)) {
    return {
      label: "Needs review",
      tone: "calm",
      note: "The output suggests a lesion class worth a closer check, even if the confidence profile is more balanced.",
    };
  }
  return {
    label: "Lower concern",
    tone: "calm",
    note: "The top class is commonly benign, but this model output is still only one signal in a broader assessment.",
  };
}

function riskBubble(tone) {
  if (tone === "alert") return "bg-blush/14 text-blush";
  if (tone === "calm") return "bg-[#eef3ea] text-sage";
  return "bg-stone-100 text-ink/60";
}

function toneDot(tone) {
  if (tone === "ready") return "bg-lime";
  if (tone === "missing") return "bg-blush";
  return "bg-stone-400";
}

function toneText(tone) {
  if (tone === "ready") return "text-sage";
  if (tone === "missing") return "text-blush";
  return "text-ink/56";
}

function getApiBase() {
  const configuredBase = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
  if (configuredBase) return configuredBase;
  if (typeof window === "undefined") return "";
  const { protocol, hostname, port } = window.location;
  if (new Set(["localhost", "127.0.0.1"]).has(hostname) && port !== "8000") {
    return `${protocol}//${hostname}:8000`;
  }
  return "";
}

export default App;
