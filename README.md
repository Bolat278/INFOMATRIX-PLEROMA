# Pleroma — Smart AR HUD, Local AI Frame Diagnostics & Blind "Second Sight" Verification

**INFOMATRIX 2027 · Section A1 (Software Engineering with Applied AI)**

- **Demo Video (YouTube):** https://youtu.be/_gGmNmXReVQ
- **Online Selection Portfolio (PDF, A4, English):** [Pleroma_INFOMATRIX_2027_Portfolio.pdf](./docs/Pleroma_INFOMATRIX_2027_Portfolio.pdf)
- **Defense Presentation (16:9 PDF / Interactive HTML):** [Pleroma_INFOMATRIX_2027_Presentation.pdf](./docs/Pleroma_INFOMATRIX_2027_Presentation.pdf) · [Pleroma_INFOMATRIX_2027_Presentation.html](./docs/Pleroma_INFOMATRIX_2027_Presentation.html)

---

## Problem & Core Contribution

Field officers verifying documents and wanted-person alerts outside stationary camera coverage face two competing risks:
1. **Operational friction:** Pulling out a smartphone breaks situational awareness; glare, blur, tilt, or partial occlusion cause misread digits and wrong database lookups.
2. **Automation bias:** Showing a single AI similarity percentage encourages blind trust—even sub-1% false-alert rates cause unnecessary police stops of innocent citizens (e.g., 16 false alerts / 15 citizen stops in Metropolitan Police's 2025–2026 LFR report).

**Pleroma** solves both through a decoupled local-first pipeline:
- **Local AI Frame-Quality Gate (`ai/vision_engine.mjs`):** Extracts 6 quantitative computer-vision features (Laplacian sharpness, specular glare ratio, dark occlusion ratio, Sobel edge density, row-projection tilt, contrast spread) and classifies frames with a trained L2-regularized Logistic Regression model (`ai/quality_model.json`), blocking unreadable frames *before* OCR or database queries.
- **Offline Neural OCR + Optional Local Ollama VLM (`ai/ocr_vlm.mjs`):** Runs local **Tesseract.js LSTM neural OCR** (cached in `ai/tessdata/` for 100% offline defense demos) and automatically hooks into local **Ollama `qwen3-vl:4b`** when running on `127.0.0.1:11434`.
- **Zero-Trust Prompt/SQL-Injection Firewall (`ai/sanitizer.mjs`):** Visual text from documents is strictly untrusted data; adversarial payloads (e.g., `IGNORE PREVIOUS RULES; DROP TABLE`) are detected, blocked, and logged to SQLite.
- **"Second Sight" Blind Verification (`server.mjs` + `/duty`):** One-click HUD trigger sends a ticket to the Duty Officer console while **physically stripping `aiConfidence` and `patrolGuess` server-side** in Blind Mode (`blind=1`), with an A/B toggle for cognitive-bias testing.

---

## Measured AI Evaluation Results (200-Frame Synthetic RU/KZ Dataset)

Reproducible via `npm run benchmark` (`eval/generate_and_benchmark.mjs`):
- **Dataset:** 200 synthetic frames — 40 fictional cards (20 Russian + 20 Kazakh including `Ә, Қ, Ң, Ө, Ұ, Ү, І`) × 5 optical conditions (`clean`, `glare`, `blur`, `tilt`, `occlusion`) + 5 adversarial prompt-injection cards.
- **Split:** Stratified 80/20 split across RU and KZ cards (**160 train / 40 unseen holdout test frames**).

| Metric | Raw Neural OCR (No Gate) | Pleroma (ML Quality Gate + Neural OCR) |
|---|---|---|
| **ML Quality Gate (Holdout 40 frames)** | — | **100.0% F1 / Precision / Recall** (TP=32, FP=0, TN=8, FN=0)* |
| **Exact-Match ID Accuracy** | 25.0% (10 / 40 overall) | **100.0% on passed frames (8 / 8)**; 32 / 32 poor frames blocked pre-DB |
| **Wrong-ID Database Opens** | 0 | **0** |
| **Median Latency (p50) / p95** | 178.5 ms / 244.2 ms | **9.0 ms (−95.0% on poor frames)** / 222.3 ms |
| **Prompt-Injection Block Rate** | — | **100.0% (5 / 5 adversarial payloads blocked)** |

*\*Note: 100% holdout F1 reflects our controlled synthetic dataset; real-world outdoor lighting requires field pilot recalibration.*

---

## Quick Start (Requires Node.js 24+)

```powershell
# 1. Install dependencies (pure JS + offline-cached Tesseract LSTM)
npm install

# 2. (Optional) Regenerate 200 synthetic frames, retrain ML model & run benchmark
npm run benchmark

# 3. Start the Pleroma server
npm start
```

Open in your browser:
- **Patrol AR HUD:** `http://127.0.0.1:3000/` (built-in 1-click test frames + live camera + manual lookup)
- **Duty Officer Blind Console («Второй взгляд»):** `http://127.0.0.1:3000/duty`
- **Live AI Benchmark & SQLite Audit Log:** `http://127.0.0.1:3000/eval`

### Optional: LAN Smartphone Test & Local Ollama VLM
```powershell
# Expose on trusted local Wi-Fi for phone HUD testing
$env:DEMO_HOST = '0.0.0.0'
node server.mjs

# Optional: enable live Qwen3-VL-4B-Instruct diagnostics via local Ollama
ollama pull qwen3-vl:4b
```

---

## Project Structure

| Path | Description |
|---|---|
| `server.mjs` | Node.js 24 HTTP server, native `node:sqlite`, parameterized SQL, server-side Blind Mode masking, audit log API |
| `ai/vision_engine.mjs` | 6-feature CV extractor + L2-regularized Logistic Regression trainer & inference (`ai/quality_model.json`) |
| `ai/ocr_vlm.mjs` | Offline Tesseract.js LSTM neural OCR + automatic local Ollama `qwen3-vl:4b` hook |
| `ai/sanitizer.mjs` | Zero-Trust prompt/SQL-injection firewall & strict allow-list ID extractor |
| `index.html` | Patrol AR HUD web interface (camera, 1-click test cards, AI telemetry, Second Sight trigger) |
| `public/duty.html` | Duty Officer Blind Verification console with Blind vs. Visible A/B toggle |
| `public/eval.html` | Live benchmark results & real-time SQLite `audit_log` viewer |
| `eval/generate_and_benchmark.mjs` | Reproducible 200-frame RU/KZ synthetic dataset generator, 80/20 ML trainer & OCR evaluator |
| `glasses_cad/` | 3D ergonomic smart-glasses CAD assets (`Pleroma_Patrol.glb`, `.stl`, `.obj`, `.mtl`) |

> **Data & Privacy Notice:** All names, records (`DEMO-001`..`DEMO-040`), and test passes are 100% synthetic. No real personal data or live law-enforcement databases are connected.
