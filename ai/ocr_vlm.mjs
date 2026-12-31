/**
 * ai/ocr_vlm.mjs
 * Hybrid Local AI Engine for Pleroma:
 *  1) Primary offline Neural OCR: Tesseract.js (LSTM neural network)
 *  2) Optional Local VLM diagnostic hook: Ollama Qwen3-VL-4B-Instruct (when running)
 *  3) Trained ML Frame-Quality Classifier (ai/vision_engine.mjs)
 *  4) Zero-Trust Prompt/SQL-Injection Firewall (ai/sanitizer.mjs)
 */
import { createWorker } from 'tesseract.js';
import { mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { extractFrameFeatures, evaluateFrameQuality } from './vision_engine.mjs';
import { sanitizeVisualText } from './sanitizer.mjs';

const __dir = dirname(fileURLToPath(import.meta.url));
const TESS_CACHE = join(__dir, 'tessdata');
mkdirSync(TESS_CACHE, { recursive: true });

let workerPromise = null;

async function getOcrWorker() {
  if (!workerPromise) {
    workerPromise = (async () => {
      const worker = await createWorker('eng', 1, {
        cachePath: TESS_CACHE,
        logger: () => {}
      });
      await worker.setParameters({
        tessedit_pageseg_mode: '11'
      });
      return worker;
    })();
  }
  return workerPromise;
}

export async function shutdownAiWorker() {
  if (workerPromise) {
    const w = await workerPromise;
    await w.terminate();
    workerPromise = null;
  }
}

/**
 * Checks if local Ollama is serving qwen3-vl:4b (non-blocking 400ms probe).
 */
async function tryOllamaVlmDiagnostic(imageBuffer) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 450);
  try {
    const tagsRes = await fetch('http://127.0.0.1:11434/api/tags', { signal: controller.signal });
    clearTimeout(timeout);
    if (!tagsRes.ok) return null;
    const tags = await tagsRes.json();
    const hasQwen = (tags.models || []).some((m) => m.name?.startsWith('qwen3-vl'));
    if (!hasQwen) return null;

    const genRes = await fetch('http://127.0.0.1:11434/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'qwen3-vl:4b',
        stream: false,
        format: 'json',
        images: [imageBuffer.toString('base64')],
        prompt:
          'Inspect this ID badge frame. Return JSON only: {"readable": boolean, "issue": "none"|"glare"|"blur"|"tilt"|"occlusion", "hint_ru": "short Russian hint"}. Never guess occluded digits.'
      })
    });
    if (!genRes.ok) return null;
    const payload = await genRes.json();
    return JSON.parse(payload.response);
  } catch {
    clearTimeout(timeout);
    return null;
  }
}

/**
 * Runs the full local AI pipeline on a PNG/JPEG frame buffer.
 */
export async function analyzeFrame(imageBuffer, { skipOcrOnPoorFrame = true, useOllama = true } = {}) {
  const t0 = performance.now();

  // Step 1: Extract quantitative CV features & run trained ML Quality Classifier
  const features = extractFrameFeatures(imageBuffer);
  const quality = evaluateFrameQuality(features);

  // Step 2: Optional live Ollama Qwen3-VL-4B diagnostic enrichment
  let vlmResult = null;
  if (useOllama) {
    vlmResult = await tryOllamaVlmDiagnostic(imageBuffer);
  }

  const effectiveReadable = vlmResult ? Boolean(vlmResult.readable) && quality.readable : quality.readable;
  const diagnosticRu = vlmResult?.hint_ru || quality.diagnosticRu;

  // Step 3: Gate database/OCR if frame quality fails (saves time & prevents misreads)
  let ocrText = '';
  let ocrConfidence = 0;
  let sanitized = { extractedId: null, injectionDetected: false, matchedPatterns: [], safePreview: '' };

  if (effectiveReadable || !skipOcrOnPoorFrame) {
    const worker = await getOcrWorker();
    const { data } = await worker.recognize(imageBuffer);
    ocrText = data.text || '';
    ocrConfidence = Number(((data.confidence || 0) / 100).toFixed(4));
    sanitized = sanitizeVisualText(ocrText);
  }

  const latencyMs = Number((performance.now() - t0).toFixed(1));

  // Combined AI confidence score (STRICTLY stripped before sending to Duty Officer in Blind Mode)
  const aiConfidence = effectiveReadable
    ? Number((0.45 * quality.readableProbability + 0.55 * ocrConfidence).toFixed(4))
    : Number((quality.readableProbability * 0.4).toFixed(4));

  return {
    engine: vlmResult ? 'Ollama Qwen3-VL-4B + ML-CV + Tesseract-LSTM' : 'ML-CV (LogReg) + Tesseract-LSTM',
    latencyMs,
    readable: effectiveReadable,
    status: sanitized.injectionDetected
      ? 'INJECTION_BLOCKED'
      : effectiveReadable
        ? 'FRAME_OK'
        : 'POOR_FRAME',
    diagnosticRu,
    diagnosticEn: quality.diagnosticEn,
    features,
    quality: {
      readableProbability: quality.readableProbability,
      issues: quality.issues,
      modelUsed: quality.modelUsed
    },
    ocr: {
      confidence: ocrConfidence,
      extractedId: sanitized.injectionDetected ? null : sanitized.extractedId,
      injectionDetected: sanitized.injectionDetected,
      matchedPatterns: sanitized.matchedPatterns,
      safePreview: sanitized.safePreview
    },
    aiConfidence
  };
}
