/**
 * ai/vision_engine.mjs
 * Local Computer Vision feature extractor + Logistic Regression ML classifier
 * for Pleroma frame-quality diagnostics (glare, blur, tilt, occlusion).
 */
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
export const MODEL_PATH = join(__dir, 'quality_model.json');

export const FEATURE_NAMES = [
  'sharpness',
  'glareRatio',
  'darkOcclusionRatio',
  'edgeDensity',
  'tiltScore',
  'contrastSpread'
];

/**
 * Decodes PNG or JPEG buffer into { width, height, data (RGBA) }.
 */
export function decodeImageBuffer(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 16) {
    throw new Error('Invalid image buffer');
  }
  // PNG signature: 89 50 4E 47
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    const png = PNG.sync.read(buf);
    return { width: png.width, height: png.height, data: png.data };
  }
  // JPEG signature: FF D8
  if (buf[0] === 0xff && buf[1] === 0xd8) {
    const raw = jpeg.decode(buf, { useTArray: true });
    return { width: raw.width, height: raw.height, data: raw.data };
  }
  throw new Error('Unsupported image format (use PNG or JPEG)');
}

/**
 * Extracts 6 quantitative CV features from the ID card frame.
 */
export function extractFrameFeatures(buf) {
  const { width, height, data } = decodeImageBuffer(buf);
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }

  // Focus on central ID/document region of interest (ROI: 10%..90% W, 20%..85% H)
  const x0 = Math.max(1, Math.floor(width * 0.1));
  const x1 = Math.min(width - 2, Math.floor(width * 0.9));
  const y0 = Math.max(1, Math.floor(height * 0.2));
  const y1 = Math.min(height - 2, Math.floor(height * 0.85));

  let count = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let glarePixels = 0;
  let darkPixels = 0;
  let lapSum = 0;
  let lapSqSum = 0;
  let strongEdges = 0;

  // Track dark occlusion concentration inside the ID-number band (y: 45%..78%)
  const bandY0 = Math.floor(height * 0.45);
  const bandY1 = Math.floor(height * 0.78);
  let bandPixels = 0;
  let bandDarkLowVar = 0;
  let bandGlare = 0;

  for (let y = y0; y <= y1; y++) {
    const rowOff = y * width;
    for (let x = x0; x <= x1; x++) {
      const idx = rowOff + x;
      const g = gray[idx];
      sumLum += g;
      sumLumSq += g * g;
      if (g >= 242) glarePixels++;
      if (g <= 24) darkPixels++;

      // 4-neighbor Laplacian for sharpness / blur detection
      const lap = 4 * g - gray[idx - 1] - gray[idx + 1] - gray[idx - width] - gray[idx + width];
      lapSum += lap;
      lapSqSum += lap * lap;

      // Sobel-like gradient magnitude for crisp edge density
      const gx = gray[idx + 1] - gray[idx - 1];
      const gy = gray[idx + width] - gray[idx - width];
      const grad = Math.abs(gx) + Math.abs(gy);
      if (grad > 45) strongEdges++;

      if (y >= bandY0 && y <= bandY1) {
        bandPixels++;
        if (g >= 242) bandGlare++;
        if (g <= 24 && grad < 14) bandDarkLowVar++;
      }
      count++;
    }
  }

  const meanLum = sumLum / count;
  const contrastSpread = Math.sqrt(Math.max(0, sumLumSq / count - meanLum * meanLum));
  const lapMean = lapSum / count;
  const lapVar = Math.max(0, lapSqSum / count - lapMean * lapMean);
  // Log-scaled sharpness makes linear ML boundaries clean
  const sharpness = Math.log1p(lapVar);

  const glareRatio = Math.max(glarePixels / count, bandGlare / Math.max(1, bandPixels));
  const darkOcclusionRatio = bandDarkLowVar / Math.max(1, bandPixels);
  const edgeDensity = strongEdges / count;

  // Estimate tilt via row-projection sharpness: horizontal text lines have crisp
  // high-variance row profiles; tilted text smears row projections.
  let rowEdgeVars = [];
  for (let y = y0; y <= y1; y++) {
    let rowE = 0;
    const rowOff = y * width;
    for (let x = x0; x <= x1; x++) {
      rowE += Math.abs(gray[rowOff + x + 1] - gray[rowOff + x - 1]);
    }
    rowEdgeVars.push(rowE / (x1 - x0 + 1));
  }
  const rMean = rowEdgeVars.reduce((a, b) => a + b, 0) / rowEdgeVars.length;
  const rStd = Math.sqrt(
    rowEdgeVars.reduce((a, b) => a + (b - rMean) ** 2, 0) / rowEdgeVars.length
  );
  // Higher ratio of horizontal gradient uniformity indicates stronger tilt
  const tiltScore = rMean > 0.5 ? Math.max(0, 1 - Math.min(1, rStd / (rMean * 1.15))) : 1;

  return {
    width,
    height,
    sharpness: Number(sharpness.toFixed(4)),
    glareRatio: Number(glareRatio.toFixed(4)),
    darkOcclusionRatio: Number(darkOcclusionRatio.toFixed(4)),
    edgeDensity: Number(edgeDensity.toFixed(4)),
    tiltScore: Number(tiltScore.toFixed(4)),
    contrastSpread: Number(contrastSpread.toFixed(2))
  };
}

function sigmoid(z) {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

/**
 * Trains a regularized Binary Logistic Regression model (1 = readable, 0 = poor frame)
 * on labeled feature vectors using batch gradient descent with Z-score scaling.
 */
export function trainQualityClassifier(samples, { epochs = 600, lr = 0.25, l2 = 0.01 } = {}) {
  const n = samples.length;
  const d = FEATURE_NAMES.length;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);

  for (let j = 0; j < d; j++) {
    const key = FEATURE_NAMES[j];
    const m = samples.reduce((acc, s) => acc + s.features[key], 0) / n;
    const v = samples.reduce((acc, s) => acc + (s.features[key] - m) ** 2, 0) / n;
    means[j] = m;
    stds[j] = Math.sqrt(v) || 1;
  }

  const X = samples.map((s) =>
    FEATURE_NAMES.map((k, j) => (s.features[k] - means[j]) / stds[j])
  );
  const y = samples.map((s) => (s.readable ? 1 : 0));

  const weights = new Array(d).fill(0);
  let bias = 0;

  for (let ep = 0; ep < epochs; ep++) {
    const gw = new Array(d).fill(0);
    let gb = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * X[i][j];
      const err = sigmoid(z) - y[i];
      gb += err;
      for (let j = 0; j < d; j++) gw[j] += err * X[i][j];
    }
    bias -= (lr * gb) / n;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gw[j] / n + l2 * weights[j]);
    }
  }

  const model = {
    version: '1.0.0',
    algorithm: 'LogisticRegression-L2',
    featureNames: FEATURE_NAMES,
    means,
    stds,
    weights: weights.map((w) => Number(w.toFixed(6))),
    bias: Number(bias.toFixed(6)),
    threshold: 0.5,
    trainedOn: n,
    trainedAt: new Date().toISOString()
  };
  writeFileSync(MODEL_PATH, JSON.stringify(model, null, 2), 'utf8');
  return model;
}

let cachedModel = null;
export function loadQualityModel() {
  if (cachedModel) return cachedModel;
  if (existsSync(MODEL_PATH)) {
    cachedModel = JSON.parse(readFileSync(MODEL_PATH, 'utf8'));
    return cachedModel;
  }
  return null;
}

/**
 * Predicts whether a frame is readable and diagnoses exact physical defects.
 */
export function evaluateFrameQuality(features, modelOverride = null) {
  const model = modelOverride || loadQualityModel();
  const issues = [];
  const issuesRu = [];

  if (features.glareRatio >= 0.42) {
    issues.push('glare');
    issuesRu.push('Обнаружен сильный блик в зоне номера — измените угол');
  }
  if (features.sharpness < 4.5) {
    issues.push('blur');
    issuesRu.push('Кадр смазан (низкая резкость) — зафиксируйте камеру');
  }
  if (features.darkOcclusionRatio >= 0.14) {
    issues.push('occlusion');
    issuesRu.push('Часть номера перекрыта тёмным объектом — освободите поле');
  }
  if (features.tiltScore >= 0.45 && features.sharpness >= 4.5) {
    issues.push('tilt');
    issuesRu.push('Сильный наклон документа — выровняйте кадр');
  }

  let readableProb = issues.length === 0 ? 0.92 : 0.14;
  let modelUsed = 'HeuristicFallback';

  if (model) {
    let z = model.bias;
    for (let j = 0; j < model.featureNames.length; j++) {
      const k = model.featureNames[j];
      const scaled = (features[k] - model.means[j]) / model.stds[j];
      z += model.weights[j] * scaled;
    }
    readableProb = sigmoid(z);
    modelUsed = model.algorithm;
  }

  const readable = model ? readableProb >= (model.threshold ?? 0.5) : issues.length === 0;

  return {
    readable,
    readableProbability: Number(readableProb.toFixed(4)),
    modelUsed,
    issues,
    diagnosticRu: readable
      ? 'Качество кадра подтверждено — можно выполнять поиск'
      : issuesRu[0] || 'Качество кадра недостаточно — повторите съёмку',
    diagnosticEn: readable
      ? 'Frame quality verified — safe to query registry'
      : `Poor frame (${issues.join(', ') || 'low quality'}) — retake before lookup`
  };
}
