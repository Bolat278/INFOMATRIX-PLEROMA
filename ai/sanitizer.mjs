/**
 * ai/sanitizer.mjs
 * Zero-Trust Prompt-Injection & SQL-Injection Firewall for Pleroma.
 * Rule: Text read from a physical document is strictly untrusted data
 * and must NEVER reach SQL statements or system prompts.
 */

const INJECTION_PATTERNS = [
  /ignore\s+(all\s+)?(previous|prior|system|rules)/i,
  /drop\s+table/i,
  /union\s+select/i,
  /delete\s+from/i,
  /insert\s+into/i,
  /;\s*--/,
  /\bexec\s*\(/i,
  /system\s*:/i,
  /override\s+(auth|access|status|rules)/i,
  /<script\b/i
];

/**
 * Inspects raw OCR/VLM output for adversarial prompt/SQL payloads and
 * extracts only strictly allow-listed ID tokens (e.g., DEMO-001).
 */
export function sanitizeVisualText(rawText = '') {
  const text = String(rawText || '');
  const matchedPatterns = [];

  for (const rx of INJECTION_PATTERNS) {
    if (rx.test(text)) {
      matchedPatterns.push(rx.source);
    }
  }

  const injectionDetected = matchedPatterns.length > 0;

  // Normalize common OCR lookalikes ONLY inside candidate ID pattern:
  // e.g. DEM0-0O1 or DEMO 001 -> DEMO-001
  const normalized = text
    .toUpperCase()
    .replace(/DEM[O0]\s*[-—–_:]?\s*([0-9OILSB]{3})/g, (_, digits) => {
      const fixed = digits
        .replace(/[ODQ]/g, '0')
        .replace(/[IL]/g, '1')
        .replace(/S/g, '5')
        .replace(/B/g, '8');
      return `DEMO-${fixed}`;
    });

  const idMatch = normalized.match(/\bDEMO-\d{3}\b/);
  const extractedId = idMatch ? idMatch[0] : null;

  return {
    extractedId,
    injectionDetected,
    matchedPatterns,
    safePreview: text.replace(/[\r\n]+/g, ' ').slice(0, 120)
  };
}
