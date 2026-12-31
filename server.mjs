/**
 * server.mjs — Pleroma Full-Stack Local Server (Node.js 24 + native SQLite)
 * Routes:
 *   GET  /                    -> Patrol AR HUD (index.html)
 *   GET  /duty                -> Duty Officer Blind Verification Console (public/duty.html)
 *   GET  /eval                -> AI Evaluation Benchmark & Audit Trail (public/eval.html)
 *   GET  /samples/:file       -> Built-in synthetic test frames for live demos
 *   GET  /api/record?id=      -> Parameterized SQLite lookup (no-store, audited)
 *   POST /api/analyze         -> Real Local AI Frame Quality (ML-CV) + Neural OCR / Ollama VLM
 *   POST /api/second-sight    -> Create Patrol -> Duty Officer verification ticket
 *   GET  /api/second-sight    -> Poll single ticket status (?id=...)
 *   GET  /api/duty/queue      -> Duty Officer queue (STRIPS ai_confidence in blind=1 mode!)
 *   POST /api/duty/decide     -> Duty Officer Confirm/Reject verdict
 *   GET  /api/audit           -> Live SQLite audit log
 *   GET  /api/benchmark       -> Real measured metrics from eval/benchmark_results.json
 */
import { DatabaseSync } from 'node:sqlite';
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join, dirname, basename } from 'node:path';
import { analyzeFrame } from './ai/ocr_vlm.mjs';

const root = dirname(fileURLToPath(import.meta.url));
const db = new DatabaseSync(join(root, 'demo.sqlite'));

// 1. Initialize database schema (fictional training data + Second Sight + Audit Log)
db.exec(`
  CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    note TEXT NOT NULL
  );
  CREATE TABLE IF NOT EXISTS second_sight_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL,
    record_name TEXT NOT NULL,
    record_note TEXT NOT NULL,
    ai_confidence REAL NOT NULL,
    patrol_guess TEXT NOT NULL,
    frame_issues TEXT NOT NULL,
    frame_data TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    blind_mode_used INTEGER,
    duty_note TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    review_ms INTEGER
  );
  CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_id TEXT,
    outcome TEXT NOT NULL,
    details TEXT
  );
`);

// Seed realistic fictional RU & KZ training records (all synthetic)
const seedRows = [
  ['DEMO-001', 'Алексей Примеров', 'Учебная запись № 1 · Алматы · Статус: учебный контроль'],
  ['DEMO-002', 'Мария Тестова', 'Учебная запись № 2 · Астана · Требуется независимая сверка'],
  ['DEMO-003', 'Иван Демо', 'Учебная запись № 3 · Алматы · Учебный пропуск активен'],
  ['DEMO-017', 'Арман Примеров', '1994 г. р., Алматы · Учебная карточка HUD · Личность не подтверждена'],
  ['DEMO-021', 'Әлібек Қайратұлы', 'Учебная запись KZ · Алматы · Тест казахской кириллицы'],
  ['DEMO-033', 'Жанар Әшімова', 'Учебная запись KZ · Астана · Holdout test record'],
  ['DEMO-034', 'Данияр Құдайберген', 'Учебная запись KZ · Шымкент · Holdout test record'],
  ['DEMO-040', 'Қуаныш Өскенбай', 'Учебная запись KZ · Алматы · Holdout test record']
];
const upsertRecord = db.prepare('INSERT OR REPLACE INTO records (id, name, note) VALUES (?, ?, ?)');
for (const r of seedRows) upsertRecord.run(...r);

const findRecord = db.prepare('SELECT id, name, note FROM records WHERE id = ?');
const insertAudit = db.prepare(
  'INSERT INTO audit_log (ts, actor, action, target_id, outcome, details) VALUES (?, ?, ?, ?, ?, ?)'
);
const createTicket = db.prepare(`
  INSERT INTO second_sight_tickets
    (record_id, record_name, record_note, ai_confidence, patrol_guess, frame_issues, frame_data, status, created_at)
  VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
`);
const getTicketById = db.prepare('SELECT * FROM second_sight_tickets WHERE id = ?');
const listTickets = db.prepare('SELECT * FROM second_sight_tickets ORDER BY id DESC LIMIT 25');
const decideTicket = db.prepare(`
  UPDATE second_sight_tickets
  SET status = ?, blind_mode_used = ?, duty_note = ?, decided_at = ?, review_ms = ?
  WHERE id = ?
`);
const listAudit = db.prepare('SELECT * FROM audit_log ORDER BY id DESC LIMIT 40');

function logAudit(actor, action, targetId, outcome, details = '') {
  insertAudit.run(new Date().toISOString(), actor, action, targetId || null, outcome, details);
}

function sendJson(res, status, data) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store'
  });
  res.end(JSON.stringify(data));
}

function readJsonBody(req, maxBytes = 6 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'));
      } catch {
        reject(new Error('Invalid JSON'));
      }
    });
    req.on('error', reject);
  });
}

function serveHtml(res, filePath) {
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(readFileSync(filePath));
}

const port = Number(process.env.DEMO_PORT || 3000);
const host = process.env.DEMO_HOST || '127.0.0.1';

createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${host}:${port}`);

    // Pages
    if (req.method === 'GET' && url.pathname === '/') {
      return serveHtml(res, join(root, 'index.html'));
    }
    if (req.method === 'GET' && url.pathname === '/duty') {
      return serveHtml(res, join(root, 'public', 'duty.html'));
    }
    if (req.method === 'GET' && url.pathname === '/eval') {
      return serveHtml(res, join(root, 'public', 'eval.html'));
    }

    // Built-in synthetic sample frames for instant 1-click testing
    if (req.method === 'GET' && url.pathname.startsWith('/samples/')) {
      const safeName = basename(url.pathname);
      const imgPath = join(root, 'public', 'samples', safeName);
      if (existsSync(imgPath) && safeName.endsWith('.png')) {
        res.writeHead(200, { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' });
        return res.end(readFileSync(imgPath));
      }
      res.writeHead(404);
      return res.end();
    }

    // Parameterized SQLite record lookup (Zero-Trust: no raw LLM input touches SQL)
    if (req.method === 'GET' && url.pathname === '/api/record') {
      const id = (url.searchParams.get('id') || '').trim().toUpperCase();
      const row = findRecord.get(id);
      logAudit('PATROL_HUD', 'RECORD_LOOKUP', id, row ? 'HTTP_200_FOUND' : 'HTTP_404_NOT_FOUND', row ? row.name : 'No match');
      return sendJson(res, row ? 200 : 404, row || { error: 'Запись не найдена' });
    }

    // Real Local AI Frame Analysis: ML Frame-Quality Classifier + Neural LSTM OCR + Sanitizer
    if (req.method === 'POST' && url.pathname === '/api/analyze') {
      const body = await readJsonBody(req);
      let imageBuf = null;

      if (body.sampleName) {
        const safeName = basename(String(body.sampleName));
        const samplePath = join(root, 'public', 'samples', safeName);
        if (!existsSync(samplePath)) return sendJson(res, 404, { error: 'Образец не найден' });
        imageBuf = readFileSync(samplePath);
      } else if (body.imageBase64) {
        const cleanB64 = String(body.imageBase64).replace(/^data:image\/\w+;base64,/, '');
        imageBuf = Buffer.from(cleanB64, 'base64');
      } else {
        return sendJson(res, 400, { error: 'Передайте imageBase64 или sampleName' });
      }

      const ai = await analyzeFrame(imageBuf, {
        skipOcrOnPoorFrame: body.forceOcr ? false : true,
        useOllama: body.useOllama !== false
      });

      // Only query authoritative SQLite record if frame passed quality AND sanitizer
      let record = null;
      if (ai.status === 'FRAME_OK' && ai.ocr.extractedId) {
        record = findRecord.get(ai.ocr.extractedId) || null;
      }

      logAudit(
        'AI_PIPELINE',
        'ANALYZE_FRAME',
        ai.ocr.extractedId,
        ai.status,
        `${ai.engine} | ${ai.latencyMs}ms | prob=${ai.quality.readableProbability} | issues=${ai.quality.issues.join(',') || 'none'}`
      );

      return sendJson(res, 200, { ...ai, record });
    }

    // Second Sight: Patrol submits a verification ticket
    if (req.method === 'POST' && url.pathname === '/api/second-sight') {
      const body = await readJsonBody(req);
      const recordId = String(body.recordId || '').trim().toUpperCase();
      const row = findRecord.get(recordId);
      if (!row) return sendJson(res, 404, { error: 'Нельзя запросить сверку по несуществующей записи' });

      const aiConfidence = Number(body.aiConfidence ?? 0.85);
      const patrolGuess = String(body.patrolGuess || 'Возможное совпадение').slice(0, 120);
      const frameIssues = String(body.frameIssues || 'none').slice(0, 120);
      const frameData = body.frameData ? String(body.frameData).slice(0, 350000) : null;

      const info = createTicket.run(
        row.id,
        row.name,
        row.note,
        aiConfidence,
        patrolGuess,
        frameIssues,
        frameData,
        new Date().toISOString()
      );
      const ticketId = Number(info.lastInsertRowid);
      logAudit('PATROL_HUD', 'SECOND_SIGHT_REQUEST', row.id, 'PENDING', `ticket=#${ticketId} (AI score stored, will be masked)`);
      return sendJson(res, 201, { ticketId, status: 'PENDING', record: row });
    }

    // Patrol polls a ticket's status
    if (req.method === 'GET' && url.pathname === '/api/second-sight') {
      const id = Number(url.searchParams.get('id'));
      const ticket = getTicketById.get(id);
      if (!ticket) return sendJson(res, 404, { error: 'Запрос не найден' });
      return sendJson(res, 200, {
        id: ticket.id,
        recordId: ticket.record_id,
        status: ticket.status,
        dutyNote: ticket.duty_note,
        blindModeUsed: Boolean(ticket.blind_mode_used),
        decidedAt: ticket.decided_at,
        reviewMs: ticket.review_ms
      });
    }

    // Duty Officer queue — SERVER-SIDE BLIND MASKING of ai_confidence & patrol_guess!
    if (req.method === 'GET' && url.pathname === '/api/duty/queue') {
      const blind = url.searchParams.get('blind') !== '0';
      const rows = listTickets.all();
      const tickets = rows.map((t) => {
        const base = {
          id: t.id,
          recordId: t.record_id,
          recordName: t.record_name,
          recordNote: t.record_note,
          frameIssues: t.frame_issues,
          frameData: t.frame_data,
          status: t.status,
          dutyNote: t.duty_note,
          createdAt: t.created_at,
          decidedAt: t.decided_at,
          reviewMs: t.review_ms,
          blindModeActive: blind
        };
        // Only include AI confidence and patrolman guess when A/B Visible Mode is explicitly selected
        if (!blind) {
          base.aiConfidence = t.ai_confidence;
          base.patrolGuess = t.patrol_guess;
        }
        return base;
      });
      return sendJson(res, 200, { blindModeActive: blind, tickets });
    }

    // Duty Officer Confirm / Reject decision
    if (req.method === 'POST' && url.pathname === '/api/duty/decide') {
      const body = await readJsonBody(req);
      const ticketId = Number(body.ticketId);
      const verdict = body.verdict === 'CONFIRMED' ? 'CONFIRMED' : 'REJECTED';
      const blindModeUsed = body.blindMode === false ? 0 : 1;
      const dutyNote = String(body.dutyNote || '').trim().slice(0, 200);
      const existing = getTicketById.get(ticketId);
      if (!existing) return sendJson(res, 404, { error: 'Запрос не найден' });

      const decidedAt = new Date().toISOString();
      const reviewMs = Math.max(0, Date.parse(decidedAt) - Date.parse(existing.created_at));
      decideTicket.run(verdict, blindModeUsed, dutyNote, decidedAt, reviewMs, ticketId);

      logAudit(
        'DUTY_OFFICER',
        'SECOND_SIGHT_DECISION',
        existing.record_id,
        verdict,
        `ticket=#${ticketId} | blind=${blindModeUsed ? 'YES' : 'NO'} | review=${reviewMs}ms`
      );
      return sendJson(res, 200, { ok: true, ticketId, status: verdict, reviewMs });
    }

    // Live Audit Log & Real Benchmark JSON
    if (req.method === 'GET' && url.pathname === '/api/audit') {
      return sendJson(res, 200, { entries: listAudit.all() });
    }
    if (req.method === 'GET' && url.pathname === '/api/benchmark') {
      const benchPath = join(root, 'eval', 'benchmark_results.json');
      if (!existsSync(benchPath)) return sendJson(res, 404, { error: 'Run npm run benchmark first' });
      return sendJson(res, 200, JSON.parse(readFileSync(benchPath, 'utf8')));
    }

    res.writeHead(404);
    res.end();
  } catch (err) {
    console.error('SERVER_ERROR:', err);
    sendJson(res, 500, { error: err.message || 'Internal Server Error' });
  }
}).listen(port, host, () => {
  console.log(`Pleroma HUD:      http://${host}:${port}/`);
  console.log(`Duty Console:     http://${host}:${port}/duty`);
  console.log(`AI Eval & Audit:  http://${host}:${port}/eval`);
});
