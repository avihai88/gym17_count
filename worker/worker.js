// gym17-count Cloudflare Worker
//
// GET /        -> {"ok":true,"count":2,"updated":"..."}   (public, cached 60 s)
// GET /debug   -> snapshot + every detection, for the admin page only.
//                 Needs header X-Admin-Key equal to the ADMIN_KEY secret.
//
// Settings (Worker -> Settings -> Variables and secrets):
//   NVR_HOST     NVR public address (secret)
//   NVR_PORT     NVR web port (secret)
//   NVR_USER     limited NVR user (secret)
//   NVR_PASS     its password (secret)
//   ADMIN_KEY    long random string, only for you (secret)
//   NVR_CHANNEL  optional, default 1901 (D19 main stream)
//   SNAPSHOT_SIZE optional, e.g. 1920x1080 (NVR default snapshot is often only 704x576)
//   BOX_SCALE    optional "sx,sy" correction for model boxes on large snapshots (measured)
//   MIN_SCORE    optional, default 0.7 (detection confidence 0..1)
//   ROI          optional, floor polygon in 0..1 coordinates, e.g.
//                [[0.05,0.2],[0.95,0.2],[0.95,1],[0.05,1]]
//   MACHINES     optional, machine areas for "who is on which machine", e.g.
//                [{"name":"Treadmill","zone":[[0.06,0.6],[0.33,0.47],[0.37,0.55],[0.13,0.8]]}]
//                A counted person is on a machine when their feet are inside its zone.
//                Optional "max":1 caps how many people a machine can hold (extra boxes there
//                are body parts or a towel). "hidden":true keeps the machine out of the
//                residents' list (it still applies its zone and cap).
//   IGNORE       optional, boxes of objects that look like people, e.g. a towel:
//                [[x1,y1,x2,y2]]  (0..1). Detections overlapping one by IoU > 0.5 are ignored.
//   ADMIN_ORIGIN optional, default https://avihai88.github.io
// Binding (Worker -> Settings -> Bindings): Workers AI, variable name AI
// Optional for statistics: D1 database binding DB + cron trigger "*/5 * * * *".
//   The cron saves {time, count} every 5 minutes; GET /stats returns averages per
//   weekday and hour (Israel time). Only numbers are stored, never images.

import { connect } from "cloudflare:sockets";

const CACHE_MS = 60_000;
const MODEL = "@cf/facebook/detr-resnet-50";

let cached = null;   // { status, at }
let inflight = null; // shared promise so simultaneous visitors trigger one check

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = request.headers.get("Origin") || "";
    const adminOrigin = env.ADMIN_ORIGIN || "https://avihai88.github.io";

    if (request.method === "OPTIONS") {
      return withCors(new Response(null, { status: 204 }), url.pathname === "/debug" ? adminOrigin : "*");
    }

    if (url.pathname === "/debug") {
      if (!env.ADMIN_KEY || request.headers.get("X-Admin-Key") !== env.ADMIN_KEY) {
        return withCors(json({ ok: false, error: "unauthorized" }, 401), adminOrigin);
      }
      try {
        const size = url.searchParams.get("size");
        const e = size ? { ...env, SNAPSHOT_SIZE: size === "default" ? "" : size } : env;
        return withCors(json(await analyze(e, true)), adminOrigin);
      } catch (e) {
        return withCors(json({ ok: false, error: String(e.message || e) }, 502), adminOrigin);
      }
    }

    if (url.pathname === "/") {
      if (!cached || Date.now() - cached.at > CACHE_MS) {
        if (!inflight) {
          inflight = analyze(env, false)
            .then((s) => (cached = { status: s, at: Date.now() }))
            .catch((e) => {
              console.log("check failed:", String(e.message || e));
              // retry sooner than a full minute after a failure
              cached = { status: { ok: false, error: "camera unreachable", updated: nowIso() }, at: Date.now() - CACHE_MS + 15_000 };
            })
            .finally(() => (inflight = null));
        }
        await inflight;
      }
      return withCors(json(cached.status), "*");
    }

    if (url.pathname === "/stats") {
      if (!env.DB) return withCors(json({ ok: false, error: "no database" }), "*");
      const days = Math.max(1, Math.min(Number(url.searchParams.get("days")) || 28, 365));
      const since = Math.floor(Date.now() / 1000) - days * 86400;
      try {
        const cells = await env.DB.prepare(
          "SELECT dow, hour, COUNT(*) AS n, SUM(count = 0) AS empty, AVG(count) AS avg, MAX(count) AS peak " +
          "FROM samples WHERE ts >= ? GROUP BY dow, hour"
        ).bind(since).all();
        const meta = await env.DB.prepare(
          "SELECT MIN(ts) AS first, MAX(ts) AS last, COUNT(*) AS n FROM samples WHERE ts >= ?"
        ).bind(since).first();
        return withCors(json({ ok: true, days, first: meta.first, last: meta.last, samples: meta.n, cells: cells.results }), "*");
      } catch (e) {
        return withCors(json({ ok: false, error: "no data yet" }), "*");
      }
    }

    return new Response("not found", { status: 404 });
  },

  // Cron trigger (every 5 minutes): save just the time and the count. No images.
  async scheduled(event, env) {
    if (!env.DB) return;
    let status;
    try {
      status = await analyze(env, false);
      cached = { status, at: Date.now() };
    } catch (e) {
      console.log("scheduled check failed:", String(e.message || e));
      return;
    }
    const now = new Date();
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Jerusalem", weekday: "short", hour: "numeric", hourCycle: "h23",
    }).formatToParts(now);
    const dow = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].indexOf(parts.find((p) => p.type === "weekday").value);
    const hour = Number(parts.find((p) => p.type === "hour").value) % 24;
    await env.DB.batch([
      env.DB.prepare("CREATE TABLE IF NOT EXISTS samples (ts INTEGER PRIMARY KEY, count INTEGER NOT NULL, dow INTEGER NOT NULL, hour INTEGER NOT NULL)"),
      env.DB.prepare("INSERT OR REPLACE INTO samples (ts, count, dow, hour) VALUES (?, ?, ?, ?)")
        .bind(Math.floor(now.getTime() / 1000), status.count, dow, hour),
    ]);
  },
};

// ---------- counting ----------

async function analyze(env, debug) {
  const jpg = await snapshot(env);
  const { w, h } = jpegSize(jpg);
  const image = new Array(jpg.length); // plain loop: ~10x faster than [...jpg] on big images
  for (let i = 0; i < jpg.length; i++) image[i] = jpg[i];
  const res = await env.AI.run(MODEL, { image });
  const dets = Array.isArray(res) ? res : res?.response || res?.result || [];
  const minScore = Number(env.MIN_SCORE || 0.7);
  const roi = env.ROI ? JSON.parse(env.ROI) : null;

  const people = [];
  for (const d of dets) {
    if (d.label !== "person" || d.score < 0.3) continue;
    let { xmin, ymin, xmax, ymax } = d.box;
    if (Math.max(xmax, ymax) > 1.5 && w && h) { xmin /= w; xmax /= w; ymin /= h; ymax /= h; }
    // Workers AI scales large images internally; BOX_SCALE ("sx,sy") maps its boxes back.
    if (env.BOX_SCALE && w > 1000) {
      const [sx, sy] = env.BOX_SCALE.split(",").map(Number);
      xmin *= sx; xmax *= sx; ymin *= sy; ymax *= sy;
    }
    const feet = [(xmin + xmax) / 2, ymax];
    const inRoi = !roi || pointInPoly(feet, roi);
    people.push({
      score: Math.round(d.score * 100) / 100,
      box: [xmin, ymin, xmax, ymax].map((v) => Math.round(v * 1000) / 1000),
      inRoi,
      counted: d.score >= minScore && inRoi,
    });
  }
  // The model often draws several boxes on one person: keep the most confident
  // and mark the others that overlap it heavily as duplicates.
  // Known objects that look like people (e.g. a towel hanging on a machine): ignore
  // detections that mostly overlap them. Done before merging duplicates, so an object
  // can never hide a real person.
  const ignore = env.IGNORE ? JSON.parse(env.IGNORE) : [];
  for (const p of people) {
    p.ignored = ignore.some((b) => iou(b, p.box) > 0.5);
    if (p.ignored) p.counted = false;
  }
  people.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const p of people) {
    if (p.ignored) continue;
    p.dup = kept.some((k) => sameObject(k.box, p.box));
    if (p.dup) p.counted = false;
    else kept.push(p);
  }
  // Which machine each counted person is on: the zone that contains their feet.
  const machines = env.MACHINES ? JSON.parse(env.MACHINES) : [];
  for (const p of people) {
    if (!p.counted) continue;
    const feet = [(p.box[0] + p.box[2]) / 2, p.box[3]];
    const m = machines.find((m) => pointInPoly(feet, m.zone));
    if (m) p.machine = m.name;
  }
  // A machine with "max" holds at most that many people: extra boxes there are body
  // parts or objects (e.g. a towel) next to the person using it.
  for (const m of machines) {
    if (!m.max) continue;
    people.filter((p) => p.counted && p.machine === m.name)
      .sort((a, b) => b.score - a.score)
      .slice(m.max)
      .forEach((p) => { p.counted = false; p.capped = true; });
  }
  const count = people.filter((p) => p.counted).length;
  const status = {
    ok: true, count, updated: nowIso(),
    machines: machines.filter((m) => !m.hidden)
      .map((m) => ({ name: m.name, busy: people.some((p) => p.machine === m.name) })),
  };
  if (!debug) return status;
  return { ...status, width: w, height: h, minScore, roi, machineZones: machines, ignore, people, image: toBase64(jpg) };
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

function sameObject(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const areaA = (a[2] - a[0]) * (a[3] - a[1]), areaB = (b[2] - b[0]) * (b[3] - b[1]);
  const iou = inter / (areaA + areaB - inter);
  const contained = inter / Math.min(areaA, areaB); // e.g. a box on just the upper body
  return iou > 0.45 || contained > 0.5;
}

function pointInPoly([x, y], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// ---------- NVR snapshot over a raw TCP socket (Workers fetch() can't use IP:port) ----------

async function snapshot(env) {
  const host = env.NVR_HOST, port = Number(env.NVR_PORT || 80);
  if (!host || !env.NVR_USER || !env.NVR_PASS) throw new Error("NVR settings missing");
  const q = env.SNAPSHOT_SIZE ? `?videoResolutionWidth=${env.SNAPSHOT_SIZE.split("x")[0]}&videoResolutionHeight=${env.SNAPSHOT_SIZE.split("x")[1]}` : "";
  const path = `/ISAPI/Streaming/channels/${env.NVR_CHANNEL || "1901"}/picture${q}`;

  let r = await httpGet(host, port, path, null);
  if (r.status === 401) {
    const challenges = r.headers["www-authenticate"] || [];
    const digest = challenges.find((c) => /^digest/i.test(c));
    let auth;
    if (digest) auth = digestHeader(digest, env.NVR_USER, env.NVR_PASS, "GET", path);
    else auth = "Basic " + btoa(`${env.NVR_USER}:${env.NVR_PASS}`);
    r = await httpGet(host, port, path, auth);
  }
  if (r.status !== 200) throw new Error(`NVR HTTP ${r.status}`);
  if (r.body[0] !== 0xff || r.body[1] !== 0xd8) throw new Error("NVR did not return a JPEG");
  return r.body;
}

async function httpGet(host, port, path, auth) {
  const socket = connect({ hostname: host, port });
  try {
    const writer = socket.writable.getWriter();
    const req =
      `GET ${path} HTTP/1.1\r\nHost: ${host}:${port}\r\nUser-Agent: gym17-count\r\nAccept: */*\r\nConnection: close\r\n` +
      (auth ? `Authorization: ${auth}\r\n` : "") + "\r\n";
    await writer.write(new TextEncoder().encode(req));
    writer.releaseLock();

    // Collect chunks and join once at the end (cheap on CPU for large images).
    const reader = socket.readable.getReader();
    const deadline = Date.now() + 15_000;
    const chunks = [];
    let total = 0, head = null, bodyLen = null, chunked = false;
    for (;;) {
      const left = deadline - Date.now();
      if (left <= 0) throw new Error("NVR timeout");
      const { value, done } = await Promise.race([
        reader.read(),
        new Promise((_, rej) => setTimeout(() => rej(new Error("NVR timeout")), left)),
      ]);
      if (done) break;
      chunks.push(value);
      total += value.length;
      if (total > 10_000_000) throw new Error("response too large");
      if (!head) {
        const buf = joinChunks(chunks, total);
        chunks.length = 0; chunks.push(buf);
        const sep = indexOf(buf, [13, 10, 13, 10]);
        if (sep >= 0) {
          head = parseHead(buf.subarray(0, sep));
          head.bodyStart = sep + 4;
          chunked = (head.headers["transfer-encoding"] || [""])[0].toLowerCase().includes("chunked");
          if (!chunked && head.headers["content-length"]) bodyLen = parseInt(head.headers["content-length"][0], 10);
        }
      }
      if (head && bodyLen !== null && total - head.bodyStart >= bodyLen) break;
      if (head && chunked && endsWithLastChunk(value)) break;
    }
    const buf = joinChunks(chunks, total);
    if (!head) throw new Error("bad HTTP response from NVR");
    let body = buf.subarray(head.bodyStart);
    if (chunked) body = dechunk(body) || body;
    else if (bodyLen !== null) body = body.subarray(0, bodyLen);
    return { status: head.status, headers: head.headers, body };
  } finally {
    try { socket.close(); } catch {}
  }
}

function joinChunks(chunks, total) {
  if (chunks.length === 1) return chunks[0];
  const out = new Uint8Array(total);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

function endsWithLastChunk(v) {
  const n = v.length;
  return n >= 5 && v[n - 5] === 48 && v[n - 4] === 13 && v[n - 3] === 10 && v[n - 2] === 13 && v[n - 1] === 10;
}

function parseHead(bytes) {
  const lines = latin1(bytes).split("\r\n");
  const status = parseInt(lines[0].split(" ")[1], 10);
  const headers = {};
  for (const line of lines.slice(1)) {
    const i = line.indexOf(":");
    if (i < 0) continue;
    const k = line.slice(0, i).trim().toLowerCase();
    (headers[k] ||= []).push(line.slice(i + 1).trim());
  }
  return { status, headers };
}

function dechunk(raw) {
  const out = [];
  let i = 0;
  for (;;) {
    const eol = indexOf(raw, [13, 10], i);
    if (eol < 0) return null;
    const size = parseInt(latin1(raw.subarray(i, eol)).split(";")[0], 16);
    if (Number.isNaN(size)) return null;
    if (size === 0) return joinChunks(out, out.reduce((n, c) => n + c.length, 0));
    const start = eol + 2;
    if (raw.length < start + size + 2) return null;
    out.push(raw.subarray(start, start + size));
    i = start + size + 2;
  }
}

function digestHeader(challenge, user, pass, method, uri) {
  const p = {};
  challenge.replace(/(\w+)=(?:"([^"]*)"|([^\s,]+))/g, (_, k, q, u) => (p[k.toLowerCase()] = q ?? u));
  const ha1 = md5(`${user}:${p.realm}:${pass}`);
  const ha2 = md5(`${method}:${uri}`);
  const parts = [`username="${user}"`, `realm="${p.realm}"`, `nonce="${p.nonce}"`, `uri="${uri}"`, `algorithm=MD5`];
  let response;
  if (p.qop && p.qop.split(",").map((s) => s.trim()).includes("auth")) {
    const nc = "00000001";
    const cnonce = [...crypto.getRandomValues(new Uint8Array(8))].map((b) => b.toString(16).padStart(2, "0")).join("");
    response = md5(`${ha1}:${p.nonce}:${nc}:${cnonce}:auth:${ha2}`);
    parts.push(`qop=auth`, `nc=${nc}`, `cnonce="${cnonce}"`);
  } else {
    response = md5(`${ha1}:${p.nonce}:${ha2}`);
  }
  parts.push(`response="${response}"`);
  if (p.opaque) parts.push(`opaque="${p.opaque}"`);
  return "Digest " + parts.join(", ");
}

// ---------- small helpers ----------

export function md5(str) {
  const bytes = new TextEncoder().encode(str);
  const K = new Uint32Array(64);
  for (let i = 0; i < 64; i++) K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 2 ** 32);
  const S = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
  const len = bytes.length, nBlocks = ((len + 8) >>> 6) + 1;
  const words = new Uint32Array(nBlocks * 16);
  for (let i = 0; i < len; i++) words[i >> 2] |= bytes[i] << ((i % 4) * 8);
  words[len >> 2] |= 0x80 << ((len % 4) * 8);
  words[nBlocks * 16 - 2] = (len * 8) >>> 0;
  words[nBlocks * 16 - 1] = Math.floor(len / 2 ** 29);
  let a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
  for (let blk = 0; blk < nBlocks; blk++) {
    let A = a0, B = b0, C = c0, D = d0;
    for (let i = 0; i < 64; i++) {
      let F, g;
      if (i < 16) { F = (B & C) | (~B & D); g = i; }
      else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
      else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
      else { F = C ^ (B | ~D); g = (7 * i) % 16; }
      F = (F + A + K[i] + words[blk * 16 + g]) >>> 0;
      const s = S[(i >> 4) * 4 + (i % 4)];
      A = D; D = C; C = B;
      B = (B + ((F << s) | (F >>> (32 - s)))) >>> 0;
    }
    a0 = (a0 + A) >>> 0; b0 = (b0 + B) >>> 0; c0 = (c0 + C) >>> 0; d0 = (d0 + D) >>> 0;
  }
  return [a0, b0, c0, d0]
    .map((x) => [0, 8, 16, 24].map((s) => ((x >>> s) & 255).toString(16).padStart(2, "0")).join(""))
    .join("");
}

export function jpegSize(b) {
  let i = 2;
  while (i + 9 < b.length) {
    if (b[i] !== 0xff) { i++; continue; }
    const m = b[i + 1];
    if (m === 0xd8 || m === 0x01 || (m >= 0xd0 && m <= 0xd7) || m === 0xff) { i += m === 0xff ? 1 : 2; continue; }
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
      return { h: (b[i + 5] << 8) | b[i + 6], w: (b[i + 7] << 8) | b[i + 8] };
    }
    i += 2 + ((b[i + 2] << 8) | b[i + 3]);
  }
  return { w: 0, h: 0 };
}

function concat(a, b) {
  const out = new Uint8Array(a.length + b.length);
  out.set(a); out.set(b, a.length);
  return out;
}
function indexOf(buf, pat, from = 0) {
  outer: for (let i = from; i <= buf.length - pat.length; i++) {
    for (let j = 0; j < pat.length; j++) if (buf[i + j] !== pat[j]) continue outer;
    return i;
  }
  return -1;
}
function latin1(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return s;
}
function toBase64(bytes) { return btoa(latin1(bytes)); }
function nowIso() { return new Date().toISOString().replace(/\.\d+Z$/, "Z"); }
function json(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
  });
}
function withCors(res, origin) {
  res.headers.set("Access-Control-Allow-Origin", origin);
  res.headers.set("Access-Control-Allow-Headers", "X-Admin-Key");
  res.headers.set("Access-Control-Allow-Methods", "GET, OPTIONS");
  res.headers.set("Vary", "Origin");
  return res;
}
