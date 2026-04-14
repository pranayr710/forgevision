// server.ts
import express from "express";
import { createServer as createViteServer } from "vite";
import Database from "better-sqlite3";
import path from "path";
import { fileURLToPath } from "url";

// TritonClient.ts
var TritonClient = class {
  constructor(url = "localhost:8001") {
    this.grpc_url = url;
  }
  async inspect(modelName, imageBuffer, params) {
    console.log(`[Triton] Redirecting request to local Native AI Service (${modelName})`);
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 20000); // 20s timeout for heavy AI

      const response = await fetch("http://127.0.0.1:5005/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profile: modelName === "screw_inspector" ? "screw" : "bolt",
          image: imageBuffer.toString("base64"),
          params
        }),
        signal: controller.signal
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        throw new Error(`AI Service returned ${response.status}`);
      }
      const data = await response.json();
      if (data.error) {
        throw new Error(data.error);
      }

      // Handle NO_PART gate (FIX #1)
      if (data.status === "NO_PART") {
        return { status: "NO_PART", logged: false };
      }

      // Unified Response Mapping (FIX #2)
      return {
        status: data.status,
        anomalyScore: data.anomalyScore,
        defectName: data.defectName,
        images: data.images, // original, heatmap, mask
        overlayBase64: data.images?.heatmap || "",
        diameter: data.diameter,
        length: data.length
      };
    } catch (error) {
      console.error(`[Triton] AI bridge failed: ${error.message}`);
      return {
        status: "NG",
        defectName: `Local AI Error: ${error.message}`
      };
    }
  }
};

// ParamLoader.ts
var DEFAULT_CONFIG = {
  bolt: {
    refShaftLengthMm: 47,
    refShaftDiamMm: 15.92,
    nRays: 100
  },
  screw: {
    threshold: 1
  },
  camera: {
    bolt: { exposureTimeUs: 5e3, gainDb: 0 },
    screw: { exposureTimeUs: 8e3, gainDb: 6 }
  }
};
var ParamLoader = class {
  constructor(db2) {
    this.db = db2;
    this.initTable();
  }
  initTable() {
    this.db.exec(`
            CREATE TABLE IF NOT EXISTS configurations (
                profile_name TEXT PRIMARY KEY,
                params_json TEXT NOT NULL
            );
        `);
    const count = this.db.prepare("SELECT COUNT(*) as count FROM configurations").get().count;
    if (count === 0) {
      this.saveParams("bolt", DEFAULT_CONFIG);
      this.saveParams("screw", DEFAULT_CONFIG);
      console.log("[ParamLoader] Initialized with factory defaults.");
    }
  }
  getParams(profile) {
    const row = this.db.prepare("SELECT params_json FROM configurations WHERE profile_name = ?").get(profile);
    if (row) {
      return JSON.parse(row.params_json);
    }
    return DEFAULT_CONFIG;
  }
  saveParams(profile, params) {
    const stmt = this.db.prepare("INSERT OR REPLACE INTO configurations (profile_name, params_json) VALUES (?, ?)");
    stmt.run(profile, JSON.stringify(params));
  }
};

// server.ts
var triton = new TritonClient();
var currentProfile = "bolt";
var __filename = fileURLToPath(import.meta.url);
var __dirname = path.dirname(__filename);
var db = new Database("inspections.db");
var paramLoader = new ParamLoader(db);
var PipelineController = class {
  constructor() {
    this.isPartPresent = false;
    this.lastTriggerTime = 0;
    this.cooldownMs = 1e3;
    this.lastLiveFrame = "";
    // Get the actual current ID from the DB on start
    const row = db.prepare("SELECT MAX(id) as id FROM inspections").get();
    this.lastId = row.id || 0;
    this.isProcessing = false;
    this.processingSnapshot = null;
    this.queueSize = 0;
  }
  // Mock incoming frame from the driver
  async onFrameReceived(isDetected, imageBuffer, profile = null, forceTrigger = false) {
    if (imageBuffer && imageBuffer.length > 0) {
       this.lastLiveFrame = imageBuffer.toString('base64');
    }
    const now = Date.now();

    // TRIGGER LOGIC: Either a hard force_trigger from simulator, or a stabilized rising edge
    if (forceTrigger || (isDetected && !this.isPartPresent && now - this.lastTriggerTime > this.cooldownMs)) {
      console.log(`[Pipeline] part detected! Triggering automated inspection...`);
      this.isPartPresent = true;
      this.lastTriggerTime = now;
      this.queueSize++;
      
      // SERIAL QUEUE: Use a mutex to ensure Request A finishes BEFORE Request B starts inference
      if (!this.mutex) this.mutex = Promise.resolve();
      this.mutex = this.mutex.then(async () => {
          // Update the "Active" state only when this task starts its turn in the queue
          this.isProcessing = true;
          this.processingSnapshot = imageBuffer ? imageBuffer.toString('base64') : null;
          
          await this.triggerInference(imageBuffer, profile);
          
          this.isProcessing = false;
          this.processingSnapshot = null;
          this.queueSize = Math.max(0, this.queueSize - 1);
      }).catch(err => {
          console.error("[Pipeline] Serial task failed:", err);
          this.isProcessing = false;
          this.processingSnapshot = null;
          this.queueSize = Math.max(0, this.queueSize - 1);
      });
      
      // We don't await the mutex here to return 'success' to the simulator quickly, 
      // but the tasks inside the mutex will run sequentially in order.
    } else if (!isDetected) {
      this.isPartPresent = false;
    }
  }
  async triggerInference(imageBuffer, overrideProfile = null) {
    try {
      const profile = overrideProfile || currentProfile;
      const modelName = profile === "bolt" ? "bolt_metrometer" : "screw_inspector";
      
      console.log(`--- [PIPELINE TRIGGER] STATION ${profile.toUpperCase()} ---`);
      console.log(`[BACKEND] Profile set to: '${profile}'`);
      console.log(`[INSPECT] Triggering Model: ${modelName}...`);

      const params = paramLoader.getParams(profile);
      const result = await triton.inspect(modelName, imageBuffer, params);
      
      // FIX #1: Skip logging if no part detected by Layer 2 gate
      if (result.status === "NO_PART") {
        console.log("[Pipeline] Station Gate: No part detected in frame. Skipping log.");
        return;
      }

      const base64Image = imageBuffer.toString('base64');
      const stmt = db.prepare(
        "INSERT INTO inspections (status, operator_id, line_id, defect_name, image_base64) VALUES (?, ?, ?, ?, ?)"
      );
      const info = stmt.run(result.status, "AUTO", "LINE-AUTO", result.defectName || null, base64Image);
      this.lastId = info.lastInsertRowid;
      
      // CLEANUP: Keep only last 50 images to manage DB size
      db.prepare("UPDATE inspections SET image_base64 = NULL WHERE id <= (SELECT id FROM inspections ORDER BY id DESC LIMIT 1 OFFSET 50)").run();
      
      console.log(`[DATABASE] Logged Inspection ID: #${this.lastId} - Status: ${result.status} (Snapshot Saved)`);
      console.log("------------------------------------------");
    } catch (error) {
      console.error("[Pipeline] Automated inference failed:", error);
    }
  }
  getStatus() {
    return { 
        isPartPresent: this.isPartPresent,
        liveFrame: this.lastLiveFrame,
        lastId: this.lastId,
        isProcessing: this.isProcessing,
        processingSnapshot: this.processingSnapshot,
        queueSize: this.queueSize
    };
  }
};
db.exec(`
  CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    operator_id TEXT,
    line_id TEXT,
    defect_name TEXT,
    image_base64 TEXT
  );

  CREATE TABLE IF NOT EXISTS defects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    line_id TEXT NOT NULL
  );
`);

// MIGRATION: Ensure image_base64 exists if DB was created previously
try {
  db.prepare("ALTER TABLE inspections ADD COLUMN image_base64 TEXT").run();
} catch (e) {
  // Column likely already exists
}
var pipeline = new PipelineController();
try {
  db.exec("ALTER TABLE inspections ADD COLUMN defect_name TEXT");
} catch (e) {
}
async function startServer() {
  const app = express();
  const PORT = 3e3;
  app.use(express.json({ limit: '100mb' }));
  app.get("/api/config/profile", (req, res) => {
    res.json({ profile: currentProfile });
  });
  app.post("/api/config/profile", (req, res) => {
    const { profile } = req.body;
    if (!["bolt", "screw"].includes(profile)) {
      return res.status(400).json({ error: "Invalid profile" });
    }
    currentProfile = profile;
    console.log(`[Backend] Switched to profile: ${profile}`);
    res.json({ success: true, profile });
  });
  app.get("/api/pipeline/status", (req, res) => {
    res.json(pipeline.getStatus());
  });
  app.post("/api/pipeline/simulate_trigger", async (req, res) => {
    const { detected, image, profile, force_trigger } = req.body;
    // MEMORY ISOLATION FIX: Clone the buffer immediately to prevent overwrite by next request
    const imgBuffer = image ? Buffer.from(image, 'base64') : Buffer.from([]);
    await pipeline.onFrameReceived(detected, imgBuffer, profile, force_trigger);
    res.json({ status: "ok" });
  });
  app.post("/api/inspect", async (req, res) => {
    const { image, profile } = req.body;
    // MEMORY ISOLATION FIX: Clone the buffer immediately
    const imgBuffer = image ? Buffer.from(image, 'base64') : Buffer.from([]);
    pipeline.isProcessing = true;
    pipeline.processingSnapshot = image;
    
    await pipeline.triggerInference(imgBuffer, profile);
    
    pipeline.isProcessing = false;
    pipeline.processingSnapshot = null;
    res.json({ status: "ok" });
  });
  app.get("/api/config/parameters/:profile", (req, res) => {
    const { profile } = req.params;
    const params = paramLoader.getParams(profile);
    res.json(params);
  });
  app.post("/api/config/parameters/:profile", (req, res) => {
    const { profile } = req.params;
    const params = req.body;
    paramLoader.saveParams(profile, params);
    console.log(`[ParamLoader] Updated parameters for: ${profile}`);
    res.json({ success: true, profile });
  });
    const modelName = currentProfile === "bolt" ? "bolt_metrometer" : "screw_inspector";
    const params = paramLoader.getParams(currentProfile);

    try {
      const imageBuffer = image ? Buffer.from(image, 'base64') : Buffer.from([]);
      const result = await triton.inspect(modelName, imageBuffer, params);

      if (result.status === "NO_PART") {
        return res.json({ id: null, status: "NO_PART", logged: false });
      }

      // Manual inspection endpoint DOES log — but marks it as manual
      const stmt = db.prepare(
        "INSERT INTO inspections (status, operator_id, line_id, defect_name) VALUES (?, ?, ?, ?)"
      );
      const info = stmt.run(result.status, operatorId, lineId, result.defectName || null);

      res.json({
        id: info.lastInsertRowid,
        ...result,
        operatorId,
        lineId
      });
    } catch (error) {
      console.error("Manual inspection error:", error);
      res.status(500).json({ error: "Inference failed" });
    }
  });
  app.get("/api/defects", (req, res) => {
    const { lineId } = req.query;
    if (!lineId) {
      return res.status(400).json({ error: "lineId is required" });
    }
    const stmt = db.prepare("SELECT * FROM defects WHERE line_id = ?");
    const defects = stmt.all(lineId);
    res.json(defects);
  });
  app.post("/api/defects", (req, res) => {
    const { name, lineId } = req.body;
    if (!name || !lineId) {
      return res.status(400).json({ error: "name and lineId are required" });
    }
    const stmt = db.prepare("INSERT INTO defects (name, line_id) VALUES (?, ?)");
    const info = stmt.run(name, lineId);
    res.json({ id: info.lastInsertRowid, name, lineId });
  });
  app.delete("/api/defects/:id", (req, res) => {
    const { id } = req.params;
    const stmt = db.prepare("DELETE FROM defects WHERE id = ?");
    stmt.run(id);
    res.json({ success: true });
  });
  app.get("/api/stats", (req, res) => {
    const todayStmt = db.prepare(`
      SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN status = 'GOOD' THEN 1 ELSE 0 END) as good,
        SUM(CASE WHEN status = 'NG' THEN 1 ELSE 0 END) as ng
      FROM inspections
      WHERE date(timestamp) = date('now')
    `);
    const todayStats = todayStmt.get();
    const ppmStmt = db.prepare(`
      SELECT COUNT(*) * 1.0 / 60 as ppm
      FROM inspections
      WHERE timestamp >= datetime('now', '-60 minutes')
    `);
    const ppmStats = ppmStmt.get();
    const trendStmt = db.prepare(`
      SELECT 
        strftime('%H:00', timestamp) as hour,
        COUNT(*) as total,
        SUM(CASE WHEN status = 'GOOD' THEN 1 ELSE 0 END) as good,
        SUM(CASE WHEN status = 'NG' THEN 1 ELSE 0 END) as ng
      FROM inspections
      WHERE date(timestamp) = date('now')
      GROUP BY hour
      ORDER BY hour ASC
    `);
    const trend = trendStmt.all();
    res.json({
      today: {
        total: todayStats.total || 0,
        good: todayStats.good || 0,
        ng: todayStats.ng || 0,
        yield: todayStats.total > 0 ? (todayStats.good / todayStats.total * 100).toFixed(1) : 0
      },
      ppm: ppmStats.ppm ? ppmStats.ppm.toFixed(2) : 0,
      trend
    });
  });
  app.get("/api/dataset", (req, res) => {
    const page = parseInt(req.query.page) || 1;
    const limit = parseInt(req.query.limit) || 50;
    const offset = (page - 1) * limit;
    
    // Optimization: Only include heavy base64 images if limit is small (e.g., for live log)
    // For large dataset views, images should be fetched individually to avoid RangeError
    const includeImage = limit <= 10;
    const selectFields = includeImage 
      ? "id, status, timestamp, operator_id, line_id, defect_name, image_base64"
      : "id, status, timestamp, operator_id, line_id, defect_name";

    const stmt = db.prepare(`
      SELECT ${selectFields}
      FROM inspections 
      ORDER BY timestamp DESC
      LIMIT ? OFFSET ?
    `);
    const data = stmt.all(limit, offset);
    const countStmt = db.prepare("SELECT COUNT(*) as count FROM inspections");
    const count = countStmt.get().count;
    res.json({
      data,
      pagination: {
        total: count,
        page,
        limit,
        totalPages: Math.ceil(count / limit)
      }
    });
  });
  app.post("/api/dataset/import", (req, res) => {
    const { records } = req.body;
    if (!Array.isArray(records)) {
      return res.status(400).json({ error: "Invalid payload format. Expected an array of records." });
    }
    try {
      const insert = db.prepare(
        "INSERT INTO inspections (status, timestamp, operator_id, line_id, defect_name) VALUES (?, ?, ?, ?, ?)"
      );
      const insertMany = db.transaction((records2) => {
        for (const record of records2) {
          const timestamp = record.timestamp || (/* @__PURE__ */ new Date()).toISOString();
          const status = ["GOOD", "NG"].includes(record.status) ? record.status : "NG";
          const operatorId = record.operator_id || "UNKNOWN";
          const lineId = record.line_id || "UNKNOWN";
          const defectName = record.defect_name || null;
          insert.run(status, timestamp, operatorId, lineId, defectName);
        }
      });
      insertMany(records);
      res.json({ success: true, count: records.length });
    } catch (error) {
      console.error("Import error:", error);
      res.status(500).json({ error: "Failed to import records" });
    }
  });
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa"
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, "dist")));
    app.get("*", (req, res) => {
      res.sendFile(path.join(__dirname, "dist", "index.html"));
    });
  }
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}
startServer();
