import express from "express";
import { createServer as createViteServer } from "vite";
import Database from "better-sqlite3";
import path from "path";
import { fileURLToPath } from "url";
import { TritonClient } from "./TritonClient.js";
import { ParamLoader, InspectionParams } from "./ParamLoader.js";

const triton = new TritonClient();

// Backend Profile State
let currentProfile = "bolt"; // "bolt" or "screw"

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const db = new Database("inspections.db");
const paramLoader = new ParamLoader(db);

/**
 * PipelineController: Manages the automated Trigger-on-Presence logic.
 * In a real environment, this listens to the C++ BaslerCamera bindings.
 */
class PipelineController {
    private isPartPresent: boolean = false;
    private lastTriggerTime: number = 0;
    private cooldownMs: number = 1000;

    constructor() {}

    // Mock incoming frame from the driver
    public onFrameReceived(isDetected: boolean, imageBuffer: Buffer) {
        const now = Date.now();
        
        // Simple state machine: Trigger only on leading edge of detection
        if (isDetected && !this.isPartPresent && (now - this.lastTriggerTime > this.cooldownMs)) {
            console.log("[Pipeline] part detected! Triggering automated inspection...");
            this.isPartPresent = true;
            this.lastTriggerTime = now;
            this.triggerInference(imageBuffer);
        } else if (!isDetected) {
            this.isPartPresent = false;
        }
    }

    private async triggerInference(imageBuffer: Buffer) {
        try {
            // Fetch current profile and params
            const profile = currentProfile; // accessible via closure or state
            const modelName = profile === "bolt" ? "bolt_metrometer" : "screw_inspector";
            const params = paramLoader.getParams(profile);

            const result = await triton.inspect(modelName, imageBuffer, params);
            
            // Log to database automatically
            const stmt = db.prepare(
                "INSERT INTO inspections (status, operator_id, line_id, defect_name) VALUES (?, ?, ?, ?)"
            );
            stmt.run(result.status, "AUTO", "LINE-AUTO", result.defectName || null);
            console.log(`[Pipeline] Automated result for ${modelName}: ${result.status}`);
        } catch (error) {
            console.error("[Pipeline] Automated inference failed:", error);
        }
    }

    public getStatus() {
        return { isPartPresent: this.isPartPresent };
    }
}

const pipeline = new PipelineController();

// Initialize database
db.exec(`
  CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    operator_id TEXT,
    line_id TEXT,
    defect_name TEXT
  );

  CREATE TABLE IF NOT EXISTS defects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    line_id TEXT NOT NULL
  );
`);

// Add defect_name column if it doesn't exist (for existing databases)
try {
  db.exec("ALTER TABLE inspections ADD COLUMN defect_name TEXT");
} catch (e) {
  // Column already exists
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // API routes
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

  // Pipeline Status Endpoint
  app.get("/api/pipeline/status", (req, res) => {
    res.json(pipeline.getStatus());
  });

  // Manual Trigger Endpoint (For Simulation)
  app.post("/api/pipeline/simulate_trigger", (req, res) => {
    const { detected } = req.body;
    pipeline.onFrameReceived(detected, Buffer.from([]));
    res.json({ success: true });
  });

  // REST ParamLoader Endpoints
  app.get("/api/config/parameters/:profile", (req, res) => {
    const { profile } = req.params;
    const params = paramLoader.getParams(profile);
    res.json(params);
  });

  app.post("/api/config/parameters/:profile", (req, res) => {
    const { profile } = req.params;
    const params = req.body as InspectionParams;
    paramLoader.saveParams(profile, params);
    console.log(`[ParamLoader] Updated parameters for: ${profile}`);
    res.json({ success: true, profile });
  });

  app.post("/api/inspect", async (req, res) => {
    const { operatorId = "OP-1", lineId = "Line-1", image = null } = req.body;
    
    // Choose model and fetch parameters based on profile
    const modelName = currentProfile === "bolt" ? "bolt_metrometer" : "screw_inspector";
    const params = paramLoader.getParams(currentProfile);
    
    try {
      // In a real flow, 'image' would be a buffer from the camera or upload
      const dummyBuffer = Buffer.from([]); 
      const result = await triton.inspect(modelName, dummyBuffer, params);

      // Log to database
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
      console.error("Inspection error:", error);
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
    // Calculate stats
    // Total parts today
    const todayStmt = db.prepare(`
      SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN status = 'GOOD' THEN 1 ELSE 0 END) as good,
        SUM(CASE WHEN status = 'NG' THEN 1 ELSE 0 END) as ng
      FROM inspections
      WHERE date(timestamp) = date('now')
    `);
    const todayStats = todayStmt.get() as { total: number, good: number, ng: number };

    // PPM (Parts per minute) over the last 60 minutes
    const ppmStmt = db.prepare(`
      SELECT COUNT(*) * 1.0 / 60 as ppm
      FROM inspections
      WHERE timestamp >= datetime('now', '-60 minutes')
    `);
    const ppmStats = ppmStmt.get() as { ppm: number };

    // Hourly trend for today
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
        yield: todayStats.total > 0 ? ((todayStats.good / todayStats.total) * 100).toFixed(1) : 0
      },
      ppm: ppmStats.ppm ? ppmStats.ppm.toFixed(2) : 0,
      trend
    });
  });

  app.get("/api/dataset", (req, res) => {
    const page = parseInt(req.query.page as string) || 1;
    const limit = parseInt(req.query.limit as string) || 50;
    const offset = (page - 1) * limit;

    const stmt = db.prepare(`
      SELECT id, status, timestamp, operator_id, line_id, defect_name 
      FROM inspections 
      ORDER BY timestamp DESC
      LIMIT ? OFFSET ?
    `);
    const data = stmt.all(limit, offset);

    const countStmt = db.prepare("SELECT COUNT(*) as count FROM inspections");
    const count = (countStmt.get() as { count: number }).count;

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
      
      const insertMany = db.transaction((records) => {
        for (const record of records) {
          const timestamp = record.timestamp || new Date().toISOString();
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

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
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
