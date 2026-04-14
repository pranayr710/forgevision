import Database from 'better-sqlite3';
import path from 'path';

export interface CameraParams {
    exposureTimeUs: number;
    gainDb: number;
}

export interface InspectionParams {
    bolt: {
        refShaftLengthMm: number;
        refShaftDiamMm: number;
        nRays: number;
    };
    screw: {
        threshold: number;
    };
    camera: {
        bolt: CameraParams;
        screw: CameraParams;
    }
}

const DEFAULT_CONFIG: InspectionParams = {
    bolt: {
        refShaftLengthMm: 47.0,
        refShaftDiamMm: 15.92,
        nRays: 100
    },
    screw: {
        threshold: 1.0
    },
    camera: {
        bolt: { exposureTimeUs: 5000, gainDb: 0.0 },
        screw: { exposureTimeUs: 8000, gainDb: 6.0 }
    }
};

export class ParamLoader {
    private db: Database.Database;

    constructor(db: Database.Database) {
        this.db = db;
        this.initTable();
    }

    private initTable() {
        this.db.exec(`
            CREATE TABLE IF NOT EXISTS configurations (
                profile_name TEXT PRIMARY KEY,
                params_json TEXT NOT NULL
            );
        `);

        // Initialize defaults if empty
        const count = (this.db.prepare("SELECT COUNT(*) as count FROM configurations").get() as any).count;
        if (count === 0) {
            this.saveParams('bolt', DEFAULT_CONFIG);
            this.saveParams('screw', DEFAULT_CONFIG);
            console.log("[ParamLoader] Initialized with factory defaults.");
        }
    }

    public getParams(profile: string): InspectionParams {
        const row = this.db.prepare("SELECT params_json FROM configurations WHERE profile_name = ?").get(profile) as any;
        if (row) {
            return JSON.parse(row.params_json);
        }
        return DEFAULT_CONFIG;
    }

    public saveParams(profile: string, params: InspectionParams): void {
        const stmt = this.db.prepare("INSERT OR REPLACE INTO configurations (profile_name, params_json) VALUES (?, ?)");
        stmt.run(profile, JSON.stringify(params));
    }
}
