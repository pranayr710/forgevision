import * as grpc from '@grpc/grpc-js';
import * as protoLoader from '@grpc/proto-loader';
import path from 'path';

export interface InspectionResult {
    status: 'GOOD' | 'NG';
    defectName?: string;
    anomalyScore?: number;
    diameter?: number;
    length?: number;
    overlayBase64?: string;
}

export class TritonClient {
    private client: any;
    private grpc_url: string;

    constructor(url: string = 'localhost:8001') {
        this.grpc_url = url;
        // In a real scenario, we'd load the GRPC protos here.
        // For this implementation, we'll mock the internal gRPC call 
        // until the proto files are available in the container.
    }

    async inspect(modelName: string, imageBuffer: Buffer, params?: any): Promise<InspectionResult> {
        console.log(`[Triton] Redirecting request to local Native AI Service (${modelName})`);
        
        try {
            const response = await fetch('http://localhost:5005/inspect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    profile: modelName === 'screw_inspector' ? 'screw' : 'bolt',
                    image: imageBuffer.toString('base64'),
                    params: params
                })
            });

            if (!response.ok) {
                throw new Error(`AI Service returned ${response.status}`);
            }

            const data: any = await response.json();

            if (data.error) {
                throw new Error(data.error);
            }

            if (modelName === 'screw_inspector') {
                return {
                    status: data.status,
                    anomalyScore: data.anomaly_score,
                    defectName: data.defect_type,
                    overlayBase64: data.overlay
                };
            } else {
                return {
                    status: data.status,
                    diameter: data.diameter_mm,
                    length: data.length_mm,
                    overlayBase64: '' // Metrology diagnostics are saved as files by the utility
                };
            }
        } catch (error) {
            console.error("[Triton] Native AI bridge failed:", error);
            // Fallback to error result
            return {
                status: 'NG',
                defectName: `Local AI Error: ${error}`
            };
        }
    }
}
