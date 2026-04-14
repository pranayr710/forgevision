import { useState, useEffect } from "react";
import { Check, X, Loader2, Settings } from "lucide-react";
import { motion, AnimatePresence } from "motion/react";

interface Defect {
  id: number;
  name: string;
}

export default function Inspection() {
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [lastResult, setLastResult] = useState<"GOOD" | "NG" | null>(null);
  const [stats, setStats] = useState({ total: 0, good: 0, ng: 0, yield: "0.0" });
  const [defects, setDefects] = useState<Defect[]>([]);
  
  const [lineId, setLineId] = useState("");
  const [isLineSelected, setIsLineSelected] = useState(false);
  const [currentProfile, setCurrentProfile] = useState<"bolt" | "screw">("bolt");
  const [measurement, setMeasurement] = useState<any>(null);
  const [isConfigOpen, setIsConfigOpen] = useState(false);
  const [config, setConfig] = useState<any>(null);
  const [isPartPresent, setIsPartPresent] = useState(false);
  const [liveFrame, setLiveFrame] = useState<string | null>(null);
  const [currentId, setCurrentId] = useState<number>(0);
  const [recentResults, setRecentResults] = useState<any[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingSnapshot, setProcessingSnapshot] = useState<string | null>(null);
  const [queueSize, setQueueSize] = useState(0);

  const fetchStats = async () => {
    try {
      const res = await fetch("/api/stats");
      const data = await res.json();
      setStats(data.today);
    } catch (error) {
      console.error("Failed to fetch stats", error);
    }
  };

  const fetchDefects = async (currentLineId: string) => {
    try {
      const res = await fetch(`/api/defects?lineId=${currentLineId}`);
      if (res.ok) {
        const data = await res.json();
        setDefects(data);
      }
    } catch (error) {
      console.error("Failed to fetch defects", error);
    }
  };

  const fetchProfile = async () => {
    try {
      const res = await fetch("/api/config/profile");
      const data = await res.json();
      setCurrentProfile(data.profile);
    } catch (e) {
      console.error("Failed to fetch profile", e);
    }
  };

  const fetchConfig = async (profile: string) => {
    try {
      const res = await fetch(`/api/config/parameters/${profile}`);
      const data = await res.json();
      setConfig(data);
    } catch (e) {
      console.error("Failed to fetch configuration", e);
    }
  };

  useEffect(() => {
    fetchStats();
    fetchProfile();

    // Poll for pipeline status and stats (High-speed simulation)
    const interval = setInterval(async () => {
      try {
        // 1. Fetch live frame and presence
        const resPipeline = await fetch("/api/pipeline/status");
        const dataPipeline = await resPipeline.json();
        if (dataPipeline.isPartPresent && !isPartPresent) {
           setMeasurement(null); // Clear previous result card immediately on part arrival
           setLastResult(null);
        }
        setIsPartPresent(dataPipeline.isPartPresent);
        
        if (dataPipeline.liveFrame) {
           setLiveFrame(dataPipeline.liveFrame);
        }
        setIsProcessing(dataPipeline.isProcessing);
        setProcessingSnapshot(dataPipeline.processingSnapshot);
        setQueueSize(dataPipeline.queueSize || 0);
        
        if (dataPipeline.lastId && dataPipeline.lastId !== currentId) {
           setCurrentId(dataPipeline.lastId);
           // Immediately fetch the specifically analyzed image for the result card
           const resResults = await fetch("/api/dataset?limit=1");
           const dataResults = await resResults.json();
           if (dataResults.data && dataResults.data[0]) {
             setMeasurement(dataResults.data[0]);
             setLastResult(dataResults.data[0].status);
             setTimeout(() => setLastResult(null), 3000);
           }
        }

        // 2. Fetch Stats (Live update Count and Yield)
        const resStats = await fetch("/api/stats");
        const dataStats = await resStats.json();
        setStats(dataStats.today);

        // 3. Fetch Recent Results (Log below feed)
        const resResults = await fetch("/api/dataset?limit=5");
        const dataResults = await resResults.json();
        setRecentResults(dataResults.data);

      } catch (e) {}
    }, 1000); // 1-second refresh for stats/log stability

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (currentProfile) {
      fetchConfig(currentProfile);
    }
  }, [currentProfile]);

  const handleSaveConfig = async () => {
    try {
      const res = await fetch(`/api/config/parameters/${currentProfile}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      if (res.ok) {
        setIsConfigOpen(false);
        // Refresh local state
        fetchConfig(currentProfile);
      }
    } catch (e) {
      console.error("Failed to save configuration", e);
    }
  };

  const handleProfileSwitch = async (profile: "bolt" | "screw") => {
    try {
      const res = await fetch("/api/config/profile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile }),
      });
      if (res.ok) {
        setCurrentProfile(profile);
        setMeasurement(null);
      }
    } catch (e) {
      console.error("Failed to switch profile", e);
    }
  };

  const handleStartInspection = (e: React.FormEvent) => {
    e.preventDefault();
    if (lineId.trim()) {
      setIsLineSelected(true);
      fetchDefects(lineId.trim());
    }
  };

  const handleInspect = async (status: "GOOD" | "NG", defectName: string | null = null) => {
    setIsSubmitting(true);
    setMeasurement(null);
    try {
      const res = await fetch("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ operatorId: "OP-1", lineId: lineId.trim() }),
      });
      if (res.ok) {
        const result = await res.json();
        setLastResult(result.status);
        setMeasurement(result);
        fetchStats();
        setTimeout(() => setLastResult(null), 3000);
      }
    } catch (error) {
      console.error("Failed to submit inspection", error);
    } finally {
      setIsSubmitting(false);
    }
  };

  if (!isLineSelected) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-8 max-w-md mx-auto">
        <div className="bg-slate-800 p-8 rounded-2xl border border-slate-700 shadow-2xl w-full">
          <div className="flex justify-center mb-6">
            <div className="w-16 h-16 bg-orange-500/20 rounded-full flex items-center justify-center text-orange-500">
              <Settings className="w-8 h-8" />
            </div>
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100 uppercase text-center mb-2">
            Station Setup
          </h2>
          <p className="text-sm text-slate-400 font-mono text-center mb-8">
            ENTER LINE ID TO BEGIN INSPECTION
          </p>
          
          <form onSubmit={handleStartInspection} className="space-y-6">
            <div>
              <label className="block text-xs font-bold text-slate-400 uppercase tracking-widest mb-2">
                Production Line ID
              </label>
              <input
                type="text"
                value={lineId}
                onChange={(e) => setLineId(e.target.value)}
                placeholder="e.g., Line-1"
                className="w-full px-4 py-3 bg-slate-900 border border-slate-700 rounded-lg text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-orange-500/50 focus:border-orange-500 transition-all font-mono text-lg"
                required
                autoFocus
              />
            </div>
            <button
              type="submit"
              disabled={!lineId.trim()}
              className="w-full py-3 bg-orange-500 text-white rounded-lg font-bold hover:bg-orange-600 transition-colors shadow-lg shadow-orange-500/20 uppercase tracking-wider disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Start Inspection
            </button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col p-8 max-w-5xl mx-auto pt-12">
      <header className="mb-8 flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100 uppercase">
            Part Inspection
          </h2>
          <div className="flex items-center gap-3 mt-1">
            <p className="text-sm text-slate-400 font-mono">
              SYSTEM STATUS: READY
            </p>
            <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-xs font-bold text-orange-500 font-mono uppercase">
              {lineId}
            </span>
            <button 
              onClick={() => setIsLineSelected(false)}
              className="text-xs text-slate-500 hover:text-slate-300 underline underline-offset-2 transition-colors"
            >
              Change Line
            </button>
          </div>
        </div>

        {/* Hybrid Presence Indicator */}
        <div className="flex items-center gap-3 bg-slate-800/50 px-4 py-2 rounded-full border border-slate-700">
           <div className={`w-3 h-3 rounded-full shadow-[0_0_10px_rgba(0,0,0,0.5)] transition-all duration-300 ${isPartPresent ? 'bg-emerald-500 shadow-emerald-500/50 scale-125' : 'bg-slate-600'}`}></div>
           <span className={`text-[10px] font-bold uppercase tracking-tighter ${isPartPresent ? 'text-emerald-400' : 'text-slate-500'}`}>
              {isPartPresent ? 'Object Detected' : 'Clear'}
           </span>
        </div>

        {/* Profile Toggle */}
        <div className="flex bg-slate-800 p-1 rounded-lg border border-slate-700">
          <button
            onClick={() => handleProfileSwitch("bolt")}
            className={`px-4 py-1.5 rounded-md text-xs font-bold uppercase transition-all ${
              currentProfile === "bolt" 
                ? "bg-orange-500 text-white shadow-lg" 
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Bolt Metrology
          </button>
          <button
            onClick={() => handleProfileSwitch("screw")}
            className={`px-4 py-1.5 rounded-md text-xs font-bold uppercase transition-all ${
              currentProfile === "screw" 
                ? "bg-orange-500 text-white shadow-lg" 
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Screw Inspection
          </button>
        </div>
        
        {/* Quick Stats */}
        <div className="flex gap-4">
          <div className="bg-slate-800 px-5 py-3 rounded-lg border border-slate-700 shadow-lg flex flex-col items-end">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">Yield</span>
            <span className="text-xl font-bold text-orange-500 font-mono">{stats.yield}%</span>
          </div>
          <div className="bg-slate-800 px-5 py-3 rounded-lg border border-slate-700 shadow-lg flex flex-col items-end">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">Count</span>
            <span className="text-xl font-bold text-slate-100 font-mono">{stats.total}</span>
          </div>
          <button
            onClick={() => setIsConfigOpen(true)}
            className="bg-slate-800 p-3 rounded-lg border border-slate-700 shadow-xl text-orange-500 hover:text-white hover:bg-orange-500 transition-all active:scale-95"
          >
            <Settings className="w-6 h-6" />
          </button>
        </div>
      </header>

      {/* Configuration Sidebar */}
      <AnimatePresence>
        {isConfigOpen && config && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setIsConfigOpen(false)}
              className="fixed inset-0 bg-black/60 backdrop-blur-sm z-40"
            />
            <motion.div
              initial={{ x: "100%" }}
              animate={{ x: 0 }}
              exit={{ x: "100%" }}
              className="fixed right-0 top-0 bottom-0 w-80 bg-slate-900 border-l border-slate-700 p-6 z-50 shadow-2xl overflow-y-auto"
            >
              <div className="flex items-center justify-between mb-8">
                <h3 className="text-lg font-bold text-white uppercase tracking-wider">Parameters</h3>
                <button onClick={() => setIsConfigOpen(false)} className="text-slate-400 hover:text-white">
                  <X />
                </button>
              </div>

              <div className="space-y-8">
                {/* Camera Settings */}
                <section>
                  <h4 className="text-xs font-bold text-orange-500 uppercase tracking-[0.2em] mb-4">Camera Settings</h4>
                  <div className="space-y-4">
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">EXPOSURE (µs)</label>
                      <input
                        type="number"
                        value={config.camera[currentProfile].exposureTimeUs}
                        onChange={(e) => {
                          const newConfig = { ...config };
                          newConfig.camera[currentProfile].exposureTimeUs = parseInt(e.target.value);
                          setConfig(newConfig);
                        }}
                        className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-white font-mono text-sm"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">GAIN (dB)</label>
                      <input
                        type="number"
                        step="0.1"
                        value={config.camera[currentProfile].gainDb}
                        onChange={(e) => {
                          const newConfig = { ...config };
                          newConfig.camera[currentProfile].gainDb = parseFloat(e.target.value);
                          setConfig(newConfig);
                        }}
                        className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-white font-mono text-sm"
                      />
                    </div>
                  </div>
                </section>

                {/* Model Settings */}
                <section>
                  <h4 className="text-xs font-bold text-orange-500 uppercase tracking-[0.2em] mb-4">
                    {currentProfile === 'bolt' ? 'Metrology Spec' : 'Anomaly Logic'}
                  </h4>
                  <div className="space-y-4">
                    {currentProfile === 'bolt' ? (
                      <>
                        <div>
                          <label className="block text-xs text-slate-400 mb-1">SHAFT LENGTH (mm)</label>
                          <input
                            type="number"
                            step="0.01"
                            value={config.bolt.refShaftLengthMm}
                            onChange={(e) => {
                              const newConfig = { ...config };
                              newConfig.bolt.refShaftLengthMm = parseFloat(e.target.value);
                              setConfig(newConfig);
                            }}
                            className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-white font-mono text-sm"
                          />
                        </div>
                        <div>
                          <label className="block text-xs text-slate-400 mb-1">SHAFT DIA (mm)</label>
                          <input
                            type="number"
                            step="0.01"
                            value={config.bolt.refShaftDiamMm}
                            onChange={(e) => {
                              const newConfig = { ...config };
                              newConfig.bolt.refShaftDiamMm = parseFloat(e.target.value);
                              setConfig(newConfig);
                            }}
                            className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-white font-mono text-sm"
                          />
                        </div>
                      </>
                    ) : (
                      <div>
                        <label className="block text-xs text-slate-400 mb-1">ANOMALY THRESHOLD</label>
                        <input
                          type="number"
                          step="0.1"
                          value={config.screw.threshold}
                          onChange={(e) => {
                            const newConfig = { ...config };
                            newConfig.screw.threshold = parseFloat(e.target.value);
                            setConfig(newConfig);
                          }}
                          className="w-full bg-slate-800 border border-slate-700 rounded p-2 text-white font-mono text-sm"
                        />
                      </div>
                    )}
                  </div>
                </section>

                <button
                  onClick={handleSaveConfig}
                  className="w-full py-3 bg-emerald-600 text-white rounded font-bold uppercase text-xs tracking-widest hover:bg-emerald-500 transition-colors shadow-lg shadow-emerald-900/40"
                >
                  Apply & Save
                </button>
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>

      <div className="flex-1 flex flex-col items-center justify-center gap-12">
        {/* Image Placeholder - Amber tinted like the machine window */}
        <div className="w-full max-w-3xl aspect-video bg-slate-950 rounded-xl border-4 border-slate-800 flex items-center justify-center relative overflow-hidden shadow-2xl">
          {liveFrame ? (
            <img 
               src={`data:image/jpeg;base64,${liveFrame}`} 
               alt="Live Feed" 
               className="absolute inset-0 w-full h-full object-cover"
            />
          ) : (
            <>
              <div className="absolute inset-0 bg-[url('https://picsum.photos/seed/manufacturing/800/600')] bg-cover bg-center opacity-40 grayscale"></div>
              {/* Amber tint overlay */}
              <div className="absolute inset-0 bg-orange-600/30 mix-blend-multiply"></div>
              <div className="absolute inset-0 bg-gradient-to-t from-orange-900/40 to-transparent"></div>
            </>
          )}
          
          <div className="relative z-10 flex flex-col items-center drop-shadow-md">
            {isProcessing ? (
               <div className="bg-slate-900/90 p-6 rounded-xl border border-orange-500/50 backdrop-blur-sm shadow-2xl animate-pulse">
                  <h4 className="text-sm font-bold mb-4 text-orange-400 flex items-center gap-3">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    {queueSize > 1 ? `ANALYZING (QUEUE: ${queueSize})` : 'ANALYZING PART...'}
                  </h4>
                  {processingSnapshot && (
                    <div className="w-64 aspect-video bg-slate-800 rounded-lg border border-slate-700 overflow-hidden mb-2">
                       <img src={`data:image/jpeg;base64,${processingSnapshot}`} className="w-full h-full object-cover grayscale" />
                    </div>
                  )}
                  <p className="text-[10px] text-slate-500 font-mono text-center">
                    {queueSize > 1 ? `${queueSize} PARTS WAITING IN PIPELINE` : 'LOCK-ON ACTIVE • PROCESSING'}
                  </p>
               </div>
            ) : isSubmitting ? (
              <div className="bg-slate-900/80 p-4 rounded-full backdrop-blur-sm border border-orange-500/50">
                 <Loader2 className="w-8 h-8 animate-spin text-orange-500" />
              </div>
            ) : measurement ? (
              <div className="bg-slate-900/90 p-6 rounded-xl border border-orange-500/50 backdrop-blur-sm">
                <h4 className="text-xl font-bold mb-4 border-b border-slate-700 pb-2 flex items-center justify-between gap-8 text-orange-400">
                  <span>RESULT: {measurement.status}</span>
                  <span className={measurement.status === 'GOOD' ? 'text-emerald-500' : 'text-rose-500'}>
                    {measurement.status === 'GOOD' ? <Check /> : <X />}
                  </span>
                </h4>

                {/* SNAPSHOT: Show the exact frame that was analyzed */}
                {measurement.image_base64 && (
                  <div className="w-full aspect-video bg-slate-800 rounded-lg border border-slate-700 overflow-hidden mb-4 shadow-inner">
                    <img 
                      src={`data:image/jpeg;base64,${measurement.image_base64}`} 
                      className="w-full h-full object-cover" 
                      alt="Captured Snapshot" 
                    />
                  </div>
                )}
                <div className="space-y-2 font-mono text-sm mb-4">
                  <div className="flex justify-between gap-12">
                    <span className="text-slate-400 italic">ANOMALY SCORE:</span>
                    <span className="font-bold text-slate-100">{measurement.anomalyScore?.toFixed(4)}</span>
                  </div>
                  {measurement.defectName && (
                    <div className="flex justify-between gap-12 text-rose-400">
                      <span className="italic">SUMMARY:</span>
                      <span className="font-bold">{measurement.defectName}</span>
                    </div>
                  )}
                  {currentProfile === 'bolt' && measurement.diameter && (
                    <>
                      <div className="flex justify-between gap-12">
                        <span className="text-slate-400 italic">DIAMETER:</span>
                        <span className="font-bold text-slate-100">{measurement.diameter?.toFixed(3)} mm</span>
                      </div>
                      <div className="flex justify-between gap-12">
                        <span className="text-slate-400 italic">LENGTH:</span>
                        <span className="font-bold text-slate-100">{measurement.length?.toFixed(3)} mm</span>
                      </div>
                    </>
                  )}
                </div>

                {/* Side-by-Side Unified Diagnostics (FIX #3) */}
                {measurement.status === 'NG' && measurement.images && (
                  <div className="grid grid-cols-3 gap-3 pt-4 border-t border-slate-700">
                    <div className="flex flex-col gap-1">
                      <div className="aspect-square bg-slate-800 rounded border border-slate-700 overflow-hidden">
                        <img src={`data:image/jpeg;base64,${measurement.images.original}`} className="w-full h-full object-cover" alt="Captured" />
                      </div>
                      <span className="text-[10px] font-bold text-slate-500 text-center uppercase">Captured</span>
                    </div>
                    <div className="flex flex-col gap-1">
                      <div className="aspect-square bg-slate-800 rounded border-2 border-rose-500 overflow-hidden shadow-[0_0_10px_rgba(244,63,94,0.3)]">
                        <img src={`data:image/jpeg;base64,${measurement.images.heatmap}`} className="w-full h-full object-cover" alt="Anomaly Map" />
                      </div>
                      <span className="text-[10px] font-bold text-slate-500 text-center uppercase">Anomaly Map</span>
                    </div>
                    <div className="flex flex-col gap-1">
                      <div className="aspect-square bg-slate-800 rounded border border-slate-700 overflow-hidden">
                        <img src={`data:image/png;base64,${measurement.images.mask}`} className="w-full h-full object-cover grayscale invert opacity-80" alt="Defect Regions" />
                      </div>
                      <span className="text-[10px] font-bold text-slate-500 text-center uppercase">Defect Regions</span>
                    </div>
                  </div>
                )}
                
                {measurement.status === 'GOOD' && measurement.images && (
                   <div className="pt-4 border-t border-slate-700 flex justify-center">
                      <div className="w-32 aspect-square bg-slate-800 rounded-full border-2 border-emerald-500 overflow-hidden p-1">
                         <img src={`data:image/jpeg;base64,${measurement.images.original}`} className="w-full h-full object-cover rounded-full" alt="Nominal" />
                      </div>
                   </div>
                )}
              </div>
            ) : !isPartPresent ? null : null}
            {!isSubmitting && !measurement && (
              <p className="text-[10px] font-mono mt-4 bg-slate-900/80 px-3 py-1 rounded border border-orange-500/30 text-orange-500">
                DATABASE ID: #{currentId.toString().padStart(5, '0')}
              </p>
            )}
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex flex-col gap-6 w-full max-w-3xl">
          <div className="flex gap-6 w-full">
            <button
              onClick={() => handleInspect("GOOD")}
              disabled={isSubmitting}
              className="flex-1 group relative overflow-hidden rounded-xl bg-orange-500 text-white p-6 transition-all hover:bg-orange-600 active:scale-[0.98] shadow-lg shadow-orange-500/20 uppercase font-bold tracking-[0.2em]"
            >
              Trigger Static Inspection
            </button>
          </div>

          {/* Live Result Log Below Feed (Updated FIX #3) */}
          <div className="bg-slate-900/40 p-4 rounded-xl border border-slate-800 shadow-inner">
             <h3 className="text-[10px] font-bold text-slate-500 uppercase tracking-[0.2em] mb-3 flex items-center justify-between">
                <span>Live Inspection Log</span>
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
             </h3>
             <div className="space-y-2">
                {recentResults.length > 0 ? recentResults.map(res => (
                   <div key={res.id} className="flex items-center justify-between bg-slate-800/60 p-3 rounded-lg border border-slate-700/50 hover:border-slate-500 transition-colors">
                      <div className="flex items-center gap-4">
                          <div className="relative">
                             <div className={`w-8 h-8 rounded shrink-0 flex items-center justify-center font-bold text-xs ${res.status === 'GOOD' ? 'bg-emerald-500/10 text-emerald-500' : 'bg-rose-500/10 text-rose-500'}`}>
                                {res.status === 'GOOD' ? <Check className="w-4 h-4" /> : <X className="w-4 h-4" />}
                             </div>
                             {res.image_base64 && (
                               <div className="absolute -top-1 -left-1 w-4 h-4 rounded-full border-2 border-slate-900 bg-slate-800 overflow-hidden">
                                 <img src={`data:image/jpeg;base64,${res.image_base64}`} className="w-full h-full object-cover" />
                               </div>
                             )}
                          </div>
                          <div>
                             <p className="text-xs font-bold text-slate-200 uppercase">
                                {res.status === 'GOOD' ? 'NOMINAL QUALITY' : (res.defect_name || 'SURFACE DEFECT')}
                             </p>
                             <p className="text-[10px] text-slate-500 font-mono">
                                ID: #{res.id.toString().padStart(5, '0')} • {res.status === 'GOOD' ? 'Score' : 'Detected'} at {new Date(res.timestamp).toLocaleTimeString()}
                             </p>
                          </div>
                      </div>
                      <div className="flex flex-col items-end gap-1">
                        <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${res.status === 'GOOD' ? 'text-emerald-500 border border-emerald-500/20' : 'text-rose-500 border border-rose-500/20'}`}>
                           {res.status}
                        </span>
                        {/* Dummy score for log if not provided by DB, but giving operator signal */}
                        <span className="text-[9px] font-mono text-slate-500">RefId: {res.id * 7}</span>
                      </div>
                   </div>
                )) : (
                   <p className="text-center py-4 text-xs text-slate-600 italic">No recent inspections found</p>
                )}
             </div>
          </div>

          <div className="flex justify-center mt-4">
             <button 
                onMouseDown={() => fetch("/api/pipeline/simulate_trigger", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({detected: true}) })}
                onMouseUp={() => fetch("/api/pipeline/simulate_trigger", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({detected: false}) })}
                className="text-[10px] text-slate-600 hover:text-orange-500 uppercase font-bold tracking-widest transition-colors cursor-pointer"
             >
                Hold to Simulate Part Arrival (Debug)
             </button>
          </div>
        </div>

        {/* Feedback Toast */}
        <div className="h-16">
          <AnimatePresence>
            {lastResult && (
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                className={`px-6 py-3 rounded-full font-bold tracking-wider uppercase shadow-lg border ${
                  lastResult === "GOOD" 
                    ? "bg-emerald-950/80 text-emerald-400 border-emerald-500/50" 
                    : "bg-rose-950/80 text-rose-400 border-rose-500/50"
                }`}
              >
                Part marked as {lastResult}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
