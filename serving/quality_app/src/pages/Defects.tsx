import { useState, useEffect } from "react";
import { Plus, Trash2, Loader2, AlertCircle } from "lucide-react";

interface Defect {
  id: number;
  name: string;
  line_id: string;
}

export default function Defects() {
  const [defects, setDefects] = useState<Defect[]>([]);
  const [loading, setLoading] = useState(true);
  const [newLineId, setNewLineId] = useState("Line-1");
  const [newDefectName, setNewDefectName] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [filterLineId, setFilterLineId] = useState("Line-1");

  const fetchDefects = async (lineId: string) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/defects?lineId=${lineId}`);
      if (res.ok) {
        const data = await res.json();
        setDefects(data);
      }
    } catch (error) {
      console.error("Failed to fetch defects", error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDefects(filterLineId);
  }, [filterLineId]);

  const handleAddDefect = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newDefectName.trim() || !newLineId.trim()) return;

    setIsSubmitting(true);
    try {
      const res = await fetch("/api/defects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: newDefectName.trim(), lineId: newLineId.trim() }),
      });
      
      if (res.ok) {
        setNewDefectName("");
        if (newLineId === filterLineId) {
          fetchDefects(filterLineId);
        }
      }
    } catch (error) {
      console.error("Failed to add defect", error);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDeleteDefect = async (id: number) => {
    if (!confirm("Are you sure you want to delete this defect?")) return;
    
    try {
      const res = await fetch(`/api/defects/${id}`, {
        method: "DELETE",
      });
      if (res.ok) {
        fetchDefects(filterLineId);
      }
    } catch (error) {
      console.error("Failed to delete defect", error);
    }
  };

  return (
    <div className="p-8 max-w-5xl mx-auto h-full flex flex-col pt-12">
      <header className="mb-8">
        <h2 className="text-2xl font-bold tracking-tight text-slate-100 uppercase">
          Defect Management
        </h2>
        <p className="text-sm text-slate-400 mt-1 font-mono">
          CONFIGURE DEFECT TYPES PER PRODUCTION LINE
        </p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Add Defect Form */}
        <div className="lg:col-span-1">
          <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg">
            <h3 className="text-lg font-bold text-slate-100 uppercase tracking-wide mb-6">
              Add New Defect
            </h3>
            <form onSubmit={handleAddDefect} className="space-y-4">
              <div>
                <label className="block text-xs font-bold text-slate-400 uppercase tracking-widest mb-2">
                  Line ID
                </label>
                <input
                  type="text"
                  value={newLineId}
                  onChange={(e) => setNewLineId(e.target.value)}
                  placeholder="e.g., Line-1"
                  className="w-full px-4 py-2 bg-slate-900 border border-slate-700 rounded-md text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-orange-500/50 focus:border-orange-500 transition-all font-mono"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-bold text-slate-400 uppercase tracking-widest mb-2">
                  Defect Name
                </label>
                <input
                  type="text"
                  value={newDefectName}
                  onChange={(e) => setNewDefectName(e.target.value)}
                  placeholder="e.g., Scratch, Dent"
                  className="w-full px-4 py-2 bg-slate-900 border border-slate-700 rounded-md text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-orange-500/50 focus:border-orange-500 transition-all font-mono"
                  required
                />
              </div>
              <button
                type="submit"
                disabled={isSubmitting || !newDefectName.trim() || !newLineId.trim()}
                className="w-full flex items-center justify-center gap-2 px-4 py-2 bg-orange-500 text-white rounded-lg text-sm font-bold hover:bg-orange-600 transition-colors shadow-lg shadow-orange-500/20 uppercase tracking-wider disabled:opacity-50 disabled:cursor-not-allowed mt-4"
              >
                {isSubmitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Plus className="w-4 h-4" />}
                Create Defect
              </button>
            </form>
          </div>
        </div>

        {/* Defect List */}
        <div className="lg:col-span-2 flex flex-col">
          <div className="bg-slate-800 border border-slate-700 rounded-xl shadow-xl flex flex-col flex-1 overflow-hidden">
            <div className="p-4 border-b border-slate-700 flex items-center justify-between bg-slate-800/80">
              <div className="flex items-center gap-4">
                <label className="text-xs font-bold text-slate-400 uppercase tracking-widest">
                  Filter by Line:
                </label>
                <input
                  type="text"
                  value={filterLineId}
                  onChange={(e) => setFilterLineId(e.target.value)}
                  placeholder="Line ID"
                  className="w-48 px-3 py-1.5 bg-slate-900 border border-slate-700 rounded-md text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-orange-500/50 focus:border-orange-500 transition-all font-mono"
                />
              </div>
              <div className="text-sm text-slate-400 font-bold uppercase tracking-widest">
                Total: <span className="text-slate-100 font-mono">{defects.length}</span>
              </div>
            </div>

            <div className="flex-1 overflow-auto p-4">
              {loading ? (
                <div className="flex flex-col items-center justify-center h-full text-slate-500">
                  <Loader2 className="w-8 h-8 animate-spin mb-4" />
                  <p className="font-mono uppercase tracking-widest text-sm">Loading defects...</p>
                </div>
              ) : defects.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-full text-slate-500">
                  <AlertCircle className="w-8 h-8 mb-4 opacity-50" />
                  <p className="font-mono uppercase tracking-widest text-sm">No defects configured for this line.</p>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {defects.map((defect) => (
                    <div 
                      key={defect.id} 
                      className="bg-slate-900 border border-slate-700 rounded-lg p-4 flex items-center justify-between group hover:border-slate-600 transition-colors"
                    >
                      <div>
                        <p className="text-slate-100 font-bold">{defect.name}</p>
                        <p className="text-xs text-slate-500 font-mono mt-1">ID: #{defect.id.toString().padStart(4, '0')}</p>
                      </div>
                      <button
                        onClick={() => handleDeleteDefect(defect.id)}
                        className="p-2 text-slate-500 hover:text-rose-500 hover:bg-rose-500/10 rounded-md transition-colors opacity-0 group-hover:opacity-100 focus:opacity-100"
                        title="Delete Defect"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
