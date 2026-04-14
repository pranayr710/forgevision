import { useState, useEffect, useRef } from "react";
import { format } from "date-fns";
import { Download, Search, Filter, Upload, Loader2 } from "lucide-react";

export default function Dataset() {
  const [data, setData] = useState<any[]>([]);
  const [pagination, setPagination] = useState({ total: 0, page: 1, limit: 50, totalPages: 1 });
  const [loading, setLoading] = useState(true);
  const [importing, setImporting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const fetchDataset = async (page = 1) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/dataset?page=${page}&limit=50`);
      const result = await res.json();
      setData(result.data);
      setPagination(result.pagination);
    } catch (error) {
      console.error("Failed to fetch dataset", error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDataset();
  }, []);

  const handleExport = () => {
    const csvContent = [
      ["ID", "Status", "Defect", "Timestamp", "Operator ID", "Line ID"].join(","),
      ...data.map(row => [
        row.id,
        row.status,
        row.defect_name || "",
        row.timestamp,
        row.operator_id,
        row.line_id
      ].join(","))
    ].join("\n");

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.setAttribute("href", url);
    link.setAttribute("download", `inspection_dataset_${format(new Date(), 'yyyyMMdd_HHmm')}.csv`);
    link.style.visibility = 'hidden';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleImportClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setImporting(true);
    const reader = new FileReader();
    reader.onload = async (event) => {
      try {
        const text = event.target?.result as string;
        const lines = text.split('\n').map(line => line.trim()).filter(line => line);
        
        // Assuming first line is header: ID,Status,Defect,Timestamp,Operator ID,Line ID
        const records = lines.slice(1).map(line => {
          // Handle potential quotes in CSV if needed, but simple split for now
          const parts = line.split(',');
          return { 
            status: parts[1]?.replace(/["']/g, ''), 
            defect_name: parts[2]?.replace(/["']/g, '') || null,
            timestamp: parts[3]?.replace(/["']/g, ''), 
            operator_id: parts[4]?.replace(/["']/g, ''), 
            line_id: parts[5]?.replace(/["']/g, '') 
          };
        }).filter(r => r.status); // Filter out empty lines

        const res = await fetch('/api/dataset/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ records })
        });

        if (res.ok) {
          fetchDataset(1); // Refresh to first page
        } else {
          alert('Failed to import records.');
        }
      } catch (error) {
        console.error('Error parsing or importing CSV:', error);
        alert('Error importing CSV. Please check the file format.');
      } finally {
        setImporting(false);
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="p-8 max-w-7xl mx-auto h-full flex flex-col pt-12">
      <header className="mb-8 flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-100 uppercase">
            Labeled Dataset
          </h2>
          <p className="text-sm text-slate-400 mt-1 font-mono">
            HISTORICAL INSPECTION RECORDS
          </p>
        </div>
        
        <div className="flex gap-3">
          <button className="flex items-center gap-2 px-4 py-2 bg-slate-800 border border-slate-700 rounded-lg text-sm font-bold text-slate-300 hover:bg-slate-700 transition-colors shadow-lg uppercase tracking-wider">
            <Filter className="w-4 h-4" />
            Filter
          </button>
          
          <input 
            type="file" 
            accept=".csv" 
            ref={fileInputRef} 
            onChange={handleFileChange} 
            className="hidden" 
          />
          <button 
            onClick={handleImportClick}
            disabled={importing}
            className="flex items-center gap-2 px-4 py-2 bg-slate-800 border border-slate-700 rounded-lg text-sm font-bold text-slate-300 hover:bg-slate-700 transition-colors shadow-lg uppercase tracking-wider disabled:opacity-50"
          >
            {importing ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
            Import CSV
          </button>

          <button 
            onClick={handleExport}
            className="flex items-center gap-2 px-4 py-2 bg-orange-500 text-white rounded-lg text-sm font-bold hover:bg-orange-600 transition-colors shadow-lg shadow-orange-500/20 uppercase tracking-wider"
          >
            <Download className="w-4 h-4" />
            Export CSV
          </button>
        </div>
      </header>

      <div className="flex-1 bg-slate-800 border border-slate-700 rounded-xl shadow-xl flex flex-col overflow-hidden">
        {/* Toolbar */}
        <div className="p-4 border-b border-slate-700 flex items-center justify-between bg-slate-800/80">
          <div className="relative w-72">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input 
              type="text" 
              placeholder="SEARCH RECORDS..." 
              className="w-full pl-9 pr-4 py-2 bg-slate-900 border border-slate-700 rounded-md text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-orange-500/50 focus:border-orange-500 transition-all font-mono"
            />
          </div>
          <div className="text-sm text-slate-400 font-bold uppercase tracking-widest">
            Total Records: <span className="text-slate-100 font-mono">{pagination.total}</span>
          </div>
        </div>

        {/* Table */}
        <div className="flex-1 overflow-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-900/80 text-slate-400 font-bold uppercase tracking-widest sticky top-0 backdrop-blur-sm z-10 border-b border-slate-700">
              <tr>
                <th className="px-6 py-4">ID</th>
                <th className="px-6 py-4">Status</th>
                <th className="px-6 py-4">Defect</th>
                <th className="px-6 py-4">Timestamp</th>
                <th className="px-6 py-4">Operator</th>
                <th className="px-6 py-4">Line</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700/50">
              {loading ? (
                <tr>
                  <td colSpan={6} className="px-6 py-12 text-center text-slate-500 font-mono uppercase">
                    Loading dataset...
                  </td>
                </tr>
              ) : data.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-6 py-12 text-center text-slate-500 font-mono uppercase">
                    No records found.
                  </td>
                </tr>
              ) : (
                data.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-700/30 transition-colors">
                    <td className="px-6 py-3 font-mono text-slate-400">
                      #{row.id.toString().padStart(5, '0')}
                    </td>
                    <td className="px-6 py-3">
                      <span className={`inline-flex items-center px-2.5 py-0.5 rounded text-xs font-bold tracking-wider uppercase border ${
                        row.status === 'GOOD' 
                          ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20' 
                          : 'bg-rose-500/10 text-rose-400 border-rose-500/20'
                      }`}>
                        {row.status}
                      </span>
                    </td>
                    <td className="px-6 py-3 text-slate-300 font-medium">
                      {row.defect_name ? (
                        <span className="text-rose-400 bg-rose-500/10 px-2 py-0.5 rounded text-xs border border-rose-500/20">
                          {row.defect_name}
                        </span>
                      ) : (
                        <span className="text-slate-600">-</span>
                      )}
                    </td>
                    <td className="px-6 py-3 text-slate-300 font-mono text-xs">
                      {format(new Date(row.timestamp), 'MMM dd, yyyy HH:mm:ss')}
                    </td>
                    <td className="px-6 py-3 text-slate-300 font-medium">{row.operator_id}</td>
                    <td className="px-6 py-3 text-slate-300 font-medium">{row.line_id}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="p-4 border-t border-slate-700 flex items-center justify-between bg-slate-800/80">
          <button 
            onClick={() => fetchDataset(pagination.page - 1)}
            disabled={pagination.page === 1 || loading}
            className="px-4 py-2 bg-slate-900 border border-slate-700 rounded-md text-sm font-bold text-slate-300 hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors uppercase tracking-wider"
          >
            Previous
          </button>
          <span className="text-sm text-slate-400 font-bold uppercase tracking-widest">
            Page <span className="text-slate-100 font-mono">{pagination.page}</span> of <span className="text-slate-100 font-mono">{pagination.totalPages}</span>
          </span>
          <button 
            onClick={() => fetchDataset(pagination.page + 1)}
            disabled={pagination.page === pagination.totalPages || loading}
            className="px-4 py-2 bg-slate-900 border border-slate-700 rounded-md text-sm font-bold text-slate-300 hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors uppercase tracking-wider"
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}
