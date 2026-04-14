import { useState, useEffect } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  Legend,
} from "recharts";
import { Activity, CheckCircle2, XCircle, Target } from "lucide-react";

export default function Dashboard() {
  const [stats, setStats] = useState<any>(null);

  useEffect(() => {
    const fetchStats = async () => {
      try {
        const res = await fetch("/api/stats");
        const data = await res.json();
        setStats(data);
      } catch (error) {
        console.error("Failed to fetch stats", error);
      }
    };

    fetchStats();
    const interval = setInterval(fetchStats, 5000); // Poll every 5s
    return () => clearInterval(interval);
  }, []);

  if (!stats) {
    return (
      <div className="flex items-center justify-center h-full text-slate-500 font-mono">
        LOADING DASHBOARD...
      </div>
    );
  }

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8 pt-12">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-100 uppercase">
          Line Performance
        </h2>
        <p className="text-sm text-slate-400 mt-1 font-mono">
          REAL-TIME METRICS FOR LINE-1
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">
              Total Processed
            </span>
            <div className="w-10 h-10 rounded bg-slate-700 flex items-center justify-center text-slate-300">
              <Activity className="w-5 h-5" />
            </div>
          </div>
          <span className="text-4xl font-bold text-slate-100 font-mono tracking-tight">
            {stats.today.total}
          </span>
          <span className="text-xs text-slate-500 mt-2 font-medium">PARTS TODAY</span>
        </div>

        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">
              Quality Yield
            </span>
            <div className="w-10 h-10 rounded bg-orange-500/10 flex items-center justify-center text-orange-500">
              <Target className="w-5 h-5" />
            </div>
          </div>
          <span className="text-4xl font-bold text-orange-500 font-mono tracking-tight">
            {stats.today.yield}%
          </span>
          <span className="text-xs text-slate-500 mt-2 font-medium">TARGET: 99.5%</span>
        </div>

        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">
              Good Parts
            </span>
            <div className="w-10 h-10 rounded bg-emerald-500/10 flex items-center justify-center text-emerald-500">
              <CheckCircle2 className="w-5 h-5" />
            </div>
          </div>
          <span className="text-4xl font-bold text-emerald-500 font-mono tracking-tight">
            {stats.today.good}
          </span>
          <span className="text-xs text-slate-500 mt-2 font-medium">PASSED INSPECTION</span>
        </div>

        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <span className="text-xs font-bold text-slate-400 uppercase tracking-widest">
              NG Parts
            </span>
            <div className="w-10 h-10 rounded bg-rose-500/10 flex items-center justify-center text-rose-500">
              <XCircle className="w-5 h-5" />
            </div>
          </div>
          <span className="text-4xl font-bold text-rose-500 font-mono tracking-tight">
            {stats.today.ng}
          </span>
          <span className="text-xs text-slate-500 mt-2 font-medium">FAILED INSPECTION</span>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Hourly Trend Chart */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg">
          <div className="mb-6">
            <h3 className="text-lg font-bold text-slate-100 uppercase tracking-wide">Hourly Production</h3>
            <p className="text-xs text-slate-400 font-mono">TOTAL PARTS PROCESSED PER HOUR</p>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={stats.trend}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#334155" />
                <XAxis 
                  dataKey="hour" 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fill: '#94a3b8', fontSize: 12, fontFamily: 'monospace' }} 
                  dy={10}
                />
                <YAxis 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fill: '#94a3b8', fontSize: 12, fontFamily: 'monospace' }} 
                  dx={-10}
                />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', border: '1px solid #334155', color: '#f8fafc' }}
                  itemStyle={{ color: '#f8fafc' }}
                />
                <Line 
                  type="monotone" 
                  dataKey="total" 
                  stroke="#f97316" 
                  strokeWidth={3}
                  dot={{ r: 4, fill: '#f97316', strokeWidth: 2, stroke: '#1e293b' }}
                  activeDot={{ r: 6, strokeWidth: 0 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Quality Distribution Chart */}
        <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg">
          <div className="mb-6">
            <h3 className="text-lg font-bold text-slate-100 uppercase tracking-wide">Quality Distribution</h3>
            <p className="text-xs text-slate-400 font-mono">GOOD VS NG PARTS PER HOUR</p>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={stats.trend}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#334155" />
                <XAxis 
                  dataKey="hour" 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fill: '#94a3b8', fontSize: 12, fontFamily: 'monospace' }} 
                  dy={10}
                />
                <YAxis 
                  axisLine={false} 
                  tickLine={false} 
                  tick={{ fill: '#94a3b8', fontSize: 12, fontFamily: 'monospace' }} 
                  dx={-10}
                />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', border: '1px solid #334155', color: '#f8fafc' }}
                  cursor={{ fill: '#334155', opacity: 0.4 }}
                />
                <Legend iconType="circle" wrapperStyle={{ fontSize: '12px', paddingTop: '20px', color: '#94a3b8' }} />
                <Bar dataKey="good" name="Good" stackId="a" fill="#10b981" radius={[0, 0, 4, 4]} />
                <Bar dataKey="ng" name="NG" stackId="a" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Real-time metrics */}
      <div className="bg-orange-500 text-slate-900 p-6 rounded-xl shadow-lg flex items-center justify-between border border-orange-400">
        <div>
          <h3 className="text-xl font-bold uppercase tracking-widest">Live Processing Rate</h3>
          <p className="text-orange-900 text-sm font-medium">CALCULATED OVER THE LAST 60 MINUTES</p>
        </div>
        <div className="flex items-baseline gap-2">
          <span className="text-5xl font-bold font-mono tracking-tight">{stats.ppm}</span>
          <span className="text-orange-900 font-bold uppercase tracking-widest text-sm">PPM</span>
        </div>
      </div>
    </div>
  );
}
