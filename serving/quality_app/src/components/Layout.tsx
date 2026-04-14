import { NavLink, Outlet } from "react-router-dom";
import { CheckCircle2, LayoutDashboard, Database, Settings } from "lucide-react";

export default function Layout() {
  return (
    <div className="flex h-screen bg-slate-900 text-slate-50 font-sans selection:bg-orange-500/30">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-800 border-r border-slate-700 flex flex-col shadow-2xl z-10">
        <div className="p-6 flex items-center gap-3">
          <div className="w-8 h-8 bg-orange-500 flex items-center justify-center rounded-sm text-white font-bold text-xl">
            N
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-widest text-white uppercase leading-tight">
              Nordic<br/><span className="text-slate-400 text-sm">Design</span>
            </h1>
          </div>
        </div>
        
        <div className="px-6 pb-4">
          <div className="h-1 w-full bg-slate-700 rounded-full overflow-hidden">
            <div className="h-full bg-orange-500 w-1/3"></div>
          </div>
          <p className="text-xs text-slate-400 mt-2 font-mono uppercase tracking-wider">Line-1 Station</p>
        </div>
        
        <nav className="flex-1 px-4 space-y-2 mt-4">
          <NavLink
            to="/"
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? "bg-orange-500 text-white shadow-lg shadow-orange-500/20"
                  : "text-slate-400 hover:bg-slate-700 hover:text-slate-100"
              }`
            }
          >
            <CheckCircle2 className="w-5 h-5" />
            Inspection
          </NavLink>
          <NavLink
            to="/dashboard"
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? "bg-orange-500 text-white shadow-lg shadow-orange-500/20"
                  : "text-slate-400 hover:bg-slate-700 hover:text-slate-100"
              }`
            }
          >
            <LayoutDashboard className="w-5 h-5" />
            Dashboard
          </NavLink>
          <NavLink
            to="/dataset"
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? "bg-orange-500 text-white shadow-lg shadow-orange-500/20"
                  : "text-slate-400 hover:bg-slate-700 hover:text-slate-100"
              }`
            }
          >
            <Database className="w-5 h-5" />
            Dataset
          </NavLink>
          <NavLink
            to="/defects"
            className={({ isActive }) =>
              `flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? "bg-orange-500 text-white shadow-lg shadow-orange-500/20"
                  : "text-slate-400 hover:bg-slate-700 hover:text-slate-100"
              }`
            }
          >
            <Settings className="w-5 h-5" />
            Defects
          </NavLink>
        </nav>

        <div className="p-4 border-t border-slate-700 bg-slate-800/50">
          <div className="flex items-center gap-3 px-3 py-2">
            <div className="w-8 h-8 rounded-full bg-slate-700 flex items-center justify-center text-sm font-bold text-orange-500 border border-slate-600">
              OP
            </div>
            <div>
              <p className="text-sm font-medium text-slate-200">Operator 1</p>
              <p className="text-xs text-orange-500 font-medium tracking-wider uppercase">Active Shift</p>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-auto relative bg-slate-900">
        {/* Decorative top band matching the machine's white band */}
        <div className="absolute top-0 left-0 right-0 h-2 bg-slate-100 z-0"></div>
        <div className="relative z-10 h-full">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
