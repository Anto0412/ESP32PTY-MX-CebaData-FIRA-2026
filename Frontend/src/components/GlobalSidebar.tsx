import React from "react";
import { LayoutDashboard, Table } from "lucide-react";

export type NavTab = "dashboard" | "parcelas";

interface GlobalSidebarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
}

export const GlobalSidebar: React.FC<GlobalSidebarProps> = ({
  activeTab,
  onTabChange,
}) => {
  return (
    <aside className="w-14 bg-slate-950 border-r border-slate-800 flex flex-col items-center py-4 justify-between z-30 shrink-0 h-full">
      {/* Navigation routes */}
      <div className="flex flex-col items-center gap-3 w-full">
        {/* Dashboard Tab */}
        <button
          onClick={() => onTabChange("dashboard")}
          className={`relative p-3 rounded-xl transition group ${
            activeTab === "dashboard"
              ? "bg-emerald-600 text-white shadow-lg shadow-emerald-950/50"
              : "text-slate-400 hover:text-white hover:bg-slate-900"
          }`}
          title="Dashboard (Mapa y KPIs)"
        >
          <LayoutDashboard className="h-5 w-5" />
          {/* Subtle indicator bar */}
          {activeTab === "dashboard" && (
            <span className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-5 bg-emerald-400 rounded-r-full" />
          )}
        </button>

        {/* Parcelas Tab */}
        <button
          onClick={() => onTabChange("parcelas")}
          className={`relative p-3 rounded-xl transition group ${
            activeTab === "parcelas"
              ? "bg-emerald-600 text-white shadow-lg shadow-emerald-950/50"
              : "text-slate-400 hover:text-white hover:bg-slate-900"
          }`}
          title="Parcelas (Directorio en Lista)"
        >
          <Table className="h-5 w-5" />
          {activeTab === "parcelas" && (
            <span className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-5 bg-emerald-400 rounded-r-full" />
          )}
        </button>
      </div>

      {/* Online indicator */}
      <div className="flex flex-col items-center gap-2">
        <div
          className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse"
          title="Sistema en línea"
        />
      </div>
    </aside>
  );
};
