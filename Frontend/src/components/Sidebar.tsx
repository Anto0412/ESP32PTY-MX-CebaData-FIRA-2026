import React from "react";
import { Search, Filter, X, RotateCcw, CheckCircle2 } from "lucide-react";

interface SidebarProps {
  totalCount: number;
  filteredCount: number;
  searchTerm: string;
  onSearchChange: (val: string) => void;
  selectedEstado: string;
  onEstadoChange: (val: string) => void;
  selectedMunicipio: string;
  onMunicipioChange: (val: string) => void;
  selectedConjunto: string;
  onConjuntoChange: (val: string) => void;
  estados: string[];
  municipios: string[];
  onClose: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  totalCount,
  filteredCount,
  searchTerm,
  onSearchChange,
  selectedEstado,
  onEstadoChange,
  selectedMunicipio,
  onMunicipioChange,
  selectedConjunto,
  onConjuntoChange,
  estados,
  municipios,
  onClose,
}) => {
  const hasFilters = Boolean(searchTerm || selectedEstado || selectedMunicipio || selectedConjunto);

  const resetFilters = () => {
    onSearchChange("");
    onEstadoChange("");
    onMunicipioChange("");
    onConjuntoChange("");
  };

  return (
    <aside className="w-80 bg-slate-950 border-r border-slate-800 flex flex-col h-full z-20 shadow-2xl shrink-0">
      {/* Header */}
      <div className="p-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/50">
        <div className="flex items-center gap-2 text-slate-200 font-semibold text-sm">
          <Filter className="h-4 w-4 text-emerald-400" />
          <span>Filtros Generales</span>
        </div>
        <div className="flex items-center gap-2">
          {hasFilters && (
            <button
              onClick={resetFilters}
              className="text-xs text-slate-400 hover:text-rose-400 flex items-center gap-1 transition px-2 py-1 rounded bg-slate-900 hover:bg-slate-800"
              title="Restablecer todos los filtros"
            >
              <RotateCcw className="h-3 w-3" /> Limpiar
            </button>
          )}
          <button
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition"
            title="Cerrar panel de filtros"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Filter Controls Form */}
      <div className="p-4 space-y-4 flex-1 overflow-y-auto">
        {/* Search Input */}
        <div>
          <label className="text-xs font-medium text-slate-300 block mb-1.5">
            Búsqueda por ID de Parcela
          </label>
          <div className="relative">
            <Search className="h-4 w-4 absolute left-3 top-2.5 text-slate-500" />
            <input
              type="text"
              placeholder="Ej. AGC_001, AGC_150..."
              value={searchTerm}
              onChange={(e) => onSearchChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded-lg pl-9 pr-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-emerald-500 transition"
            />
          </div>
        </div>

        {/* Estado Select */}
        <div>
          <label className="text-xs font-medium text-slate-300 block mb-1.5">
            Estado
          </label>
          <select
            value={selectedEstado}
            onChange={(e) => onEstadoChange(e.target.value)}
            className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
          >
            <option value="">Todos los Estados ({estados.length})</option>
            {estados.map((est) => (
              <option key={est} value={est}>
                {est}
              </option>
            ))}
          </select>
        </div>

        {/* Municipio Select */}
        <div>
          <label className="text-xs font-medium text-slate-300 block mb-1.5">
            Municipio
          </label>
          <select
            value={selectedMunicipio}
            onChange={(e) => onMunicipioChange(e.target.value)}
            className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
          >
            <option value="">Todos los Municipios ({municipios.length})</option>
            {municipios.map((mun) => (
              <option key={mun} value={mun}>
                {mun}
              </option>
            ))}
          </select>
        </div>

        {/* Conjunto / Partición Select */}
        <div>
          <label className="text-xs font-medium text-slate-300 block mb-1.5">
            Partición de Datos
          </label>
          <select
            value={selectedConjunto}
            onChange={(e) => onConjuntoChange(e.target.value)}
            className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
          >
            <option value="">Todos los Conjuntos</option>
            <option value="ENTRENAMIENTO">Entrenamiento (Histórico)</option>
            <option value="PREDICCION">Predicción (Inferencia)</option>
          </select>
        </div>

        {/* Active Filter Scope Summary Card */}
        <div className="mt-6 p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400 font-medium">Parcelas coincidentes:</span>
            <span className="font-bold text-white">
              {filteredCount} <span className="text-slate-500 font-normal">/ {totalCount}</span>
            </span>
          </div>

          <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
            <div
              className="bg-emerald-500 h-1.5 rounded-full transition-all duration-300"
              style={{ width: `${(filteredCount / (totalCount || 1)) * 100}%` }}
            />
          </div>

          <p className="text-[11px] text-slate-400 flex items-center gap-1.5 pt-1">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
            <span>
              {hasFilters
                ? "Filtros aplicados activamente en el tablero."
                : "Sin filtros. Mostrando la totalidad de predios."}
            </span>
          </p>
        </div>
      </div>

      {/* Footer Actions */}
      <div className="p-4 border-t border-slate-800 bg-slate-900/40">
        <button
          onClick={onClose}
          className="w-full py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-xs transition"
        >
          Aplicar y Cerrar
        </button>
      </div>
    </aside>
  );
};
