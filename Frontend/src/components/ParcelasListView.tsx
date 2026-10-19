import React from "react";
import {
  Search,
  MapPin,
  Mountain,
  CloudRain,
  Activity,
  Map as MapIcon,
  FileText,
  RotateCcw,
} from "lucide-react";
import { Parcela } from "../types";

interface ParcelasListViewProps {
  parcelas: Parcela[];
  totalCount: number;
  selectedId: string | null;
  onSelectParcela: (id: string) => void;
  onViewOnMap: (id: string) => void;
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
}

export const ParcelasListView: React.FC<ParcelasListViewProps> = ({
  parcelas,
  totalCount,
  selectedId,
  onSelectParcela,
  onViewOnMap,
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
}) => {
  const totalArea = parcelas.reduce((acc, p) => acc + p.AREA_HA, 0);
  const trainCount = parcelas.filter((p) => p.CONJUNTO === "ENTRENAMIENTO").length;
  const predCount = parcelas.filter((p) => p.CONJUNTO === "PREDICCION").length;

  const hasFilters = Boolean(searchTerm || selectedEstado || selectedMunicipio || selectedConjunto);

  const resetFilters = () => {
    onSearchChange("");
    onEstadoChange("");
    onMunicipioChange("");
    onConjuntoChange("");
  };

  return (
    <div className="flex-1 flex flex-col h-full bg-slate-950 overflow-hidden">
      {/* Top Header & Overview Bar */}
      <div className="p-6 border-b border-slate-800 bg-slate-900/40 shrink-0">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
              Directorio de Parcelas
              <span className="text-xs px-2.5 py-0.5 rounded-full font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                {parcelas.length} visibles / {totalCount} total
              </span>
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Catálogo completo de predios con indicadores biofísicos, partición de datos y acceso al expediente técnico.
            </p>
          </div>

          {/* Quick Stats Badges */}
          <div className="flex items-center gap-3 text-xs">
            <div className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800">
              <span className="text-slate-400">Superficie visible: </span>
              <span className="font-bold text-white">{totalArea.toFixed(1)} ha</span>
            </div>
            <div className="px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
              <span className="font-medium">Entrenamiento: </span>
              <span className="font-bold">{trainCount}</span>
            </div>
            <div className="px-3 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400">
              <span className="font-medium">A Predecir: </span>
              <span className="font-bold">{predCount}</span>
            </div>
          </div>
        </div>

        {/* Filter Controls Bar */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 pt-2">
          {/* Search Input */}
          <div className="relative lg:col-span-2">
            <Search className="h-4 w-4 absolute left-3 top-2.5 text-slate-500" />
            <input
              type="text"
              placeholder="Buscar por ID de predio (ej. AGC_001)..."
              value={searchTerm}
              onChange={(e) => onSearchChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded-lg pl-9 pr-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-emerald-500 transition"
            />
          </div>

          {/* Estado */}
          <div>
            <select
              value={selectedEstado}
              onChange={(e) => onEstadoChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
            >
              <option value="">Todos los Estados</option>
              {estados.map((est) => (
                <option key={est} value={est}>
                  {est}
                </option>
              ))}
            </select>
          </div>

          {/* Municipio */}
          <div>
            <select
              value={selectedMunicipio}
              onChange={(e) => onMunicipioChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
            >
              <option value="">Todos los Municipios</option>
              {municipios.map((mun) => (
                <option key={mun} value={mun}>
                  {mun}
                </option>
              ))}
            </select>
          </div>

          {/* Conjunto + Reset */}
          <div className="flex items-center gap-2">
            <select
              value={selectedConjunto}
              onChange={(e) => onConjuntoChange(e.target.value)}
              className="flex-1 bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
            >
              <option value="">Todos los Conjuntos</option>
              <option value="ENTRENAMIENTO">Entrenamiento</option>
              <option value="PREDICCION">Predicción</option>
            </select>

            {hasFilters && (
              <button
                onClick={resetFilters}
                className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 hover:text-rose-400 transition"
                title="Limpiar filtros"
              >
                <RotateCcw className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Main Table / Directory View */}
      <div className="flex-1 overflow-auto">
        {parcelas.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-64 text-slate-500 text-xs">
            <p className="font-semibold text-slate-400 mb-1">No se encontraron parcelas</p>
            <p>Intente modificar los filtros o el término de búsqueda.</p>
          </div>
        ) : (
          <table className="w-full text-left text-xs border-collapse">
            <thead className="sticky top-0 bg-slate-900 border-b border-slate-800 text-slate-400 font-semibold z-10">
              <tr>
                <th className="py-3 px-4">ID Predio</th>
                <th className="py-3 px-4">Ubicación</th>
                <th className="py-3 px-4">Superficie</th>
                <th className="py-3 px-4">Partición</th>
                <th className="py-3 px-4">Rendimiento (t/ha)</th>
                <th className="py-3 px-4">Topografía</th>
                <th className="py-3 px-4">Lluvia Ciclo</th>
                <th className="py-3 px-4">NDVI AUC</th>
                <th className="py-3 px-4 text-right">Acciones</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {parcelas.map((p) => {
                const isSelected = selectedId === p.ID_POLIGONO;
                const isTrain = p.CONJUNTO === "ENTRENAMIENTO";

                return (
                  <tr
                    key={p.ID_POLIGONO}
                    onClick={() => onSelectParcela(p.ID_POLIGONO)}
                    className={`cursor-pointer transition group ${
                      isSelected
                        ? "bg-emerald-500/10 border-l-4 border-emerald-500"
                        : "hover:bg-slate-900/60 border-l-4 border-transparent"
                    }`}
                  >
                    {/* ID */}
                    <td className="py-3.5 px-4 font-mono font-bold text-white group-hover:text-emerald-400 transition">
                      {p.ID_POLIGONO}
                    </td>

                    {/* Ubicación */}
                    <td className="py-3.5 px-4 text-slate-300">
                      <div className="flex items-center gap-1.5">
                        <MapPin className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                        <span>
                          {p.Municipio}, <span className="text-slate-400">{p.Estado}</span>
                        </span>
                      </div>
                    </td>

                    {/* Superficie */}
                    <td className="py-3.5 px-4 font-medium text-slate-200">
                      {p.AREA_HA.toFixed(2)} ha
                    </td>

                    {/* Partición */}
                    <td className="py-3.5 px-4">
                      <span
                        className={`text-[11px] px-2 py-0.5 rounded font-medium inline-block ${
                          isTrain
                            ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                            : "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                        }`}
                      >
                        {isTrain ? "Entrenamiento" : "Predicción"}
                      </span>
                    </td>

                    {/* Rendimiento */}
                    <td className="py-3.5 px-4">
                      {p.RENDIMIENTO_T_HA !== null ? (
                        <span className="font-semibold text-emerald-400">
                          {p.RENDIMIENTO_T_HA.toFixed(2)} t/ha
                        </span>
                      ) : (
                        <span className="text-amber-400/90 text-[11px] font-medium">
                          ⚡ Requiere Inferencia
                        </span>
                      )}
                    </td>

                    {/* Topografía */}
                    <td className="py-3.5 px-4 text-slate-400">
                      <div className="flex items-center gap-1 text-[11px]">
                        <Mountain className="h-3 w-3 text-slate-500" />
                        <span>{p.Elevacion_msnm.toFixed(0)}m</span> ·{" "}
                        <span>{p.Pendiente_grados.toFixed(1)}°</span>
                      </div>
                    </td>

                    {/* Lluvia */}
                    <td className="py-3.5 px-4 text-slate-400">
                      <div className="flex items-center gap-1 text-[11px]">
                        <CloudRain className="h-3 w-3 text-blue-400" />
                        <span>{p.CHIRPS_lluvia_total_ciclo.toFixed(1)} mm</span>
                      </div>
                    </td>

                    {/* NDVI AUC */}
                    <td className="py-3.5 px-4 text-slate-400">
                      <div className="flex items-center gap-1 text-[11px]">
                        <Activity className="h-3 w-3 text-emerald-500" />
                        <span className="text-slate-300 font-medium">
                          {p.NDVI_AUC_total.toFixed(2)}
                        </span>
                      </div>
                    </td>

                    {/* Acciones */}
                    <td className="py-3.5 px-4 text-right">
                      <div className="flex items-center justify-end gap-2" onClick={(e) => e.stopPropagation()}>
                        <button
                          onClick={() => onSelectParcela(p.ID_POLIGONO)}
                          className="p-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:border-slate-700 transition"
                          title="Abrir Ficha Técnica y Expediente"
                        >
                          <FileText className="h-3.5 w-3.5 text-emerald-400" />
                        </button>
                        <button
                          onClick={() => onViewOnMap(p.ID_POLIGONO)}
                          className="px-2.5 py-1.5 rounded-lg bg-emerald-600/20 border border-emerald-500/30 text-emerald-300 hover:bg-emerald-600 hover:text-white transition flex items-center gap-1 text-[11px] font-medium"
                          title="Localizar y centrar en el mapa"
                        >
                          <MapIcon className="h-3 w-3" />
                          <span>Ver en Mapa</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};

