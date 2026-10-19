import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Globe,
  RefreshCw,
  Sprout,
  WifiOff,
} from "lucide-react";

import { getApiBaseUrl } from "../services/api";
import { HealthStatus } from "../types";


interface HeaderProps {
  loading: boolean;
  onRefresh: () => void;
  health: HealthStatus | null;
  connectionError: boolean;
}


export const Header: React.FC<HeaderProps> = ({
  loading,
  onRefresh,
  health,
  connectionError,
}) => {
  const apiUrl = getApiBaseUrl();
  const displayHost =
    apiUrl.replace(/^https?:\/\//, "");

  const operational =
    health?.listo_para_operar === true;

  const degraded =
    health !== null &&
    !operational;

  const offline =
    connectionError &&
    health === null;

  const checking =
    loading &&
    health === null &&
    !offline;

  let label = "Estado desconocido";
  let StatusIcon = AlertTriangle;

  let badgeClass =
    "border-amber-500/30 bg-amber-500/10 text-amber-300";

  if (operational) {
    label = "Sistema operativo";
    StatusIcon = CheckCircle2;

    badgeClass =
      "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
  } else if (offline) {
    label = "API sin conexión";
    StatusIcon = WifiOff;

    badgeClass =
      "border-rose-500/30 bg-rose-500/10 text-rose-300";
  } else if (checking) {
    label = "Verificando";
    StatusIcon = RefreshCw;

    badgeClass =
      "border-sky-500/30 bg-sky-500/10 text-sky-300";
  } else if (degraded) {
    label = "Servicio degradado";
    StatusIcon = AlertTriangle;
  }

  const statusDetail = health
    ? [
        `Datos: ${health.datos_disponibles ? "OK" : "NO"}`,
        `Modelo: ${health.modelo_listo ? "OK" : "NO"}`,
        `Integridad: ${health.integridad_modelo ? "OK" : "NO"}`,
      ].join(" · ")
    : "Estado operativo no disponible";

  return (
    <header className="bg-slate-950 border-b border-slate-800 px-6 py-3 flex items-center justify-between z-20 shadow-md">
      <div className="flex items-center gap-3">
        <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-emerald-600 to-green-400 flex items-center justify-center text-white shadow-lg shadow-emerald-900/30">
          <Sprout className="h-6 w-6" />
        </div>

        <div>
          <h1 className="text-lg font-bold tracking-tight text-white">
            CebaData
          </h1>

          <p className="text-[10px] text-slate-500">
            Predicción geoespacial de rendimiento
          </p>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <div
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs ${badgeClass}`}
          title={statusDetail}
        >
          <StatusIcon
            className={`h-3.5 w-3.5 ${
              checking
                ? "animate-spin"
                : ""
            }`}
          />

          <span className="font-semibold">
            {label}
          </span>
        </div>

        <div
          className="hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs"
          title={`URL de conexión Backend: ${apiUrl}`}
        >
          <Globe className="h-3.5 w-3.5 text-blue-400" />

          <span className="text-slate-400">
            API
          </span>

          <span className="font-mono text-blue-300 font-semibold">
            {displayHost}
          </span>
        </div>

        <button
          onClick={onRefresh}
          disabled={loading}
          className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 hover:text-white hover:border-slate-700 transition disabled:opacity-50"
          title="Actualizar estado y datos"
        >
          <RefreshCw
            className={`h-4 w-4 ${
              loading
                ? "animate-spin"
                : ""
            }`}
          />
        </button>
      </div>
    </header>
  );
};
