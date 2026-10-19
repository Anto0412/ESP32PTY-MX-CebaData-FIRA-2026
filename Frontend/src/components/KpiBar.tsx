import React from "react";
import {
  HelpCircle,
  Layers,
  MapPin,
  TrendingUp,
} from "lucide-react";

import { Parcela } from "../types";


interface KpiBarProps {
  parcelas: Parcela[];
  totalCount: number;
}


export const KpiBar: React.FC<KpiBarProps> = ({
  parcelas,
  totalCount,
}) => {
  const visibleCount =
    parcelas.length;

  const totalArea = parcelas.reduce(
    (acc, parcela) =>
      acc + parcela.AREA_HA,
    0,
  );

  const trainCount =
    parcelas.filter(
      (parcela) =>
        parcela.CONJUNTO === "ENTRENAMIENTO",
    ).length;

  const predCount =
    parcelas.filter(
      (parcela) =>
        parcela.CONJUNTO === "PREDICCION",
    ).length;

  const trainWithTarget =
    parcelas.filter(
      (parcela) =>
        parcela.RENDIMIENTO_T_HA !== null,
    );

  const avgYield =
    trainWithTarget.length > 0
      ? trainWithTarget.reduce(
          (acc, parcela) =>
            acc +
            (
              parcela.RENDIMIENTO_T_HA ??
              0
            ),
          0,
        ) /
        trainWithTarget.length
      : null;

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3 p-4 bg-slate-950/80 border-b border-slate-800">
      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-3 flex items-center gap-3">
        <div className="p-2.5 rounded-lg bg-emerald-500/10 text-emerald-400">
          <Layers className="h-5 w-5" />
        </div>

        <div>
          <p className="text-xs font-medium text-slate-400">
            Parcelas visibles
          </p>

          <p className="text-lg font-bold text-white">
            {visibleCount}{" "}

            <span className="text-xs font-normal text-slate-500">
              / {totalCount}
            </span>
          </p>
        </div>
      </div>

      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-3 flex items-center gap-3">
        <div className="p-2.5 rounded-lg bg-blue-500/10 text-blue-400">
          <MapPin className="h-5 w-5" />
        </div>

        <div>
          <p className="text-xs font-medium text-slate-400">
            Superficie visible
          </p>

          <p className="text-lg font-bold text-white">
            {totalArea.toFixed(1)}{" "}

            <span className="text-xs font-normal text-slate-400">
              ha
            </span>
          </p>
        </div>
      </div>

      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-3 flex items-center gap-3">
        <div className="p-2.5 rounded-lg bg-purple-500/10 text-purple-400">
          <TrendingUp className="h-5 w-5" />
        </div>

        <div>
          <p className="text-xs font-medium text-slate-400">
            Rendimiento observado medio
          </p>

          <p className="text-lg font-bold text-white">
            {avgYield !== null
              ? avgYield.toFixed(2)
              : "—"}{" "}

            <span className="text-xs font-normal text-slate-400">
              t/ha
            </span>
          </p>
        </div>
      </div>

      <div className="bg-slate-900/90 border border-slate-800/80 rounded-xl p-3 flex items-center gap-3">
        <div className="p-2.5 rounded-lg bg-amber-500/10 text-amber-400">
          <HelpCircle className="h-5 w-5" />
        </div>

        <div>
          <p className="text-xs font-medium text-slate-400">
            Partición visible
          </p>

          <p className="text-sm font-semibold text-white">
            <span className="text-emerald-400">
              {trainCount} Entrenamiento
            </span>

            <span className="text-slate-600 mx-1">
              ·
            </span>

            <span className="text-amber-400">
              {predCount} A predecir
            </span>
          </p>
        </div>
      </div>
    </div>
  );
};
