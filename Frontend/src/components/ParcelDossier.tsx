import React, { useEffect, useState } from "react";
import {
  X,
  Zap,
  TrendingUp,
  TrendingDown,
  CloudRain,
  Sun,
  Mountain,
  AlertCircle,
  CheckCircle2,
  Info,
  MapPin,
  ArrowUpRight,
  ArrowDownRight,
} from "lucide-react";

import {
  FactorContribution,
  ParcelaDetalle,
  PredictionResult,
} from "../types";

import { fetchPrediccion } from "../services/api";


interface ParcelDossierProps {
  parcela: ParcelaDetalle | null;
  onClose: () => void;
}


function humanizeFeature(value: string): string {
  return value.replace(/_/g, " ");
}


function humanizeCategory(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(
      /\bIndice\b/i,
      "Índice",
    )
    .replace(
      /\bTopografia\b/i,
      "Topografía",
    );
}


function contributionText(value: number): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(4)} t/ha`;
}


const ContributionList: React.FC<{
  title: string;
  items: FactorContribution[];
  positive: boolean;
}> = ({
  title,
  items,
  positive,
}) => {
  if (!items.length) return null;

  return (
    <div className="space-y-2">
      <div
        className={`flex items-center gap-1.5 text-[11px] font-semibold ${
          positive
            ? "text-emerald-400"
            : "text-rose-400"
        }`}
      >
        {positive ? (
          <TrendingUp className="h-3.5 w-3.5" />
        ) : (
          <TrendingDown className="h-3.5 w-3.5" />
        )}

        {title}
      </div>

      <div className="space-y-1.5">
        {items.map((item, index) => (
          <div
            key={`${item.feature}-${index}`}
            className="rounded-lg border border-slate-800 bg-slate-950/60 px-2.5 py-2"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p
                  className="text-[11px] font-medium text-slate-200 truncate"
                  title={item.feature}
                >
                  {humanizeFeature(item.feature)}
                </p>

                <p className="text-[10px] text-slate-500 mt-0.5">
                  {humanizeCategory(item.categoria)}
                </p>
              </div>

              <span
                className={`font-mono text-[10px] font-semibold whitespace-nowrap ${
                  positive
                    ? "text-emerald-400"
                    : "text-rose-400"
                }`}
              >
                {contributionText(
                  item.contribucion_t_ha,
                )}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};


export const ParcelDossier: React.FC<
  ParcelDossierProps
> = ({
  parcela,
  onClose,
}) => {
  const [
    prediction,
    setPrediction,
  ] = useState<PredictionResult | null>(
    null,
  );

  const [
    predicting,
    setPredicting,
  ] = useState(false);

  const [
    predictionError,
    setPredictionError,
  ] = useState<string | null>(null);


  useEffect(() => {
    setPrediction(null);
    setPredictionError(null);
    setPredicting(false);
  }, [parcela?.ID_POLIGONO]);


  if (!parcela) return null;


  const isTrain =
    parcela.CONJUNTO === "ENTRENAMIENTO";


  const handlePredict = async () => {
    setPredicting(true);
    setPredictionError(null);

    try {
      const result = await fetchPrediccion(
        parcela.ID_POLIGONO,
      );

      setPrediction(result);
    } catch (error: any) {
      setPredictionError(
        error?.message ||
          "No fue posible ejecutar la predicción.",
      );
    } finally {
      setPredicting(false);
    }
  };


  const principalContribution =
    prediction?.contribucion_principal_t_ha;


  return (
    <div className="w-80 md:w-[420px] max-w-[92vw] bg-slate-950 border-l border-slate-800 flex flex-col h-full z-10 shadow-2xl">

      {/* HEADER */}
      <div className="p-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/50">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-bold text-white">
              {parcela.ID_POLIGONO}
            </h2>

            <span
              className={`text-[10px] px-2 py-0.5 rounded-full font-semibold border ${
                isTrain
                  ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20"
                  : "bg-amber-500/10 text-amber-400 border-amber-500/20"
              }`}
            >
              {parcela.CONJUNTO}
            </span>
          </div>

          <p className="text-xs text-slate-400 mt-0.5 flex items-center gap-1">
            <MapPin className="h-3 w-3" />
            {parcela.Municipio}, {parcela.Estado}
          </p>
        </div>

        <button
          onClick={onClose}
          className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          title="Cerrar expediente"
        >
          <X className="h-4 w-4" />
        </button>
      </div>


      <div className="flex-1 overflow-y-auto p-4 space-y-4">

        {/* RENDIMIENTO */}
        {isTrain ? (
          <div className="p-4 rounded-xl bg-emerald-950/30 border border-emerald-800/40">

            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-emerald-400 flex items-center gap-1.5">
                <CheckCircle2 className="h-4 w-4" />
                Rendimiento observado
              </span>

              <span className="text-[10px] text-slate-500">
                Dato de entrenamiento
              </span>
            </div>

            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-3xl font-extrabold text-white">
                {parcela.RENDIMIENTO_T_HA?.toFixed(
                  4,
                )}
              </span>

              <span className="text-sm font-semibold text-emerald-400">
                t/ha
              </span>
            </div>

            <p className="text-[11px] text-slate-400 mt-1">
              Superficie{" "}
              <strong className="text-slate-200">
                {parcela.AREA_HA.toFixed(2)} ha
              </strong>
              {" · "}
              Producción observada aproximada{" "}
              <strong className="text-slate-200">
                {(
                  (parcela.RENDIMIENTO_T_HA || 0) *
                  parcela.AREA_HA
                ).toFixed(2)}{" "}
                t
              </strong>
            </p>
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800">

            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                <TrendingUp className="h-4 w-4 text-emerald-400" />
                Predicción de rendimiento
              </span>

              <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                Modelo final v2
              </span>
            </div>


            {prediction ? (
              <div className="space-y-3">

                {/* PREDICCION PRINCIPAL */}
                <div className="p-3 rounded-lg bg-emerald-950/40 border border-emerald-800/50">
                  <p className="text-[11px] text-emerald-400 font-medium">
                    Rendimiento estimado
                  </p>

                  <div className="flex items-baseline gap-2 mt-1">
                    <span className="text-3xl font-extrabold text-white">
                      {prediction.rendimiento_estimado_t_ha.toFixed(
                        4,
                      )}
                    </span>

                    <span className="text-sm font-semibold text-emerald-400">
                      {prediction.unidad}
                    </span>
                  </div>

                  <p className="text-[11px] text-slate-300 mt-1">
                    Producción estimada{" "}
                    <strong className="text-white">
                      {(
                        prediction.rendimiento_estimado_t_ha *
                        parcela.AREA_HA
                      ).toFixed(2)}{" "}
                      t
                    </strong>
                  </p>
                </div>


                {/* INCERTIDUMBRE */}
                {prediction.lim_inf_90 !== null &&
                  prediction.lim_sup_90 !== null && (
                    <div className="p-3 rounded-lg bg-sky-950/20 border border-sky-900/40">

                      <div className="flex items-center gap-1.5">
                        <Info className="h-3.5 w-3.5 text-sky-400" />

                        <p className="text-[11px] font-semibold text-sky-300">
                          Intervalo interno 90%
                        </p>
                      </div>

                      <p className="text-sm font-bold text-white mt-1">
                        {prediction.lim_inf_90.toFixed(
                          4,
                        )}{" "}
                        —{" "}
                        {prediction.lim_sup_90.toFixed(
                          4,
                        )}{" "}
                        t/ha
                      </p>

                      <p className="text-[10px] leading-relaxed text-slate-500 mt-1.5">
                        Estimación de incertidumbre calibrada
                        mediante residuos de validación cruzada.
                      </p>
                    </div>
                  )}


                {/* FACTOR AGRONOMICO */}
                {prediction.factor_agronomico_principal && (
                  <div className="p-3 rounded-lg bg-amber-950/20 border border-amber-900/40">

                    <div className="flex items-center justify-between gap-2">
                      <p className="text-[11px] font-semibold text-amber-300">
                        Principal contribución agronómica
                      </p>

                      {prediction.categoria_agronomica_principal && (
                        <span className="text-[9px] px-2 py-0.5 rounded-full bg-slate-950 border border-slate-800 text-slate-400">
                          {humanizeCategory(
                            prediction.categoria_agronomica_principal,
                          )}
                        </span>
                      )}
                    </div>

                    <p className="text-xs font-semibold text-white mt-1.5">
                      {humanizeFeature(
                        prediction.factor_agronomico_principal,
                      )}
                    </p>

                    <div className="mt-2 flex items-center justify-between text-[10px]">

                      {prediction.valor_factor_principal !==
                        null && (
                        <span className="text-slate-400">
                          Valor:{" "}
                          <strong className="text-slate-200 font-mono">
                            {prediction.valor_factor_principal.toFixed(
                              4,
                            )}
                          </strong>
                        </span>
                      )}

                      {principalContribution !==
                        null &&
                        principalContribution !==
                          undefined && (
                          <span
                            className={`font-mono font-semibold flex items-center gap-0.5 ${
                              principalContribution >= 0
                                ? "text-emerald-400"
                                : "text-rose-400"
                            }`}
                          >
                            {principalContribution >= 0 ? (
                              <ArrowUpRight className="h-3 w-3" />
                            ) : (
                              <ArrowDownRight className="h-3 w-3" />
                            )}

                            {contributionText(
                              principalContribution,
                            )}
                          </span>
                        )}
                    </div>
                  </div>
                )}


                {/* CONTEXTO TERRITORIAL */}
                {prediction.contexto_territorial_shap_t_ha !==
                  null && (
                  <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-slate-300 flex items-center gap-1.5">
                        <MapPin className="h-3.5 w-3.5 text-blue-400" />
                        Contexto territorial del modelo
                      </span>

                      <span className="font-mono text-[10px] text-blue-300">
                        {contributionText(
                          prediction.contexto_territorial_shap_t_ha,
                        )}
                      </span>
                    </div>

                    <p className="text-[10px] text-slate-500 leading-relaxed mt-1.5">
                      Se muestra separado de las variables
                      agronómicas. Representa atribución del
                      modelo asociada al contexto geográfico,
                      no una relación causal.
                    </p>
                  </div>
                )}


                {/* CONTRIBUCIONES LOCALES */}
                {(prediction.factores_positivos.length >
                  0 ||
                  prediction.factores_negativos.length >
                    0) && (
                  <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800 space-y-3">

                    <div>
                      <p className="text-[11px] font-semibold text-slate-200">
                        Explicación local del modelo
                      </p>

                      <p className="text-[10px] text-slate-500 mt-0.5">
                        Variables que desplazaron la
                        estimación de esta parcela.
                      </p>
                    </div>

                    <ContributionList
                      title="Aportes positivos"
                      items={
                        prediction.factores_positivos
                      }
                      positive
                    />

                    <ContributionList
                      title="Aportes negativos"
                      items={
                        prediction.factores_negativos
                      }
                      positive={false}
                    />
                  </div>
                )}


                {/* DISCLAIMER */}
                <div className="flex items-start gap-2 p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                  <Info className="h-3.5 w-3.5 text-slate-500 shrink-0 mt-0.5" />

                  <p className="text-[10px] leading-relaxed text-slate-500">
                    {prediction.interpretacion}
                  </p>
                </div>


                <button
                  onClick={handlePredict}
                  disabled={predicting}
                  className="w-full py-2 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium transition flex items-center justify-center gap-1.5 disabled:opacity-60"
                >
                  <Zap
                    className={`h-3.5 w-3.5 ${
                      predicting
                        ? "animate-pulse"
                        : ""
                    }`}
                  />

                  {predicting
                    ? "Actualizando..."
                    : "Recalcular predicción"}
                </button>
              </div>
            ) : (
              <div>
                <p className="text-xs text-slate-400 mb-3 leading-relaxed">
                  Parcela de evaluación sin rendimiento
                  observado. Ejecute el modelo para obtener
                  una estimación puntual, incertidumbre y
                  explicación local.
                </p>

                {predictionError && (
                  <div className="p-2.5 mb-3 rounded-lg bg-rose-950/40 border border-rose-800/60 text-xs text-rose-300 flex items-start gap-2">
                    <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-rose-400" />

                    <div>
                      <p className="font-semibold">
                        Inferencia no disponible
                      </p>

                      <p className="text-[11px] text-rose-200/80 mt-0.5">
                        {predictionError}
                      </p>
                    </div>
                  </div>
                )}

                <button
                  onClick={handlePredict}
                  disabled={predicting}
                  className="w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-emerald-600 to-green-500 hover:from-emerald-500 hover:to-green-400 text-white font-semibold text-xs transition shadow-lg shadow-emerald-950/40 flex items-center justify-center gap-2 disabled:opacity-60"
                >
                  <Zap
                    className={`h-4 w-4 ${
                      predicting
                        ? "animate-pulse"
                        : ""
                    }`}
                  />

                  {predicting
                    ? "Ejecutando modelo..."
                    : "Calcular rendimiento"}
                </button>
              </div>
            )}
          </div>
        )}


        {/* TOPOGRAFIA */}
        <div className="p-3.5 rounded-xl bg-slate-900 border border-slate-800 space-y-2.5">
          <p className="font-bold text-slate-200 flex items-center gap-1.5 uppercase tracking-wider text-[11px]">
            <Mountain className="h-3.5 w-3.5 text-emerald-400" />
            Topografía
          </p>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                Elevación media
              </span>

              <span className="text-sm font-semibold text-white">
                {parcela.Elevacion_msnm.toFixed(
                  0,
                )}{" "}
                m s. n. m.
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                Pendiente media
              </span>

              <span className="text-sm font-semibold text-white">
                {parcela.Pendiente_grados.toFixed(
                  1,
                )}
                °
              </span>
            </div>
          </div>
        </div>


        {/* CLIMA */}
        <div className="p-3.5 rounded-xl bg-slate-900 border border-slate-800 space-y-2.5">
          <p className="font-bold text-slate-200 flex items-center gap-1.5 uppercase tracking-wider text-[11px]">
            <CloudRain className="h-3.5 w-3.5 text-blue-400" />
            Clima y precipitación
          </p>

          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                Lluvia ciclo
              </span>

              <span className="text-sm font-semibold text-blue-300">
                {parcela.CHIRPS_lluvia_total_ciclo.toFixed(
                  1,
                )}{" "}
                mm
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                Lluvia llenado
              </span>

              <span className="text-sm font-semibold text-blue-300">
                {parcela.CHIRPS_lluvia_llenado.toFixed(
                  1,
                )}{" "}
                mm
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                GDD acumulados
              </span>

              <span className="text-sm font-semibold text-amber-300">
                {parcela.GDD_acumulados_ciclo.toFixed(
                  0,
                )}{" "}
                °C-día
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[11px] text-slate-400 block">
                Tmax media
              </span>

              <span className="text-sm font-semibold text-amber-300">
                {parcela.Tmax_media_ciclo.toFixed(
                  1,
                )}{" "}
                °C
              </span>
            </div>
          </div>
        </div>


        {/* SATELITE */}
        <div className="p-3.5 rounded-xl bg-slate-900 border border-slate-800 space-y-2.5">
          <p className="font-bold text-slate-200 flex items-center gap-1.5 uppercase tracking-wider text-[11px]">
            <Sun className="h-3.5 w-3.5 text-yellow-400" />
            Índices satelitales
          </p>

          <div className="grid grid-cols-3 gap-2 text-xs text-center">

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                NDVI AUC
              </span>

              <span className="text-xs font-bold text-emerald-400">
                {parcela.NDVI_AUC_total.toFixed(2)}
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                LAI máximo
              </span>

              <span className="text-xs font-bold text-emerald-400">
                {parcela.LAI_max_pico.toFixed(2)}
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                NDWI mín.
              </span>

              <span className="text-xs font-bold text-sky-400">
                {parcela.NDWI_min_agosto.toFixed(
                  2,
                )}
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                NDDI ciclo
              </span>

              <span className="text-xs font-bold text-amber-400">
                {parcela.NDDI_medio_ciclo.toFixed(
                  2,
                )}
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                FAPAR pico
              </span>

              <span className="text-xs font-bold text-emerald-400">
                {parcela.FAPAR_max_pico.toFixed(
                  2,
                )}
              </span>
            </div>

            <div className="p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
              <span className="text-[10px] text-slate-400 block">
                SAVI pre-siembra
              </span>

              <span className="text-xs font-bold text-yellow-300">
                {parcela.SAVI_presiembra.toFixed(
                  2,
                )}
              </span>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
};
