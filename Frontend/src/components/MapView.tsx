import React, { useEffect, useRef } from "react";
import L from "leaflet";
import { Layers, Globe, Plus, Minus, Filter, Maximize2 } from "lucide-react";
import { ParcelaDetalle } from "../types";

interface MapViewProps {
  parcelasGeoJson: any | null;
  selectedParcela: ParcelaDetalle | null;
  onSelectParcela: (id: string) => void;
  showFilters: boolean;
  onToggleFilters: () => void;
  hasActiveFilters: boolean;
  onResetView: () => void;
  baseMapType: "satellite" | "streets";
  onToggleBaseMap: () => void;
  resetViewTrigger?: number;
}

const getFeatureStyle = (feature: any, selectedId: string | null | undefined): L.PathOptions => {
  const id = feature?.properties?.ID_POLIGONO;
  const isSelected = selectedId === id;
  const isTrain = feature?.properties?.CONJUNTO === "ENTRENAMIENTO";

  if (isSelected) {
    return {
      color: "#38bdf8",
      weight: 3.5,
      fillColor: "#0284c7",
      fillOpacity: 0.75,
    };
  }

  return {
    color: isTrain ? "#22c55e" : "#f59e0b",
    weight: 1.5,
    fillColor: isTrain ? "#16a34a" : "#d97706",
    fillOpacity: 0.45,
  };
};

export const MapView: React.FC<MapViewProps> = ({
  parcelasGeoJson,
  selectedParcela,
  onSelectParcela,
  showFilters,
  onToggleFilters,
  hasActiveFilters,
  onResetView,
  baseMapType,
  onToggleBaseMap,
  resetViewTrigger,
}) => {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const geoJsonLayerRef = useRef<L.GeoJSON | null>(null);
  const hasFittedBoundsRef = useRef<boolean>(false);

  // Keep a stable ref for onSelectParcela to avoid re-triggering effects
  const onSelectParcelaRef = useRef(onSelectParcela);
  useEffect(() => {
    onSelectParcelaRef.current = onSelectParcela;
  }, [onSelectParcela]);

  const satelliteLayerRef = useRef<L.TileLayer | null>(null);
  const streetsLayerRef = useRef<L.TileLayer | null>(null);

  // Initialize Map
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return;

    // Center on agricultural region
    const map = L.map(mapContainerRef.current, {
      center: [19.5, -98.2],
      zoom: 9,
      zoomControl: false,
    });

    satelliteLayerRef.current = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      {
        attribution: "Esri, Maxar, Earthstar Geographics",
        maxZoom: 18,
      }
    ).addTo(map);

    streetsLayerRef.current = L.tileLayer(
      "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      {
        attribution: "© OpenStreetMap contributors",
        maxZoom: 19,
      }
    );

    mapInstanceRef.current = map;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, []);

  // ResizeObserver to automatically invalidate size when sidebar or dossier opens/closes
  useEffect(() => {
    const container = mapContainerRef.current;
    if (!container) return;

    const observer = new ResizeObserver(() => {
      mapInstanceRef.current?.invalidateSize();
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
    };
  }, []);

  // Handle Base Map Toggle
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !satelliteLayerRef.current || !streetsLayerRef.current) return;

    if (baseMapType === "satellite") {
      map.removeLayer(streetsLayerRef.current);
      satelliteLayerRef.current.addTo(map);
    } else {
      map.removeLayer(satelliteLayerRef.current);
      streetsLayerRef.current.addTo(map);
    }
  }, [baseMapType]);

  // Render GeoJSON Polygons (strictly runs only when parcelasGeoJson data loads/changes)
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !parcelasGeoJson) return;

    // Remove previous layer if any
    if (geoJsonLayerRef.current) {
      map.removeLayer(geoJsonLayerRef.current);
    }

    const geoLayer = L.geoJSON(parcelasGeoJson, {
      style: (feature) => getFeatureStyle(feature, selectedParcela?.ID_POLIGONO),
      onEachFeature: (feature, layer) => {
        const p = feature.properties;
        const tooltipContent = `
          <div style="font-family: sans-serif; font-size: 11px; padding: 2px 4px;">
            <strong style="color: #0f172a;">${p.ID_POLIGONO}</strong><br/>
            <span>${p.Municipio}, ${p.Estado}</span><br/>
            <span>Área: ${Number(p.AREA_HA).toFixed(2)} ha</span><br/>
            <span style="font-weight: 600; color: ${
              p.CONJUNTO === "ENTRENAMIENTO" ? "#16a34a" : "#d97706"
            };">
              ${p.CONJUNTO}
            </span>
          </div>
        `;
        layer.bindTooltip(tooltipContent, {
          sticky: true,
          direction: "top",
          className: "custom-leaflet-tooltip",
        });

        layer.on({
          click: (e) => {
            L.DomEvent.stopPropagation(e);
            try {
              const target = e.originalEvent?.target as any;
              if (target && typeof target.blur === "function") {
                target.blur();
              }
            } catch {}
            if (p.ID_POLIGONO) {
              onSelectParcelaRef.current(p.ID_POLIGONO);
            }
          },
        });
      },
    }).addTo(map);

    geoJsonLayerRef.current = geoLayer;

    // Fit bounds ONLY the very first time data loads
    if (!hasFittedBoundsRef.current && geoLayer.getLayers().length > 0) {
      map.fitBounds(geoLayer.getBounds(), { padding: [20, 20] });
      hasFittedBoundsRef.current = true;
    }
  }, [parcelasGeoJson]);

  // Update styles smoothly when selectedParcela changes without re-rendering entire GeoJSON
  useEffect(() => {
    if (!geoJsonLayerRef.current) return;
    geoJsonLayerRef.current.setStyle((feature) =>
      getFeatureStyle(feature, selectedParcela?.ID_POLIGONO)
    );
  }, [selectedParcela?.ID_POLIGONO]);

  // Zoom / Pan to Selected Parcela Zone
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !selectedParcela?.geometry) return;

    map.invalidateSize();

    const center: [number, number] = [
      selectedParcela.lat_centroid,
      selectedParcela.lon_centroid,
    ];
    const currentZoom = map.getZoom();

    if (currentZoom >= 13 && currentZoom <= 15) {
      map.panTo(center, { animate: true, duration: 0.6 });
    } else {
      map.flyTo(center, 14, { animate: true, duration: 0.8 });
    }
  }, [selectedParcela]);

  // Reset view to all parcels when requested
  useEffect(() => {
    const map = mapInstanceRef.current;
    const layer = geoJsonLayerRef.current;
    if (!map || !layer || !resetViewTrigger) return;
    map.fitBounds(layer.getBounds(), { padding: [20, 20] });
  }, [resetViewTrigger]);

  return (
    <div className="relative flex-1 h-full w-full bg-slate-900">
      <div ref={mapContainerRef} className="h-full w-full z-0" />

      {/* Map Control Buttons (Top-Left): Filtros y Restablecer Vista */}
      <div className="absolute top-4 left-4 z-[400] flex items-center gap-2">
        <div className="bg-slate-900/90 backdrop-blur border border-slate-800 rounded-lg p-1 shadow-lg flex items-center gap-1">
          {/* Toggle Filter Panel */}
          <button
            onClick={onToggleFilters}
            className={`px-3 py-1.5 rounded-md flex items-center gap-1.5 text-xs transition ${
              showFilters
                ? "bg-emerald-600 text-white font-medium shadow-md shadow-emerald-950"
                : "text-slate-300 hover:text-white hover:bg-slate-800"
            }`}
            title={showFilters ? "Cerrar panel de filtros" : "Abrir panel de filtros generales"}
          >
            <Filter className="h-4 w-4 text-emerald-400" />
            <span className="font-medium">Filtros</span>
            {hasActiveFilters && (
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse ml-0.5" />
            )}
          </button>

          {/* Reset Extents Button */}
          <button
            onClick={onResetView}
            className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition"
            title="Restablecer vista a todas las parcelas"
          >
            <Maximize2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Map Control Buttons (Top-Right): Capas y Zoom */}
      <div className="absolute top-4 right-4 z-[400] flex flex-col gap-2">
        {/* Layer Toggle (Icon-only) */}
        <div className="bg-slate-900/90 backdrop-blur border border-slate-800 rounded-lg p-1 shadow-lg flex flex-col gap-1">
          <button
            onClick={() => onToggleBaseMap()}
            className={`p-2 rounded-md transition ${
              baseMapType === "satellite"
                ? "bg-emerald-600 text-white font-medium"
                : "text-slate-400 hover:text-white hover:bg-slate-800"
            }`}
            title="Capa Satelital de Alta Resolución"
          >
            <Globe className="h-4 w-4" />
          </button>
          <button
            onClick={() => onToggleBaseMap()}
            className={`p-2 rounded-md transition ${
              baseMapType === "streets"
                ? "bg-emerald-600 text-white font-medium"
                : "text-slate-400 hover:text-white hover:bg-slate-800"
            }`}
            title="Capa Cartográfica Vectorial"
          >
            <Layers className="h-4 w-4" />
          </button>
        </div>

        {/* Zoom Controls (Icon-only) */}
        <div className="bg-slate-900/90 backdrop-blur border border-slate-800 rounded-lg p-1 shadow-lg flex flex-col gap-1">
          <button
            onClick={() => mapInstanceRef.current?.zoomIn()}
            className="p-2 text-slate-300 hover:text-white hover:bg-slate-800 rounded transition"
            title="Acercar"
          >
            <Plus className="h-4 w-4" />
          </button>
          <button
            onClick={() => mapInstanceRef.current?.zoomOut()}
            className="p-2 text-slate-300 hover:text-white hover:bg-slate-800 rounded transition"
            title="Alejar"
          >
            <Minus className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Map Legend */}
      <div className="absolute bottom-4 left-4 z-[400] bg-slate-950/90 backdrop-blur border border-slate-800 rounded-lg p-3 text-xs shadow-xl flex items-center gap-4">
        <div className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-emerald-500 border border-emerald-400 inline-block" />
          <span className="text-slate-300">Entrenamiento (Rendimiento Real)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-amber-500 border border-amber-400 inline-block" />
          <span className="text-slate-300">Predicción (Inferencia Requerida)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-sky-500 border border-sky-400 inline-block" />
          <span className="text-slate-300">Seleccionada</span>
        </div>
      </div>
    </div>
  );
};

