import React, { useEffect, useState, useMemo, useCallback } from "react";
import { Header } from "./components/Header";
import { KpiBar } from "./components/KpiBar";
import { GlobalSidebar, NavTab } from "./components/GlobalSidebar";
import { Sidebar } from "./components/Sidebar";
import { MapView } from "./components/MapView";
import { ParcelasListView } from "./components/ParcelasListView";
import { ParcelDossier } from "./components/ParcelDossier";
import { HealthStatus, Parcela, ParcelaDetalle } from "./types";
import {
  fetchParcelas,
  fetchParcelaDetalle,
  fetchParcelasGeoJson,
  fetchHealth,
  getApiBaseUrl,
} from "./services/api";

export const App: React.FC = () => {
  const [parcelas, setParcelas] = useState<Parcela[]>([]);
  const [geoJsonData, setGeoJsonData] = useState<any | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);

  // Global Navigation Route
  const [activeTab, setActiveTab] = useState<NavTab>("dashboard");

  // General Filters State
  const [showFilters, setShowFilters] = useState<boolean>(false);
  const [searchTerm, setSearchTerm] = useState<string>("");
  const [selectedEstado, setSelectedEstado] = useState<string>("");
  const [selectedMunicipio, setSelectedMunicipio] = useState<string>("");
  const [selectedConjunto, setSelectedConjunto] = useState<string>("");

  // Map Controls State
  const [baseMapType, setBaseMapType] = useState<"satellite" | "streets">("satellite");
  const [resetViewTrigger, setResetViewTrigger] = useState<number>(0);

  // Selected Parcel State
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedParcela, setSelectedParcela] = useState<ParcelaDetalle | null>(null);

  const loadInitialData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [pList, geoJson, healthStatus] = await Promise.all([
        fetchParcelas(),
        fetchParcelasGeoJson().catch(() => null),
        fetchHealth().catch(() => null),
      ]);

      setParcelas(pList);
      setHealth(healthStatus);

      if (geoJson) {
        setGeoJsonData(geoJson);
      }
    } catch (err: any) {
      setHealth(null);

      const currentUrl = getApiBaseUrl();
      console.error("Error al cargar datos desde", currentUrl, err);
      setError(
        `No se pudo conectar con el Backend de CebaData. Asegúrese de que el servidor esté activo en ${currentUrl}.`
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInitialData();
  }, []);

  // Fetch detailed parcel when selected
  useEffect(() => {
    if (!selectedId) {
      setSelectedParcela(null);
      return;
    }

    let isMounted = true;
    fetchParcelaDetalle(selectedId)
      .then((detail) => {
        if (isMounted) setSelectedParcela(detail);
      })
      .catch((err) => {
        console.error("Error al obtener detalle de parcela:", err);
      });

    return () => {
      isMounted = false;
    };
  }, [selectedId]);

  // Unique options for filters
  const estados = useMemo(() => {
    return Array.from(new Set(parcelas.map((p) => p.Estado))).sort();
  }, [parcelas]);

  const municipios = useMemo(() => {
    const list = selectedEstado
      ? parcelas.filter((p) => p.Estado === selectedEstado)
      : parcelas;
    return Array.from(new Set(list.map((p) => p.Municipio))).sort();
  }, [parcelas, selectedEstado]);

  // Filter parcels locally
  const filteredParcelas = useMemo(() => {
    return parcelas.filter((p) => {
      if (searchTerm && !p.ID_POLIGONO.toLowerCase().includes(searchTerm.toLowerCase())) {
        return false;
      }
      if (selectedEstado && p.Estado !== selectedEstado) {
        return false;
      }
      if (selectedMunicipio && p.Municipio !== selectedMunicipio) {
        return false;
      }
      if (selectedConjunto && p.CONJUNTO !== selectedConjunto) {
        return false;
      }
      return true;
    });
  }, [parcelas, searchTerm, selectedEstado, selectedMunicipio, selectedConjunto]);

  const hasActiveFilters = Boolean(
    searchTerm || selectedEstado || selectedMunicipio || selectedConjunto
  );

  const filteredIds = useMemo(
    () =>
      new Set(
        filteredParcelas.map(
          (parcela) => parcela.ID_POLIGONO,
        ),
      ),
    [filteredParcelas],
  );

  const filteredGeoJson = useMemo(() => {
    if (
      !geoJsonData ||
      !Array.isArray(geoJsonData.features)
    ) {
      return geoJsonData;
    }

    return {
      ...geoJsonData,
      features: geoJsonData.features.filter(
        (feature: any) =>
          filteredIds.has(
            feature?.properties?.ID_POLIGONO,
          ),
      ),
    };
  }, [geoJsonData, filteredIds]);

  useEffect(() => {
    if (
      selectedId &&
      !filteredIds.has(selectedId)
    ) {
      setSelectedId(null);
    }
  }, [selectedId, filteredIds]);

  // Stable callbacks
  const handleToggleFilters = useCallback(() => {
    setShowFilters((prev) => !prev);
  }, []);

  const handleCloseFilters = useCallback(() => {
    setShowFilters(false);
  }, []);

  const handleSelectParcela = useCallback((id: string) => {
    setSelectedId(id);
  }, []);

  const handleViewOnMap = useCallback((id: string) => {
    setSelectedId(id);
    setActiveTab("dashboard");
  }, []);

  const handleToggleBaseMap = useCallback(() => {
    setBaseMapType((prev) => (prev === "satellite" ? "streets" : "satellite"));
  }, []);

  const handleResetView = useCallback(() => {
    setSelectedId(null);
    setResetViewTrigger((prev) => prev + 1);
  }, []);

  return (
    <div className="flex flex-col h-screen w-screen bg-slate-950 text-slate-100 overflow-hidden font-sans">
      {/* Top Navbar */}
      <Header
        loading={loading}
        onRefresh={loadInitialData}
        health={health}
        connectionError={Boolean(error)}
      />

      {/* Error Notification Banner if disconnected */}
      {error && (
        <div className="bg-rose-950/80 border-b border-rose-800 text-rose-200 px-6 py-2.5 text-xs flex items-center justify-between">
          <span>{error}</span>
          <button
            onClick={loadInitialData}
            className="underline font-semibold hover:text-white ml-4"
          >
            Reintentar conexión
          </button>
        </div>
      )}

      {/* Main App Layout: Global Sidebar on the left + Route Content */}
      <div className="flex flex-1 overflow-hidden relative">
        {/* Global Sidebar (occupies full height up to the navbar) */}
        <GlobalSidebar
          activeTab={activeTab}
          onTabChange={setActiveTab}
        />

        {/* Dynamic Route Content */}
        {activeTab === "dashboard" ? (
          <div className="flex flex-col flex-1 overflow-hidden relative">
            {/* Main KPI Ribbon */}
            <KpiBar
              parcelas={filteredParcelas}
              totalCount={parcelas.length}
            />

            {/* Workspace: Map + General Filter Panel + Dossier */}
            <div className="flex flex-1 overflow-hidden relative">
              {/* General Filters Panel (when toggled via map button) */}
              {showFilters && (
                <Sidebar
                  totalCount={parcelas.length}
                  filteredCount={filteredParcelas.length}
                  searchTerm={searchTerm}
                  onSearchChange={setSearchTerm}
                  selectedEstado={selectedEstado}
                  onEstadoChange={setSelectedEstado}
                  selectedMunicipio={selectedMunicipio}
                  onMunicipioChange={setSelectedMunicipio}
                  selectedConjunto={selectedConjunto}
                  onConjuntoChange={setSelectedConjunto}
                  estados={estados}
                  municipios={municipios}
                  onClose={handleCloseFilters}
                />
              )}

              {/* Interactive Geo Map */}
              <MapView
                parcelasGeoJson={filteredGeoJson}
                selectedParcela={selectedParcela}
                onSelectParcela={handleSelectParcela}
                showFilters={showFilters}
                onToggleFilters={handleToggleFilters}
                hasActiveFilters={hasActiveFilters}
                onResetView={handleResetView}
                baseMapType={baseMapType}
                onToggleBaseMap={handleToggleBaseMap}
                resetViewTrigger={resetViewTrigger}
              />

              {/* Right Dossier Panel */}
              {selectedParcela && (
                <ParcelDossier
                  parcela={selectedParcela}
                  onClose={() => setSelectedId(null)}
                />
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-1 overflow-hidden relative">
            {/* Full Parcelas Directory List View */}
            <ParcelasListView
              parcelas={filteredParcelas}
              totalCount={parcelas.length}
              selectedId={selectedId}
              onSelectParcela={handleSelectParcela}
              onViewOnMap={handleViewOnMap}
              searchTerm={searchTerm}
              onSearchChange={setSearchTerm}
              selectedEstado={selectedEstado}
              onEstadoChange={setSelectedEstado}
              selectedMunicipio={selectedMunicipio}
              onMunicipioChange={setSelectedMunicipio}
              selectedConjunto={selectedConjunto}
              onConjuntoChange={setSelectedConjunto}
              estados={estados}
              municipios={municipios}
            />

            {/* Right Dossier Panel in List View */}
            {selectedParcela && (
              <ParcelDossier
                parcela={selectedParcela}
                onClose={() => setSelectedId(null)}
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
};
