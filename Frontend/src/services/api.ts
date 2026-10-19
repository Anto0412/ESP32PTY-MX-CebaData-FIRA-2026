import {
  HealthStatus,
  ModelStatus,
  Parcela,
  ParcelaDetalle,
  PredictionResult,
} from "../types";


function normalizeUrl(value: string): string {
  return value.trim().replace(/\/+$/, "");
}


export function getApiBaseUrl(): string {

  // 1. Override manual opcional.
  const envUrl =
    (import.meta as any).env?.VITE_API_URL;

  if (
    typeof envUrl === "string" &&
    envUrl.trim() !== ""
  ) {
    return normalizeUrl(envUrl);
  }


  // 2. Navegador abierto desde otra máquina de la LAN.
  if (
    typeof window !== "undefined" &&
    window.location?.hostname
  ) {
    const hostname =
      window.location.hostname;

    if (
      hostname !== "localhost" &&
      hostname !== "127.0.0.1"
    ) {
      return `http://${hostname}:8000`;
    }
  }


  // 3. Desarrollo local:
  // usar la IP LAN detectada automáticamente por Vite.
  const detectedIp =
    (import.meta as any).env?.VITE_DETECTED_IP;

  if (
    typeof detectedIp === "string" &&
    detectedIp.trim() !== ""
  ) {
    return `http://${detectedIp.trim()}:8000`;
  }


  // 4. Último fallback.
  return "http://127.0.0.1:8000";
}


export const API_BASE =
  getApiBaseUrl();


async function parseApiError(
  response: Response,
  fallback: string,
): Promise<Error> {
  try {
    const payload =
      await response.json();

    if (
      payload &&
      typeof payload.detail === "string"
    ) {
      return new Error(payload.detail);
    }
  } catch {
  }

  return new Error(
    `Error ${response.status}: ${fallback}`,
  );
}


export async function fetchHealth(): Promise<HealthStatus> {
  const response = await fetch(
    `${getApiBaseUrl()}/health`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      "No se pudo consultar el estado de la API",
    );
  }

  return response.json();
}


export async function fetchModelStatus(): Promise<ModelStatus> {
  const response = await fetch(
    `${getApiBaseUrl()}/api/v1/modelo/estado`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      "No se pudo consultar el estado del modelo",
    );
  }

  return response.json();
}


export async function fetchParcelas(params?: {
  Estado?: string;
  Municipio?: string;
  CONJUNTO?: string;
}): Promise<Parcela[]> {

  const query =
    new URLSearchParams();

  if (params?.Estado) {
    query.append(
      "Estado",
      params.Estado,
    );
  }

  if (params?.Municipio) {
    query.append(
      "Municipio",
      params.Municipio,
    );
  }

  if (params?.CONJUNTO) {
    query.append(
      "CONJUNTO",
      params.CONJUNTO,
    );
  }

  const suffix =
    query.toString();

  const response = await fetch(
    `${getApiBaseUrl()}/api/v1/parcelas${
      suffix ? `?${suffix}` : ""
    }`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      "No se pudieron cargar las parcelas",
    );
  }

  return response.json();
}


export async function fetchParcelasGeoJson(): Promise<any> {
  const response = await fetch(
    `${getApiBaseUrl()}/api/v1/parcelas/geojson`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      "No se pudo cargar el GeoJSON",
    );
  }

  return response.json();
}


export async function fetchParcelaDetalle(
  id: string,
): Promise<ParcelaDetalle> {

  const response = await fetch(
    `${getApiBaseUrl()}/api/v1/parcelas/${id}`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      `No se pudo consultar la parcela ${id}`,
    );
  }

  return response.json();
}


export async function fetchPrediccion(
  id: string,
): Promise<PredictionResult> {

  const response = await fetch(
    `${getApiBaseUrl()}/api/v1/parcelas/${id}/prediccion`,
  );

  if (!response.ok) {
    throw await parseApiError(
      response,
      "No se pudo ejecutar la inferencia",
    );
  }

  return response.json();
}
