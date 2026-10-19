import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .config import Settings
from .repositories.parcela_repository import DataUnavailable, ParcelaRepository
from .routers import health, modelo, parcelas
from .services.model_service import ModelService, ModelUnavailable

logger = logging.getLogger(__name__)

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.repository = ParcelaRepository(settings.data_dir)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("No se pudo cargar el snapshot de parcelas")
            app.state.repository = None
        app.state.model_service = ModelService(settings.model_path)
        yield

    app = FastAPI(title="CebaData — Backend de datos", version="0.1.0",
                  description="Parcelas reales, atributos y geometrÃ­as. Inferencia desacoplada del artefacto ML.",
                  lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=[
            "Accept",
            "Content-Type",
        ],
    )

    @app.middleware("http")
    async def security_headers(
        request: Request,
        call_next,
    ):
        response = await call_next(request)

        response.headers[
            "X-Content-Type-Options"
        ] = "nosniff"

        response.headers[
            "X-Frame-Options"
        ] = "DENY"

        response.headers[
            "Referrer-Policy"
        ] = "no-referrer"

        response.headers[
            "Permissions-Policy"
        ] = (
            "camera=(), "
            "microphone=(), "
            "geolocation=()"
        )

        if (
            request.url.path == "/health"
            or request.url.path.startswith("/api/")
        ):
            response.headers[
                "Cache-Control"
            ] = "no-store"

        return response


    async def unavailable(
        request: Request,
        exc: Exception,
    ):
        logger.warning(
            "Servicio temporalmente no disponible en %s (%s): %s",
            request.url.path,
            type(exc).__name__,
            exc,
        )

        if isinstance(
            exc,
            ModelUnavailable,
        ):
            detail = (
                "El modelo de predicción no está "
                "disponible temporalmente."
            )
        else:
            detail = (
                "Los datos de parcelas no están "
                "disponibles temporalmente."
            )

        return JSONResponse(
            status_code=503,
            content={
                "detail": detail
            },
        )

    app.add_exception_handler(DataUnavailable, unavailable)
    app.add_exception_handler(ModelUnavailable, unavailable)
    for router in (health.router, parcelas.router, modelo.router):
        app.include_router(router)
    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Backend.app.main:app", host="0.0.0.0", port=8000)

