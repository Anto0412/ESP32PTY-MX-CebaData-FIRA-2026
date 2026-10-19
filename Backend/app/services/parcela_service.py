from fastapi import HTTPException, Request

from ..repositories.parcela_repository import DataUnavailable, ParcelaRepository


class ParcelaService:
    def __init__(self, repository: ParcelaRepository):
        self.repository = repository

    def list(self, estado=None, municipio=None, conjunto=None):
        for field, value, valid in (("Estado", estado, self.repository.estados),
                                    ("Municipio", municipio, self.repository.municipios)):
            if value is not None and value not in valid:
                raise HTTPException(422, detail=f"{field} no válido. Valores disponibles: {', '.join(sorted(valid))}")
        return self.repository.list(estado, municipio, conjunto)

    def get(self, identifier):
        parcela = self.repository.get(identifier)
        if parcela is None:
            raise HTTPException(404, detail=f"No existe la parcela {identifier}")
        return parcela

    def geojson(self):
        return self.repository.geojson()


def get_parcela_service(request: Request) -> ParcelaService:
    repository = request.app.state.repository
    if repository is None:
        raise DataUnavailable("Los datos de parcelas no están disponibles. Revisa la configuración y los archivos procesados.")
    return ParcelaService(repository)
