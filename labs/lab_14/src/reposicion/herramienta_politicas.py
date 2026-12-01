"""Herramienta que consulta las políticas internas (la escribe el equipo)."""

from typing import Annotated

from pydantic import Field

from src.reposicion.config import get_settings
from src.reposicion.contratos import (
    ErrorHerramienta,
    RespuestaPoliticas,
    ResultadoConsulta,
)
from src.reposicion.herramientas import herramienta_tipada
from src.reposicion.rag import consultar_politicas, contar_fragmentos
from src.reposicion.servicios import obtener_coleccion

# Una consulta válida: entre 3 y 200 caracteres (el modelo escribe el texto y
# no hay que confiar en él).
Consulta = Annotated[
    str,
    Field(
        min_length=3,
        max_length=200,
        description="Texto de la consulta, por ejemplo «cobertura mínima de la merluza».",
    ),
]


@herramienta_tipada  # Ya viene decorada: no la quiten.
def buscar_politicas(
    consultas: Annotated[list[Consulta], Field(min_length=1, max_length=5)],
) -> RespuestaPoliticas | ErrorHerramienta:
    """Busca reglas en las políticas de reposición internas de Mar y Huerta.

    Úsala cuando haya que decidir si un producto necesita reposición, cuál es su
    cobertura mínima u objetivo, cuándo una reposición es urgente, cuánto pedir,
    o qué hacer ante un corte de frío, un faltante o una compra. `consultas` es
    una lista de 1 a 5 textos de 3 a 200 caracteres; si necesitas varias reglas,
    envíalas juntas en una sola llamada, por ejemplo
    ["cobertura mínima de la merluza", "cantidad a reponer de merluza"].
    Devuelve, para cada consulta y en el mismo orden, los fragmentos de política
    con su archivo (por ejemplo pescado.md), su sección y su texto. Si una
    consulta no encontró ninguna política, su lista viene vacía y el mensaje lo
    avisa: en ese caso di que no hay una política y no inventes una regla.
    """
    coleccion = obtener_coleccion()
    # Sin documentos ingeridos no hay nada que buscar: se avisa en vez de fallar.
    if contar_fragmentos(coleccion) == 0:
        return ErrorHerramienta(
            tipo="sin_resultados",
            mensaje="La base de políticas está vacía: hay que ingerir los documentos.",
        )

    # Se lee la distancia máxima al momento de llamar, por si cambió el .env.
    distancia_maxima = get_settings().distancia_maxima
    # Un ResultadoConsulta por consulta, respetando el orden recibido.
    resultados = [
        ResultadoConsulta(
            consulta=consulta,
            fragmentos=consultar_politicas(
                coleccion, consulta, distancia_maxima=distancia_maxima
            ),
        )
        for consulta in consultas
    ]

    # Consultas que no encontraron ninguna política bajo la distancia máxima.
    sin_politica = [r.consulta for r in resultados if not r.fragmentos]
    if sin_politica:
        mensaje = (
            "Sin política relevante para: "
            + "; ".join(sin_politica)
            + " No inventen una regla."
        )
    else:
        mensaje = "Todas las consultas encontraron políticas."
    return RespuestaPoliticas(resultados=resultados, mensaje=mensaje)
