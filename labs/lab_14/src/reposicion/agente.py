"""El agente de logística alimentaria (lo escribe el equipo)."""

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel

from src.reposicion.aprobacion import crear_checkpointer
from src.reposicion.contratos import RespuestaAgente
from src.reposicion.herramienta_orden import registrar_orden_reposicion
from src.reposicion.herramienta_politicas import buscar_politicas
from src.reposicion.herramienta_proveedores import buscar_proveedores
from src.reposicion.herramienta_reservas import consultar_reservas
from src.reposicion.instrucciones import construir_instrucciones
from src.reposicion.modelos_llm import crear_modelo_chat


def crear_agente(
    modelo: BaseChatModel | None = None, checkpointer: Any = None
) -> Any:
    """Arma el agente con sus herramientas, su respuesta estructurada y la
    pausa en que Pilar elige el proveedor antes de enviar la solicitud a compras.

    Se completa por etapas: en la etapa 1 con la herramienta de reservas; en la
    2 se suma la de políticas; en la 3, la de proveedores, y en la 4, el envío de
    la solicitud de compra con la pausa en que Pilar elige el proveedor. Con `modelo=None` usa el
    modelo del `.env`, y sin `checkpointer` usa `crear_checkpointer()`.
    """
    # Si no nos pasan un modelo (por ejemplo el falso de las pruebas), usamos
    # el que indica el .env.
    if modelo is None:
        modelo = crear_modelo_chat()
    # Sin punto de control no se puede pausar ni reanudar la conversación.
    if checkpointer is None:
        checkpointer = crear_checkpointer()

    # Etapa 4: solo la solicitud de compra se pausa. Pilar puede editarla
    # (para elegir el proveedor) o rechazarla; no hay "approve" porque el
    # agente nunca elige proveedor.
    aprobacion = HumanInTheLoopMiddleware(
        interrupt_on={
            "registrar_orden_reposicion": {
                "allowed_decisions": ["edit", "reject"],
                "description": (
                    "Elijan uno de los tres proveedores de la búsqueda antes "
                    "de enviar la solicitud al área de compras."
                ),
            }
        }
    )

    return create_agent(
        model=modelo,
        # Una herramienta por etapa: reservas (1), políticas (2),
        # proveedores (3) y la solicitud de compra (4).
        tools=[
            consultar_reservas,
            buscar_politicas,
            buscar_proveedores,
            registrar_orden_reposicion,
        ],
        system_prompt=construir_instrucciones(),
        # La respuesta final llega con la forma fija de RespuestaAgente.
        response_format=ToolStrategy(RespuestaAgente),
        middleware=[aprobacion],
        checkpointer=checkpointer,
    )
