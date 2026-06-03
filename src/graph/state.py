"""
BluaDiagnostics Sprint 2 — Definição de Estado do Grafo LangGraph
Estado compartilhado entre todos os agentes da orquestração.
"""

from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class BluaState(TypedDict):
    """
    Estado compartilhado entre todos os nós do grafo LangGraph.
    Cada campo é atualizado pelos agentes conforme o fluxo avança.
    """

    # Histórico da conversa (append-only via add_messages)
    messages: Annotated[list, add_messages]

    # Contexto clínico do paciente
    patient_id: str
    patient_context: dict[str, Any]          # Dados retornados por consultar_historico_paciente

    # Classificação de triagem
    nivel_urgencia: str                       # verde | amarelo | laranja | vermelho
    proxima_acao: str                         # autocuidado | agendar_teleconsulta | ...
    red_flags: list[str]                      # Lista de red flags detectadas

    # Contexto RAG
    documentos_rag: list[dict[str, Any]]     # Documentos recuperados na sessão

    # Resultados de tools
    tool_results: dict[str, Any]             # Últimos resultados de cada tool

    # Controle de fluxo
    agente_atual: str                        # triagem | prescricao | escalada | supervisor
    tentativas_jailbreak: int                # Contador de tentativas de jailbreak
    conversa_encerrada: bool                 # Flag para encerrar o grafo

    # Metadados
    disclaimer_incluido: bool
    observacoes_internas: str
