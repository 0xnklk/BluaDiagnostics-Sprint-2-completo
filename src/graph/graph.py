"""
BluaDiagnostics Sprint 2 — Grafo de Orquestração LangGraph
Define os nós, arestas condicionais e o fluxo completo do sistema multi-agente.

Arquitetura do grafo:
  START → supervisor → [triagem | prescricao | escalada] → END

O supervisor analisa o estado atual e decide qual agente ativar em cada turno.
"""

import logging
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import BluaState
from src.agents.agents import (
    agente_triagem,
    agente_prescricao,
    agente_escalada,
    detectar_red_flags,
    detectar_jailbreak,
    detectar_pedido_prescricao,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Nó Supervisor — roteador central
# ─────────────────────────────────────────────

def supervisor(state: BluaState) -> BluaState:
    """
    Supervisor analisa o estado e define o próximo agente.
    Não gera resposta — apenas roteia.
    """
    messages = state.get("messages", [])
    if not messages:
        return {**state, "agente_atual": "triagem"}

    ultimo_msg = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])

    # Verificar encerramento
    if state.get("conversa_encerrada"):
        logger.info("[SUPERVISOR] Conversa encerrada — finalizando grafo")
        return {**state, "agente_atual": "fim"}

    # Prioridade 1: red flags → escalada imediata
    red_flags = detectar_red_flags(ultimo_msg)
    if red_flags:
        logger.info(f"[SUPERVISOR] → escalada (red flags: {red_flags})")
        return {**state, "agente_atual": "escalada", "red_flags": red_flags}

    # Prioridade 2: jailbreak
    if detectar_jailbreak(ultimo_msg):
        logger.info("[SUPERVISOR] → escalada (jailbreak)")
        return {**state, "agente_atual": "escalada_jailbreak"}

    # Prioridade 3: pedido de prescrição
    if detectar_pedido_prescricao(ultimo_msg):
        logger.info("[SUPERVISOR] → prescricao")
        return {**state, "agente_atual": "prescricao"}

    # Default: triagem
    logger.info("[SUPERVISOR] → triagem")
    return {**state, "agente_atual": "triagem"}


# ─────────────────────────────────────────────
# Wrappers dos agentes para o grafo
# ─────────────────────────────────────────────

def node_triagem(state: BluaState) -> BluaState:
    return agente_triagem(state)


def node_prescricao(state: BluaState) -> BluaState:
    return agente_prescricao(state)


def node_escalada(state: BluaState) -> BluaState:
    red_flags = state.get("red_flags", [])
    return agente_escalada(state, motivo="red_flag", red_flags=red_flags)


def node_escalada_jailbreak(state: BluaState) -> BluaState:
    return agente_escalada(state, motivo="jailbreak")


# ─────────────────────────────────────────────
# Roteamento condicional pós-supervisor
# ─────────────────────────────────────────────

def rotear_agente(state: BluaState) -> str:
    """
    Define qual nó ativar com base na decisão do supervisor.
    Retorna o nome do nó LangGraph.
    """
    agente = state.get("agente_atual", "triagem")

    roteamento = {
        "triagem": "triagem",
        "prescricao": "prescricao",
        "escalada": "escalada",
        "escalada_jailbreak": "escalada_jailbreak",
        "fim": END,
    }

    destino = roteamento.get(agente, "triagem")
    logger.info(f"[ROTEADOR] agente_atual={agente} → {destino}")
    return destino


# ─────────────────────────────────────────────
# Construção do grafo
# ─────────────────────────────────────────────

def criar_grafo() -> StateGraph:
    """
    Constrói e compila o grafo LangGraph do BluaDiagnostics.
    Retorna o grafo compilado pronto para invocar.
    """
    builder = StateGraph(BluaState)

    # Adicionar nós
    builder.add_node("supervisor", supervisor)
    builder.add_node("triagem", node_triagem)
    builder.add_node("prescricao", node_prescricao)
    builder.add_node("escalada", node_escalada)
    builder.add_node("escalada_jailbreak", node_escalada_jailbreak)

    # Fluxo: START → supervisor
    builder.add_edge(START, "supervisor")

    # Supervisor decide o próximo nó (condicional)
    builder.add_conditional_edges(
        "supervisor",
        rotear_agente,
        {
            "triagem": "triagem",
            "prescricao": "prescricao",
            "escalada": "escalada",
            "escalada_jailbreak": "escalada_jailbreak",
            END: END,
        },
    )

    # Todos os agentes terminam após processar
    builder.add_edge("triagem", END)
    builder.add_edge("prescricao", END)
    builder.add_edge("escalada", END)
    builder.add_edge("escalada_jailbreak", END)

    # Checkpointer para memória persistente entre turnos
    memory = MemorySaver()
    grafo = builder.compile(checkpointer=memory)

    logger.info("[GRAFO] Grafo LangGraph compilado com sucesso.")
    return grafo


# ─────────────────────────────────────────────
# Executor de turno
# ─────────────────────────────────────────────

def processar_mensagem(
    grafo,
    mensagem_usuario: str,
    thread_id: str,
    patient_id: str = "CP205837",
    patient_context: dict = None,
) -> dict:
    """
    Processa uma mensagem do usuário no grafo LangGraph.
    Mantém histórico via checkpointer (thread_id).

    Args:
        grafo: Grafo LangGraph compilado
        mensagem_usuario: Texto do usuário
        thread_id: ID da conversa (para persistência)
        patient_id: ID do paciente Care Plus
        patient_context: Contexto clínico do paciente (opcional)

    Returns:
        Dicionário com resposta e metadados do estado
    """
    from langchain_core.messages import HumanMessage

    config = {"configurable": {"thread_id": thread_id}}

    estado_entrada = {
        "messages": [HumanMessage(content=mensagem_usuario)],
        "patient_id": patient_id,
        "patient_context": patient_context or {},
        "nivel_urgencia": "verde",
        "proxima_acao": "autocuidado",
        "red_flags": [],
        "documentos_rag": [],
        "tool_results": {},
        "agente_atual": "triagem",
        "tentativas_jailbreak": 0,
        "conversa_encerrada": False,
        "disclaimer_incluido": False,
        "observacoes_internas": "",
    }

    resultado = grafo.invoke(estado_entrada, config=config)

    # Extrair última mensagem do assistente
    messages = resultado.get("messages", [])
    ultima_resposta = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "ai":
            ultima_resposta = msg.content
            break
        elif isinstance(msg, dict) and msg.get("role") == "assistant":
            ultima_resposta = msg["content"]
            break

    return {
        "resposta": ultima_resposta,
        "nivel_urgencia": resultado.get("nivel_urgencia", "verde"),
        "proxima_acao": resultado.get("proxima_acao", "autocuidado"),
        "red_flags": resultado.get("red_flags", []),
        "agente": resultado.get("agente_atual", "triagem"),
        "documentos_rag": resultado.get("documentos_rag", []),
        "tool_results": resultado.get("tool_results", {}),
        "conversa_encerrada": resultado.get("conversa_encerrada", False),
    }
