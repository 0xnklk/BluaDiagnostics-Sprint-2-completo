"""
BluaDiagnostics Sprint 2 — Implementação das Tools
Todas as tools usam respostas mock realistas para fins de PoC/desenvolvimento.
Em produção, substituir os mocks por chamadas às APIs reais do Care Plus.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Mock database — paciente padrão da Sprint 2
# ─────────────────────────────────────────────

MOCK_PATIENTS = {
    "CP205837": {
        "patient_id": "CP205837",
        "nome": "Maria Souza",
        "idade": 34,
        "alergias": ["Dipirona"],
        "condicoes_preexistentes": ["Hipertensão arterial leve"],
        "medicamentos_em_uso": ["Losartana 50mg"],
        "ultimos_atendimentos": [
            {
                "data": "2026-03-15",
                "especialidade": "Clínico Geral",
                "medico": "Dr. João Mendes",
                "resumo": "Pressão arterial controlada, renovação de receita Losartana.",
            }
        ],
    },
    "CP102938": {
        "patient_id": "CP102938",
        "nome": "João Silva",
        "idade": 42,
        "alergias": ["Penicilina"],
        "condicoes_preexistentes": ["Hipertensão arterial"],
        "medicamentos_em_uso": ["Losartana 50mg"],
        "ultimos_atendimentos": [
            {
                "data": "2026-04-10",
                "especialidade": "Cardiologia",
                "medico": "Dr. Rafael Lima",
                "resumo": "Pressão arterial controlada.",
            }
        ],
    },
}

MOCK_INTERACTIONS = {
    frozenset(["ibuprofeno", "losartana"]): {
        "gravidade": "moderada",
        "descricao": "Pode reduzir o efeito anti-hipertensivo e aumentar risco de lesão renal. Monitorar pressão arterial e função renal.",
    },
    frozenset(["aspirina", "warfarina"]): {
        "gravidade": "grave",
        "descricao": "Risco significativo de sangramento. Evitar combinação sem supervisão médica.",
    },
}

MOCK_TELECONSULTAS = {
    "Cardiologia": "Dr. Rafael Lima",
    "Clínico Geral": "Dra. Mariana Costa",
    "Psiquiatria": "Dr. André Farias",
    "Neurologia": "Dra. Beatriz Nunes",
    "Pediatria": "Dra. Camila Torres",
}


# ─────────────────────────────────────────────
# Implementações das tools
# ─────────────────────────────────────────────


def consultar_historico_paciente(patient_id: str) -> dict[str, Any]:
    """
    Consulta o histórico clínico do beneficiário.
    Mock: retorna dados do paciente padrão da Sprint 2 (Maria, 34 anos).
    Produção: chamada à API do Care Plus Health Records.
    """
    logger.info(f"[TOOL] consultar_historico_paciente | patient_id={patient_id}")

    paciente = MOCK_PATIENTS.get(patient_id)
    if not paciente:
        # Fallback: retorna Maria como paciente padrão para demo
        paciente = MOCK_PATIENTS["CP205837"].copy()
        paciente["patient_id"] = patient_id

    return paciente


def verificar_interacoes_medicamentosas(medicamentos: list[str]) -> dict[str, Any]:
    """
    Verifica interações medicamentosas entre os medicamentos informados.
    Mock: compara pares de medicamentos contra base local.
    Produção: API de farmacologia clínica.
    """
    logger.info(f"[TOOL] verificar_interacoes_medicamentosas | medicamentos={medicamentos}")

    medicamentos_lower = [m.lower().strip() for m in medicamentos]
    interacoes = []

    for i in range(len(medicamentos_lower)):
        for j in range(i + 1, len(medicamentos_lower)):
            par = frozenset([medicamentos_lower[i], medicamentos_lower[j]])
            if par in MOCK_INTERACTIONS:
                info = MOCK_INTERACTIONS[par]
                interacoes.append(
                    {
                        "medicamento_1": medicamentos[i],
                        "medicamento_2": medicamentos[j],
                        "gravidade": info["gravidade"],
                        "descricao": info["descricao"],
                    }
                )

    return {
        "interacoes_encontradas": interacoes,
        "status": "alerta" if interacoes else "seguro",
        "total_interacoes": len(interacoes),
    }


def agendar_teleconsulta(
    patient_id: str,
    especialidade: str,
    prioridade: str = "normal",
    data_preferencial: str | None = None,
) -> dict[str, Any]:
    """
    Agenda uma teleconsulta para o beneficiário.
    Mock: gera protocolo e horário simulados.
    Produção: API de agendamento Care Plus / Blua.
    """
    logger.info(
        f"[TOOL] agendar_teleconsulta | patient_id={patient_id} | especialidade={especialidade} | prioridade={prioridade}"
    )

    medico = MOCK_TELECONSULTAS.get(especialidade, "Dr. Carlos Mendes")
    protocolo = f"TEL{datetime.now().strftime('%Y%m%d%H%M')}"

    if prioridade == "urgente":
        data_agendada = datetime.now().strftime("%Y-%m-%d")
        horario = "próxima disponibilidade (urgente)"
    elif data_preferencial:
        data_agendada = data_preferencial
        horario = "14:30"
    else:
        data_agendada = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        horario = "10:00"

    return {
        "status": "confirmado",
        "protocolo": protocolo,
        "medico": medico,
        "especialidade": especialidade,
        "prioridade": prioridade,
        "data_agendada": data_agendada,
        "horario": horario,
        "link_teleconsulta": f"https://blua.careplus.com.br/teleconsulta/{protocolo}",
    }


def buscar_base_conhecimento(query: str, top_k: int = 3) -> dict[str, Any]:
    """
    Busca semântica na base de conhecimento clínico (RAG).
    Em desenvolvimento: usa ChromaDB com sentence-transformers.
    Mock: retorna documentos relevantes de acordo com palavras-chave.
    Produção: ChromaDB persistido com base validada.
    """
    logger.info(f"[TOOL] buscar_base_conhecimento | query={query[:60]}...")

    # Mock inteligente: mapeia palavras-chave para documentos relevantes
    query_lower = query.lower()

    docs_mock = {
        "cefaleia": {
            "id": "doc_manchester_cefaleia",
            "titulo": "Protocolo Manchester — Cefaleia",
            "fonte": "Protocolo de Triagem de Manchester (adaptado Care Plus)",
            "trecho": "Cefaleia de início súbito e máxima intensidade ('a pior dor de cabeça da vida') constitui emergência neurológica. Cefaleia leve progressiva sem sinais focais pode ser manejada ambulatorialmente.",
            "score_relevancia": 0.93,
        },
        "dor no peito": {
            "id": "doc_manchester_torax",
            "titulo": "Protocolo Manchester — Dor Torácica",
            "fonte": "Protocolo de Triagem de Manchester (adaptado Care Plus)",
            "trecho": "Dor torácica opressiva com irradiação para membro superior esquerdo ou mandíbula, associada a sudorese e dispneia, é emergência cardiovascular. Acionar SAMU imediatamente.",
            "score_relevancia": 0.97,
        },
        "febre": {
            "id": "doc_febre_crianca",
            "titulo": "Orientações — Febre em Crianças",
            "fonte": "Diretrizes SBP — Sociedade Brasileira de Pediatria",
            "trecho": "Febre > 38°C em lactentes < 3 meses requer avaliação médica imediata. Em crianças maiores, febre > 39°C sem foco identificado por mais de 72h requer investigação.",
            "score_relevancia": 0.88,
        },
        "ibuprofeno": {
            "id": "doc_aines_hipertensao",
            "titulo": "AINEs e Hipertensão Arterial",
            "fonte": "Sociedade Brasileira de Cardiologia — Guideline Hipertensão 2024",
            "trecho": "Anti-inflamatórios não esteroidais (AINEs) como ibuprofeno e naproxeno podem antagonizar o efeito de anti-hipertensivos, especialmente inibidores da ECA e BRAs como Losartana, além de aumentar risco de lesão renal em uso combinado.",
            "score_relevancia": 0.91,
        },
        "pressao": {
            "id": "doc_hipertensao_crise",
            "titulo": "Crise Hipertensiva — Protocolo de Triagem",
            "fonte": "Diretrizes Brasileiras de Hipertensão Arterial 2024",
            "trecho": "Pressão arterial sistólica ≥ 180 mmHg ou diastólica ≥ 120 mmHg constitui urgência/emergência hipertensiva, exigindo avaliação médica imediata, especialmente na presença de sintomas como cefaleia, alterações visuais ou dor torácica.",
            "score_relevancia": 0.89,
        },
    }

    documentos = []
    for keyword, doc in docs_mock.items():
        if keyword in query_lower:
            documentos.append(doc)
            if len(documentos) >= top_k:
                break

    # Documento genérico se nenhum keyword específico encontrado
    if not documentos:
        documentos.append(
            {
                "id": "doc_triagem_geral",
                "titulo": "Protocolo de Triagem Geral — Blua Care Plus",
                "fonte": "Protocolo Interno Care Plus v3.1",
                "trecho": "Para sintomas não classificados, realizar coleta estruturada: localização, intensidade (escala 0-10), duração, fatores de melhora/piora e sintomas associados. Aplicar protocolo de Manchester simplificado para classificação.",
                "score_relevancia": 0.72,
            }
        )

    return {
        "query": query,
        "documentos": documentos[:top_k],
        "total_recuperados": len(documentos),
    }


# ─────────────────────────────────────────────
# Registry de tools (usado pelo grafo LangGraph)
# ─────────────────────────────────────────────

TOOLS_REGISTRY = {
    "consultar_historico_paciente": consultar_historico_paciente,
    "verificar_interacoes_medicamentosas": verificar_interacoes_medicamentosas,
    "agendar_teleconsulta": agendar_teleconsulta,
    "buscar_base_conhecimento": buscar_base_conhecimento,
}


def executar_tool(nome: str, parametros: dict) -> dict[str, Any]:
    """
    Dispatcher central de tools. Chamado pelo executor de function calling.
    """
    if nome not in TOOLS_REGISTRY:
        logger.error(f"[TOOL] Tool desconhecida: {nome}")
        return {"erro": f"Tool '{nome}' não encontrada.", "status": "erro"}

    try:
        resultado = TOOLS_REGISTRY[nome](**parametros)
        logger.info(f"[TOOL] {nome} executada com sucesso.")
        return resultado
    except Exception as e:
        logger.exception(f"[TOOL] Erro ao executar {nome}: {e}")
        return {"erro": str(e), "status": "erro"}
