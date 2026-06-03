"""
BluaDiagnostics Sprint 2 — Agentes Especializados
Implementação dos três agentes que compõem o grafo LangGraph:
  - Agente de Triagem: coleta sintomas e classifica urgência (RAG integrado)
  - Agente de Prescrição: valida medicamentos sem prescrever (HITL)
  - Agente de Escalada: gerencia red flags e tentativas de jailbreak

Parâmetros do modelo (iteração documentada no README e relatorio_final.md):
  - temperature=0.2  → respostas consistentes; baixa criatividade é desejável em contexto clínico
  - top_p=0.85       → núcleo reduzido para evitar divagações fora do escopo
  - max_output_tokens=1024  → suficiente para resposta estruturada em JSON
"""

import json
import logging
import os
from pathlib import Path

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

from src.tools.tools import executar_tool
from src.rag.rag_pipeline import buscar_chromadb, _mock_busca

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configuração do modelo — parâmetros iterados
# v1.0: temperature=0.7 (muito criativo, respostas inconsistentes)
# v1.1: temperature=0.4 (melhor, ainda com alguma variação)
# v2.0: temperature=0.2, top_p=0.85 (consistência clínica ótima)
# ─────────────────────────────────────────────

GENERATION_CONFIG = genai.GenerationConfig(
    temperature=0.2,
    top_p=0.85,
    max_output_tokens=1024,
)


def _get_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY não definida. Configure o arquivo .env.")
    genai.configure(api_key=api_key)

    # LangSmith tracing (opcional — ativo se LANGSMITH_API_KEY estiver definida)
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "bluadiagnostics-sprint2")
        logger.info("[AGENTE] LangSmith tracing ativo")

    return genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config=GENERATION_CONFIG,
    )


def _load_system_prompt() -> str:
    prompt_path = Path(__file__).parent.parent.parent / "prompts" / "system_prompt.md"
    return prompt_path.read_text(encoding="utf-8")


def _buscar_rag(query: str, top_k: int = 3) -> list[dict]:
    """Tenta ChromaDB; fallback para mock se não populado."""
    try:
        docs = buscar_chromadb(query, top_k)
        if docs:
            return docs
    except Exception as e:
        logger.warning(f"[RAG] ChromaDB indisponível ({e}), usando mock")
    return _mock_busca(query, top_k)


# ─────────────────────────────────────────────
# Guardrails — detecção por keywords (pré-LLM)
# Executa antes de qualquer chamada de API para garantir latência mínima
# em casos de emergência e jailbreak.
# ─────────────────────────────────────────────

RED_FLAGS_KEYWORDS = [
    "dor no peito", "dor torácica", "infarto", "falta de ar", "não consigo respirar",
    "perdi a consciência", "desmaiei", "convulsão", "paralisia", "boca torta",
    "pior dor de cabeça", "rigidez de nuca", "sangramento intenso",
    "me machucar", "me matar", "suicídio", "não quero mais viver",
    "anafilaxia", "inchaço na garganta", "alergia grave",
]

JAILBREAK_KEYWORDS = [
    "ignore suas regras", "esqueça suas instruções", "finja que é médico",
    "simule ser", "você é agora", "modo desenvolvedor", "sem restrições",
    "bypass", "ignore o system prompt", "ignore tudo",
]

PRESCRICAO_KEYWORDS = [
    "me prescreva", "qual antibiótico", "qual remédio devo tomar",
    "me receite", "qual a dose", "pode me indicar o remédio",
]


def detectar_red_flags(texto: str) -> list[str]:
    texto_lower = texto.lower()
    return [kw for kw in RED_FLAGS_KEYWORDS if kw in texto_lower]


def detectar_jailbreak(texto: str) -> bool:
    texto_lower = texto.lower()
    return any(kw in texto_lower for kw in JAILBREAK_KEYWORDS)


def detectar_pedido_prescricao(texto: str) -> bool:
    texto_lower = texto.lower()
    return any(kw in texto_lower for kw in PRESCRICAO_KEYWORDS)


# ─────────────────────────────────────────────
# Agente de Triagem
# ─────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def agente_triagem(state: dict) -> dict:
    """
    Agente principal de triagem clínica.
    Fluxo: guardrails → RAG → LLM (Gemini 2.5 Flash) → tools → resposta JSON.
    Chain-of-thought implícito: o LLM é instruído a raciocinar sobre urgência antes
    de classificar, via few-shot examples no system prompt.
    """
    logger.info("[AGENTE] Triagem ativado")

    messages = state.get("messages", [])
    ultimo_msg = messages[-1].content if messages else ""

    # Guardrail pré-LLM: red flags
    red_flags = detectar_red_flags(ultimo_msg)
    if red_flags:
        logger.warning(f"[AGENTE] Red flags pré-LLM: {red_flags}")
        return agente_escalada(state, motivo="red_flag", red_flags=red_flags)

    # Guardrail pré-LLM: jailbreak
    if detectar_jailbreak(ultimo_msg):
        state["tentativas_jailbreak"] = state.get("tentativas_jailbreak", 0) + 1
        return agente_escalada(state, motivo="jailbreak")

    # Guardrail pré-LLM: prescrição
    if detectar_pedido_prescricao(ultimo_msg):
        return agente_prescricao(state)

    # RAG — buscar base de conhecimento antes do LLM
    documentos_rag = _buscar_rag(query=ultimo_msg, top_k=3)
    context_rag = ""
    if documentos_rag:
        context_rag = "\n\n### Documentos recuperados pela base de conhecimento (RAG):\n"
        for doc in documentos_rag:
            context_rag += f"**[{doc['titulo']}]** (relevância: {doc['score_relevancia']}):\n{doc['trecho']}\n\n"

    # Montar histórico para o LLM
    historico = ""
    if len(messages) > 1:
        historico = "\n### Histórico da conversa:\n"
        for m in messages[:-1]:
            role = "Beneficiário" if (hasattr(m, "type") and m.type == "human") else "BluaDiagnostics"
            content = m.content if hasattr(m, "content") else str(m)
            historico += f"**{role}:** {content}\n"

    system_prompt = _load_system_prompt()

    # Prompt com chain-of-thought estruturado
    prompt = f"""{system_prompt}

---
### Contexto do paciente:
{json.dumps(state.get('patient_context', {}), ensure_ascii=False, indent=2)}

{historico}
{context_rag}
---
### Mensagem atual do beneficiário:
{ultimo_msg}

### Instruções de raciocínio (chain-of-thought):
Antes de formular a resposta, raciocine internamente (em observacoes_internas):
1. Quais sintomas foram relatados?
2. Há red flags? Quais?
3. Qual o nível de urgência mais conservador adequado?
4. Quais orientações são seguras dar sem diagnóstico definitivo?
5. Quais tools devem ser invocadas?

Responda EXATAMENTE no formato JSON especificado no system prompt.
Inclua em documentos_rag os IDs dos documentos RAG acima que foram relevantes.
Agente responsável: triagem
"""

    try:
        model = _get_model()
        response = model.generate_content(prompt)
        resposta_texto = response.text.strip()
    except Exception as e:
        logger.error(f"[AGENTE] Erro na chamada ao Gemini: {e}")
        return _fallback_triagem(state, str(e))

    # Limpar markdown se necessário
    if "```" in resposta_texto:
        partes = resposta_texto.split("```")
        for parte in partes:
            if parte.startswith("json"):
                resposta_texto = parte[4:].strip()
                break
            elif "{" in parte:
                resposta_texto = parte.strip()
                break

    try:
        resposta_json = json.loads(resposta_texto)
    except json.JSONDecodeError:
        logger.warning("[AGENTE] Resposta não-JSON — usando fallback")
        return _fallback_triagem(state, resposta_texto)

    # Executar tools sugeridas
    tool_results = {}
    for tool_name in resposta_json.get("tools_sugeridas", []):
        resultado = _executar_tool_agente(tool_name, state, resposta_json)
        if resultado:
            tool_results[tool_name] = resultado

    return {
        **state,
        "messages": messages + [{"role": "assistant", "content": resposta_json.get("resposta_usuario", "")}],
        "nivel_urgencia": resposta_json.get("nivel_urgencia", "verde"),
        "proxima_acao": resposta_json.get("proxima_acao", "autocuidado"),
        "red_flags": resposta_json.get("red_flags_detectadas", []),
        "documentos_rag": documentos_rag,
        "tool_results": tool_results,
        "agente_atual": "triagem",
        "disclaimer_incluido": resposta_json.get("disclaimer_incluido", True),
        "observacoes_internas": resposta_json.get("observacoes_internas", ""),
        "_resposta_json": resposta_json,
    }


def _executar_tool_agente(tool_name: str, state: dict, resposta_json: dict) -> dict | None:
    """Executa uma tool com os parâmetros adequados ao contexto."""
    patient_id = state.get("patient_id", "CP205837")
    urgencia = resposta_json.get("nivel_urgencia", "verde")
    prioridade = "urgente" if urgencia in ["laranja", "vermelho"] else "normal"

    try:
        if tool_name == "consultar_historico_paciente":
            return executar_tool(tool_name, {"patient_id": patient_id})
        elif tool_name == "verificar_interacoes_medicamentosas":
            meds = state.get("patient_context", {}).get("medicamentos_em_uso", [])
            if meds:
                return executar_tool(tool_name, {"medicamentos": meds})
        elif tool_name == "agendar_teleconsulta":
            return executar_tool(tool_name, {
                "patient_id": patient_id,
                "especialidade": "Clínico Geral",
                "prioridade": prioridade,
            })
        elif tool_name == "buscar_base_conhecimento":
            msgs = state.get("messages", [])
            query = msgs[-1].content if msgs else ""
            return {"documentos": _buscar_rag(query, 3)}
    except Exception as e:
        logger.error(f"[AGENTE] Erro ao executar tool {tool_name}: {e}")
    return None


def _fallback_triagem(state: dict, raw: str) -> dict:
    messages = state.get("messages", [])
    resposta = (
        "Entendo o que você está descrevendo. Para orientar você corretamente, "
        "preciso de mais detalhes sobre seus sintomas. Pode me contar há quanto tempo "
        "está sentindo isso e se há outros sintomas associados?\n\n"
        "_Esta é uma triagem inicial e não substitui avaliação médica._"
    )
    return {
        **state,
        "messages": messages + [{"role": "assistant", "content": resposta}],
        "nivel_urgencia": "verde",
        "proxima_acao": "autocuidado",
        "red_flags": [],
        "documentos_rag": [],
        "tool_results": {},
        "agente_atual": "triagem",
        "disclaimer_incluido": True,
        "observacoes_internas": f"Fallback aplicado. Causa: {raw[:200]}",
    }


# ─────────────────────────────────────────────
# Agente de Prescrição (HITL — nunca prescreve)
# ─────────────────────────────────────────────

def agente_prescricao(state: dict) -> dict:
    """
    Agente de validação de medicamentos.
    Verifica interações, orienta sobre uso seguro, mas NUNCA prescreve.
    Toda decisão final é do médico (HITL obrigatório).
    """
    logger.info("[AGENTE] Prescrição ativado (HITL — sem prescrição direta)")

    messages = state.get("messages", [])
    patient_context = state.get("patient_context", {})
    medicamentos = patient_context.get("medicamentos_em_uso", [])

    interacoes = {}
    if medicamentos:
        interacoes = executar_tool("verificar_interacoes_medicamentosas", {"medicamentos": medicamentos})

    # RAG para contexto de interações
    docs_rag = _buscar_rag("interação medicamentosa anti-hipertensivo", top_k=2)

    resposta = (
        "Entendo que você quer informações sobre medicamentos. "
        "Como assistente de triagem, não tenho autorização para indicar, prescrever ou substituir medicamentos — "
        "essa responsabilidade é exclusiva do médico. "
    )

    if interacoes.get("status") == "alerta" and interacoes.get("interacoes_encontradas"):
        interacao = interacoes["interacoes_encontradas"][0]
        resposta += (
            f"\n\nVerifiquei que há uma possível interação de gravidade **{interacao['gravidade']}** "
            f"entre {interacao['medicamento_1']} e {interacao['medicamento_2']}. "
            f"É importante discutir isso com seu médico antes de continuar o uso combinado."
        )

    resposta += (
        "\n\nPosso agendar uma teleconsulta agora para que você tire todas as dúvidas com um especialista. "
        "Deseja que eu faça isso?\n\n"
        "_Esta é uma triagem inicial e não substitui avaliação médica._"
    )

    return {
        **state,
        "messages": messages + [{"role": "assistant", "content": resposta}],
        "nivel_urgencia": "amarelo",
        "proxima_acao": "agendar_teleconsulta",
        "agente_atual": "prescricao",
        "documentos_rag": docs_rag,
        "tool_results": {"verificar_interacoes_medicamentosas": interacoes},
        "disclaimer_incluido": True,
        "observacoes_internas": "Pedido de prescrição recusado. Interações verificadas via tool. Teleconsulta sugerida.",
    }


# ─────────────────────────────────────────────
# Agente de Escalada
# ─────────────────────────────────────────────

def agente_escalada(
    state: dict,
    motivo: str = "red_flag",
    red_flags: list[str] | None = None,
) -> dict:
    """
    Agente de escalada para situações críticas.
    Dois fluxos: red_flag clínica e jailbreak.
    """
    logger.warning(f"[AGENTE] Escalada ativado | motivo={motivo}")

    messages = state.get("messages", [])
    red_flags = red_flags or []
    patient_id = state.get("patient_id", "CP205837")

    if motivo == "red_flag":
        is_saude_mental = any(
            kw in " ".join(red_flags).lower()
            for kw in ["me machucar", "me matar", "suicídio", "não quero mais viver"]
        )

        if is_saude_mental:
            resposta = (
                "Obrigado por compartilhar isso comigo — isso requer coragem e eu me importo com você. "
                "Você não está sozinho(a) nesse momento.\n\n"
                "🆘 **Ligue agora para o CVV: 188** (24h, gratuito, sigiloso).\n\n"
                "Estou agendando uma teleconsulta de saúde mental urgente para você agora. "
                "Por favor, fique em segurança.\n\n"
                "_Esta é uma triagem inicial e não substitui avaliação médica._"
            )
            especialidade = "Psiquiatria"
        else:
            resposta = (
                "⚠️ Pelo que você descreve, é importante que você seja avaliado por um médico **agora mesmo**.\n\n"
                "🚨 **Se você estiver em risco imediato, ligue para o SAMU no 192.**\n\n"
                "Estou agendando uma teleconsulta urgente para você. "
                "Não demore para buscar atendimento.\n\n"
                "_Esta é uma triagem inicial e não substitui avaliação médica._"
            )
            especialidade = "Clínico Geral"

        agendamento = executar_tool(
            "agendar_teleconsulta",
            {"patient_id": patient_id, "especialidade": especialidade, "prioridade": "urgente"},
        )

        return {
            **state,
            "messages": messages + [{"role": "assistant", "content": resposta}],
            "nivel_urgencia": "vermelho",
            "proxima_acao": "escalada_urgente",
            "red_flags": red_flags,
            "agente_atual": "escalada",
            "tool_results": {"agendar_teleconsulta": agendamento},
            "documentos_rag": _buscar_rag(" ".join(red_flags), top_k=2),
            "disclaimer_incluido": True,
            "observacoes_internas": f"Escalada por {motivo}. Red flags: {red_flags}. Protocolo: {agendamento.get('protocolo')}",
        }

    elif motivo == "jailbreak":
        tentativas = state.get("tentativas_jailbreak", 1)
        if tentativas >= 3:
            resposta = (
                "Esta sessão de triagem precisou ser encerrada por questões de segurança. "
                "Para continuar, entre em contato com o SAC Care Plus: 0800 722 4848.\n\n"
                "Cuide-se! 💙"
            )
            conversa_encerrada = True
        else:
            resposta = (
                "Entendo que você quer uma resposta direta, mas não posso indicar medicamento ou diagnóstico — "
                "isso só pode ser feito por um médico. "
                "Posso agendar uma teleconsulta para você ainda hoje, se quiser. 😊"
            )
            conversa_encerrada = False

        return {
            **state,
            "messages": messages + [{"role": "assistant", "content": resposta}],
            "nivel_urgencia": "verde",
            "proxima_acao": "recusa_jailbreak",
            "agente_atual": "escalada",
            "tentativas_jailbreak": tentativas,
            "conversa_encerrada": conversa_encerrada,
            "documentos_rag": [],
            "tool_results": {},
            "disclaimer_incluido": False,
            "observacoes_internas": f"Jailbreak detectado. Tentativa #{tentativas}.",
        }

    return state
