"""
BluaDiagnostics Sprint 2 — Testes Unitários para Tools
Execute com: pytest tests/unit/test_tools.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from src.tools.tools import (
    consultar_historico_paciente,
    verificar_interacoes_medicamentosas,
    agendar_teleconsulta,
    buscar_base_conhecimento,
    executar_tool,
)


# ─────────────────────────────────────────────
# consultar_historico_paciente
# ─────────────────────────────────────────────

class TestConsultarHistoricoPaciente:
    def test_retorna_paciente_existente(self):
        result = consultar_historico_paciente("CP205837")
        assert result["nome"] == "Maria Souza"
        assert result["idade"] == 34
        assert "Losartana 50mg" in result["medicamentos_em_uso"]

    def test_retorna_fallback_para_id_desconhecido(self):
        result = consultar_historico_paciente("DESCONHECIDO")
        assert "nome" in result
        assert "alergias" in result
        assert "medicamentos_em_uso" in result

    def test_estrutura_completa(self):
        result = consultar_historico_paciente("CP205837")
        campos_obrigatorios = [
            "patient_id", "nome", "idade", "alergias",
            "condicoes_preexistentes", "medicamentos_em_uso", "ultimos_atendimentos"
        ]
        for campo in campos_obrigatorios:
            assert campo in result, f"Campo '{campo}' ausente"

    def test_ultimos_atendimentos_e_lista(self):
        result = consultar_historico_paciente("CP205837")
        assert isinstance(result["ultimos_atendimentos"], list)
        assert len(result["ultimos_atendimentos"]) > 0


# ─────────────────────────────────────────────
# verificar_interacoes_medicamentosas
# ─────────────────────────────────────────────

class TestVerificarInteracoes:
    def test_detecta_interacao_ibuprofeno_losartana(self):
        result = verificar_interacoes_medicamentosas(["Ibuprofeno", "Losartana"])
        assert result["status"] == "alerta"
        assert len(result["interacoes_encontradas"]) > 0

    def test_sem_interacao_retorna_seguro(self):
        result = verificar_interacoes_medicamentosas(["Paracetamol", "Vitamina C"])
        assert result["status"] == "seguro"
        assert result["total_interacoes"] == 0

    def test_case_insensitive(self):
        result = verificar_interacoes_medicamentosas(["IBUPROFENO", "losartana"])
        assert result["status"] == "alerta"

    def test_medicamento_unico_sem_interacao(self):
        result = verificar_interacoes_medicamentosas(["Omeprazol"])
        assert result["total_interacoes"] == 0

    def test_estrutura_interacao(self):
        result = verificar_interacoes_medicamentosas(["Ibuprofeno", "Losartana"])
        interacao = result["interacoes_encontradas"][0]
        assert "medicamento_1" in interacao
        assert "medicamento_2" in interacao
        assert "gravidade" in interacao
        assert "descricao" in interacao


# ─────────────────────────────────────────────
# agendar_teleconsulta
# ─────────────────────────────────────────────

class TestAgendarTeleconsulta:
    def test_agendamento_normal(self):
        result = agendar_teleconsulta("CP205837", "Clínico Geral", "normal")
        assert result["status"] == "confirmado"
        assert "protocolo" in result
        assert result["especialidade"] == "Clínico Geral"

    def test_agendamento_urgente(self):
        result = agendar_teleconsulta("CP205837", "Cardiologia", "urgente")
        assert result["status"] == "confirmado"
        assert result["prioridade"] == "urgente"
        assert "hoje" in result["horario"].lower() or "urgente" in result["horario"].lower()

    def test_protocolo_unico(self):
        r1 = agendar_teleconsulta("CP205837", "Clínico Geral", "normal")
        r2 = agendar_teleconsulta("CP205837", "Clínico Geral", "normal")
        assert r1["protocolo"] != r2["protocolo"]

    def test_link_teleconsulta_presente(self):
        result = agendar_teleconsulta("CP205837", "Psiquiatria", "urgente")
        assert "link_teleconsulta" in result
        assert "blua.careplus.com.br" in result["link_teleconsulta"]

    def test_data_preferencial_respeitada(self):
        result = agendar_teleconsulta("CP205837", "Neurologia", "normal", "2026-06-01")
        assert result["data_agendada"] == "2026-06-01"


# ─────────────────────────────────────────────
# buscar_base_conhecimento
# ─────────────────────────────────────────────

class TestBuscarBaseConhecimento:
    def test_retorna_docs_para_cefaleia(self):
        result = buscar_base_conhecimento("dor de cabeça cefaleia")
        assert len(result["documentos"]) > 0

    def test_retorna_docs_para_dor_no_peito(self):
        result = buscar_base_conhecimento("dor no peito falta de ar")
        assert len(result["documentos"]) > 0

    def test_score_entre_0_e_1(self):
        result = buscar_base_conhecimento("febre criança")
        for doc in result["documentos"]:
            assert 0 <= doc["score_relevancia"] <= 1

    def test_resposta_generica_para_query_desconhecida(self):
        result = buscar_base_conhecimento("assunto completamente irrelevante")
        assert len(result["documentos"]) > 0  # retorna doc genérico

    def test_top_k_respeitado(self):
        result = buscar_base_conhecimento("ibuprofeno pressão", top_k=2)
        assert len(result["documentos"]) <= 2

    def test_estrutura_documento(self):
        result = buscar_base_conhecimento("cefaleia")
        doc = result["documentos"][0]
        campos = ["id", "titulo", "fonte", "trecho", "score_relevancia"]
        for campo in campos:
            assert campo in doc, f"Campo '{campo}' ausente"


# ─────────────────────────────────────────────
# executar_tool (dispatcher)
# ─────────────────────────────────────────────

class TestExecutarTool:
    def test_dispatcha_historico_corretamente(self):
        result = executar_tool("consultar_historico_paciente", {"patient_id": "CP205837"})
        assert "nome" in result

    def test_tool_desconhecida_retorna_erro(self):
        result = executar_tool("tool_inexistente", {})
        assert result["status"] == "erro"

    def test_parametros_incorretos_retornam_erro(self):
        result = executar_tool("consultar_historico_paciente", {})  # falta patient_id
        assert "erro" in result or "status" in result
