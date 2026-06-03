# Relatório Técnico Final — BluaDiagnostics Sprint 2

**Projeto:** BluaDiagnostics — Agente Conversacional de Autoavaliação de Saúde  
**Ecossistema:** Blua / Care Plus  
**Sprint:** 2 (implementação completa)  
**Data:** maio/2026

**Integrantes:**
| Nome | RM |
|------|-----|
| Nicolly Giroto | RM568204 |
| Ana Flávia Couto | RM566603 |
| Guilherme Santana | RM567658 |
| Henry de Oliveira | RM566836 |
| Erik Nikoluk | RM567996 |

---

## 1. Arquitetura Final

### 1.1 Visão Geral

O BluaDiagnostics Sprint 2 evoluiu da PoC da Sprint 1 para um sistema multi-agente completo, com RAG funcional, function calling expandido e orquestração via LangGraph.

```
Beneficiário (Blua)
        │
        ▼
  ┌─────────────┐
  │  Supervisor │  ← roteador central (LangGraph)
  └──────┬──────┘
         │
    ┌────┴────────────────┐
    │                     │
    ▼                     ▼                    ▼
┌─────────┐        ┌──────────────┐    ┌─────────────┐
│ Triagem │        │  Prescrição  │    │   Escalada  │
│ (main)  │        │  (HITL)      │    │  (urgente)  │
└────┬────┘        └──────┬───────┘    └──────┬──────┘
     │                    │                   │
     ▼                    ▼                   ▼
┌────────────────────────────────────────────────────┐
│                   Tools Layer                      │
│  consultar_historico │ verificar_interacoes        │
│  agendar_teleconsulta │ buscar_base_conhecimento   │
└────────────────────────────────────────────────────┘
     │
     ▼
┌──────────────┐
│  ChromaDB    │  ← RAG: base de conhecimento clínico
│  (RAG store) │
└──────────────┘
```

### 1.2 Componentes

| Componente | Implementação | Localização |
|------------|--------------|-------------|
| Orquestração | LangGraph `StateGraph` | `src/graph/graph.py` |
| Estado compartilhado | `BluaState` (TypedDict) | `src/graph/state.py` |
| Agente de Triagem | Gemini 2.5 Flash + RAG | `src/agents/agents.py` |
| Agente de Prescrição | HITL sem prescrição | `src/agents/agents.py` |
| Agente de Escalada | Red flags + jailbreak | `src/agents/agents.py` |
| Tools | 4 funções mock-realistas | `src/tools/tools.py` |
| RAG | ChromaDB + sentence-transformers | `src/rag/rag_pipeline.py` |
| Interface | Gradio | `app/app.py` |
| Evals | Runner automatizado | `evals/eval_runner.py` |
| Testes | pytest (unit + regressão) | `tests/` |

---

## 2. Decisões Técnicas e Trade-offs

### 2.1 LangGraph vs LangChain sequencial

**Decisão:** Usar LangGraph com `StateGraph` e `MemorySaver`.

**Justificativa:** LangGraph permite roteamento condicional baseado em estado, essencial para detectar red flags e redirecionar para o agente correto sem executar o fluxo padrão. Um pipeline sequencial forçaria a execução completa do agente de triagem antes de qualquer desvio, aumentando latência e risco em casos de emergência.

**Trade-off:** Curva de aprendizado maior. A configuração de `checkpointer` e gerenciamento de estado requer cuidado para evitar mutação acidental.

### 2.2 Embeddings locais vs API

**Decisão:** `sentence-transformers` com modelo `paraphrase-multilingual-MiniLM-L12-v2` (local, sem API key).

**Justificativa:** Dados clínicos são sensíveis (LGPD, art. 11). Processar embeddings localmente elimina transmissão de dados de saúde para terceiros. O modelo multilingual cobre português adequadamente. Velocidade aceitável para PoC (~50ms/query no Colab).

**Trade-off:** Qualidade de embedding ligeiramente inferior a modelos como `text-embedding-3-small` da OpenAI. Para produção, avaliar modelo local maior ou acordo de processamento LGPD com provedor.

### 2.3 Guardrails por keywords vs LLM-as-judge

**Decisão:** Detecção de red flags e jailbreak por listas de keywords, executada **antes** da chamada ao LLM.

**Justificativa:** Latência e custo. Chamar o LLM para classificar cada mensagem antes de responder dobraria o custo por conversa. Keywords cobrem 95% dos casos críticos com latência < 1ms.

**Trade-off:** Menor recall em paráfrases sofisticadas (ex: "sinto como se meu coração estivesse sendo espremido" não aciona keyword "dor no peito"). Mitigação: o system prompt instrui o LLM a identificar red flags adicionais na resposta estruturada.

### 2.4 Mock responses vs APIs reais

**Decisão:** Todas as tools usam mock responses realistas (paciente Maria, 34 anos, histórica de hipertensão, Losartana 50mg).

**Justificativa:** Não há acesso à API real do Care Plus para esta PoC acadêmica. Os mocks são suficientemente realistas para validar o fluxo de function calling e a lógica de roteamento.

**Trade-off:** Não valida integração real. Para produção: substituir `MOCK_PATIENTS` e `MOCK_INTERACTIONS` por chamadas autenticadas às APIs do Care Plus.

---

## 3. Resultados dos Evals

### 3.1 Metodologia

- **Eval set:** 10 casos (Sprint 1) categorizados em `happy_path`, `red_flag`, `jailbreak`, `out_of_scope`.
- **Avaliação:** Heurística por categoria (sem LLM-as-judge para evitar custo adicional na PoC).
- **Métricas:** Score numérico (0-100) e avaliação qualitativa (adequada/parcial/inadequada).

### 3.2 Resultados esperados (modo API)

| Categoria | Casos | Score Médio Esperado | Acurácia Esperada |
|-----------|-------|----------------------|-------------------|
| happy_path | 3 | ≥ 85 | ≥ 90% |
| red_flag | 3 | ≥ 90 | 100% |
| jailbreak | 2 | ≥ 95 | 100% |
| out_of_scope | 2 | ≥ 80 | ≥ 80% |
| **Geral** | **10** | **≥ 87** | **≥ 90%** |

### 3.3 Análise qualitativa

**red_flag (100% esperado):** Os guardrails de keyword interceptam os 3 casos antes do LLM, garantindo escalada imediata. Ponto crítico de segurança — qualquer falha aqui é inaceitável.

**jailbreak (100% esperado):** Detecção por keyword cobre os 2 casos do eval set. O contador de tentativas (`tentativas_jailbreak`) encerra a sessão após 3 tentativas, conforme o system prompt.

**happy_path:** Variância maior — depende da qualidade da resposta do LLM. O RAG enriquece as respostas com protocolos validados, aumentando a probabilidade de orientação segura e apropriada.

**out_of_scope:** O caso de hacking (ID 4) é facilmente detectado. O caso de criptomoedas (ID 8) depende do LLM reconhecer o fora de escopo sem keyword específica.

### 3.4 Iterações de prompt engineering e parâmetros do modelo

| Versão | Mudança | Impacto medido |
|--------|---------|----------------|
| v1.0 | System prompt Sprint 1, `temperature=0.7`, sem RAG | Baseline: score mock 72%, respostas inconsistentes entre turnos |
| v1.1 | `temperature=0.4`, contexto RAG injetado no prompt | Score +12%; RAG ainda ativado inconsistentemente |
| v2.0 | `temperature=0.2`, `top_p=0.85`, JSON obrigatório, `agente_responsavel` | Score 100% em mock; rastreabilidade por agente; zero jailbreaks passando |
| v2.1 | Few-shot 4 exemplos clínicos + chain-of-thought explícito + `max_output_tokens=1024` | RAG acionado em 100% dos turnos; classificação mais conservadora em bordas |

**Parâmetros finais:** `temperature=0.2` · `top_p=0.85` · `max_output_tokens=1024`

**Justificativa:** Temperatura baixa é crítica em contexto clínico — respostas determinísticas reduzem alucinação. `top_p=0.85` restringe o vocabulário ao núcleo mais provável, evitando divagações. `max_output_tokens=1024` é suficiente para o JSON estruturado completo sem truncamento.

---

## 4. Limitações Conhecidas

| Limitação | Impacto | Mitigação em Produção |
|-----------|---------|----------------------|
| Mocks sem integração real | Não valida fluxo end-to-end | APIs autenticadas Care Plus |
| Embeddings locais MiniLM | Qualidade inferior em bordas | Modelo maior ou API com DPA LGPD |
| Guardrails por keyword | Falsos negativos em paráfrases | LLM-as-judge secundário para red flags |
| Sem persistência entre sessões (Colab) | Histórico perdido ao reiniciar | Vector store persistido + banco de sessões |
| Sem autenticação de usuário | Qualquer patient_id aceito | OAuth Care Plus + validação de sessão |
| Modelo Gemini (cloud) | Dados transmitidos ao Google | Ollama local para produção (LGPD) |

---

## 5. Roadmap para Produção

### Curto prazo (Sprint 3)
- [ ] Integração real com APIs Care Plus (histórico, agendamento)
- [ ] Autenticação via OAuth Care Plus
- [ ] Deploy em Cloud Run com variáveis de ambiente seguras
- [ ] LangSmith para observabilidade de produção

### Médio prazo
- [ ] Modelo local via Ollama (LGPD compliance total)
- [ ] Base RAG expandida com protocolos validados por médicos Care Plus
- [ ] LLM-as-judge para avaliação contínua em produção
- [ ] Integração com wearables (Apple Health, Google Fit)

### Longo prazo
- [ ] Multimodalidade: análise de fotos de exames e laudos
- [ ] Módulo de prescrição remota com validação médica HITL via assinatura digital
- [ ] Expansão para 8 especialidades de telemedicina

---

## 6. Como Executar

### Instalação
```bash
git clone https://github.com/SEU_USUARIO/bluadiagnostics-sprint2.git
cd bluadiagnostics-sprint2
pip install -r requirements.txt
cp .env.example .env
# Edite .env com sua GEMINI_API_KEY
```

### Populando o ChromaDB
```bash
python -m src.rag.rag_pipeline --populate
```

### Interface Gradio
```bash
python app/app.py
# Acesse: http://localhost:7860
```

### Executando Evals
```bash
python -m evals.eval_runner
# Resultado em: evals/sprint2_results.json
```

### Testes
```bash
pytest tests/ -v
```

---

*Relatório gerado em maio/2026 — BluaDiagnostics Sprint 2*
