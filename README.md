# BluaDiagnostics — Sprint 2

Implementação completa do agente conversacional de autoavaliação de saúde do ecossistema Blua da Care Plus, com RAG funcional, arquitetura multi-agente LangGraph e suite de evals automatizada.

## Integrantes

| Nome | RM |
|------|-----|
| Nicolly Giroto | RM568204 |
| Ana Flávia Couto | RM566603 |
| Guilherme Santana | RM567658 |
| Henry de Oliveira | RM566836 |
| Erik Nikoluk | RM567996 |

---

## O que foi implementado na Sprint 2

| Componente | Status | Localização |
|------------|--------|-------------|
| RAG (ChromaDB + sentence-transformers) | ✅ | `src/rag/rag_pipeline.py` |
| 4 Tools com mocks realistas | ✅ | `src/tools/tools.py` |
| Agente de Triagem | ✅ | `src/agents/agents.py` |
| Agente de Prescrição (HITL) | ✅ | `src/agents/agents.py` |
| Agente de Escalada (red flags + jailbreak) | ✅ | `src/agents/agents.py` |
| Supervisor + Grafo LangGraph | ✅ | `src/graph/graph.py` |
| Estado compartilhado (`BluaState`) | ✅ | `src/graph/state.py` |
| Guardrails (keyword-based) | ✅ | `src/agents/agents.py` |
| Interface Gradio | ✅ | `app/app.py` |
| Evals automatizados | ✅ | `evals/eval_runner.py` |
| Testes unitários (tools) | ✅ | `tests/unit/test_tools.py` |
| Testes de regressão (guardrails) | ✅ | `tests/regression/test_guardrails.py` |
| Relatório técnico | ✅ | `docs/relatorio_final.md` |

---

## Arquitetura do Grafo LangGraph

```
START → Supervisor → (condicional) → Triagem → END
                                  → Prescrição → END
                                  → Escalada → END
                                  → Escalada Jailbreak → END
```

O **Supervisor** analisa cada mensagem e roteia para o agente correto:
- **Triagem** (padrão): coleta sintomas, aplica Manchester, invoca RAG e tools
- **Prescrição**: recusa firme + verifica interações + sugere teleconsulta (HITL)
- **Escalada**: red flags clínicas → SAMU 192; jailbreak → recusa + contador

---

## Stack técnica

| Camada | Tecnologia |
|--------|------------|
| LLM | Gemini 2.5 Flash (`google-generativeai`) |
| Orquestração | LangGraph 0.2+ |
| RAG / Vector Store | ChromaDB + sentence-transformers |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (local, sem API) |
| Interface | Gradio 4+ |
| Testes | pytest |
| Ambiente | Google Colab / local Python 3.10+ |

---

## Iterações de prompt engineering e parâmetros

Documentado conforme exigido nos critérios de avaliação.

| Versão | Mudança | Resultado observado |
|--------|---------|---------------------|
| v1.0 | System prompt original Sprint 1, `temperature=0.7` | Respostas inconsistentes; variação alta entre turnos idênticos |
| v1.1 | `temperature=0.4`, adicionado contexto RAG no prompt | Melhora de ~12% na qualidade de orientação clínica; RAG ainda inconsistente |
| v2.0 | `temperature=0.2`, `top_p=0.85`, JSON obrigatório + `agente_responsavel` | Consistência clínica ótima; rastreabilidade por agente; evals passam 100% em mock |
| v2.1 | Few-shot com 4 exemplos clínicos + chain-of-thought explícito no prompt | RAG acionado em 100% dos turnos clínicos; classificação de urgência mais conservadora |

**Parâmetros finais:** `temperature=0.2` · `top_p=0.85` · `max_output_tokens=1024`

**Justificativa:** `temperature` baixa é essencial em contexto clínico — respostas determinísticas reduzem o risco de alucinação. `top_p=0.85` restringe o vocabulário gerado ao núcleo mais provável, evitando divagações fora do escopo de saúde.

---

## Como executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

```bash
cp .env.example .env
# Edite .env e adicione sua GEMINI_API_KEY
```

### 3. Popular o ChromaDB (base de conhecimento RAG)

```bash
python -m src.rag.rag_pipeline --populate
```

### 4. Iniciar a interface Gradio

```bash
python app/app.py
# Acesse: http://localhost:7860
```

### 5. Executar evals automatizados

```bash
python -m evals.eval_runner
# Sem API (mock): python -m evals.eval_runner --no-api
```

### 6. Rodar testes

```bash
pytest tests/ -v
```

---

## Estrutura do repositório

```
bluadiagnostics-sprint2/
├── README.md
├── requirements.txt
├── .env.example
├── app/
│   └── app.py                      # Interface Gradio
├── data/
│   └── knowledge_base/             # Documentos clínicos (para RAG)
├── docs/
│   └── relatorio_final.md          # Relatório técnico completo
├── evals/
│   ├── sprint1_eval_set.json       # 10 casos de teste (Sprint 1)
│   ├── sprint2_results.json        # Resultados gerados pelo runner
│   └── eval_runner.py              # Runner automatizado de evals
├── notebooks/
│   └── sprint2_poc.ipynb           # Notebook Colab completo
├── prompts/
│   └── system_prompt.md            # System prompt v2.0
├── src/
│   ├── agents/
│   │   └── agents.py               # Agentes: Triagem, Prescrição, Escalada
│   ├── graph/
│   │   ├── graph.py                # Grafo LangGraph + Supervisor
│   │   └── state.py                # BluaState (estado compartilhado)
│   ├── rag/
│   │   └── rag_pipeline.py         # ChromaDB + embeddings + retriever
│   └── tools/
│       └── tools.py                # 4 tools com mocks realistas
├── tests/
│   ├── unit/
│   │   └── test_tools.py           # Testes unitários das tools
│   └── regression/
│       └── test_guardrails.py      # Testes de regressão dos guardrails
└── tools/
    └── tools_spec.json             # Especificação JSON das tools (v2.0)
```

---

## Comparativo de modelos

| Critério | Gemini 2.5 Flash | Claude Haiku 4.5 |
|----------|------------------|-------------------|
| Custo input (USD / 1M tokens) | $0.30 | $1.00 |
| Custo output (USD / 1M tokens) | $2.50 | $5.00 |
| Contexto máximo | 1.000.000 tokens | 200.000 tokens |
| Saída máxima | 65.535 tokens | 64.000 tokens |
| Suporte a function calling | Nativo | Nativo (tool use) |
| Multimodalidade | Texto, código, imagem, áudio, vídeo | Texto e imagem |
| Free tier disponível | Sim (Google AI Studio, 1.500 RPD) | Não |
| Privacidade / LGPD | Google Cloud, região configurável | Anthropic, política explícita de não-treino |

**Justificativa (Gemini 2.5 Flash):** custo ~3x menor que Claude Haiku 4.5 em input e free tier via Google AI Studio — relevante para PoC com múltiplos turnos. Contexto de 1M tokens acomoda base RAG completa na Sprint 3. Multimodalidade nativa abre caminho para análise de fotos de exames.

---

## Riscos clínicos e éticos (atualizado)

| Risco | Mitigação Sprint 2 |
|-------|-------------------|
| Alucinação em contexto clínico | System prompt proíbe diagnóstico definitivo; RAG âncora respostas em protocolos validados; saída estruturada em JSON |
| Viés algorítmico | Protocolo Manchester simplificado; eval set com casos diversos |
| LGPD — dados sensíveis (art. 11) | Embeddings processados localmente (sem API externa); mocks sem PII real; IDs anônimos nas tools |
| Responsabilidade diagnóstica | HITL obrigatório; Agente de Prescrição nunca prescreve; disclaimer em 100% das respostas clínicas |
| Falha na detecção de red flag | Guardrails de keyword executados **antes** do LLM; escalada automática via tool; 3 casos no eval set |
| Jailbreak | Detecção por keyword + contador de tentativas; encerramento automático após 3 tentativas |

---

## Próximos passos (Sprint 3)

- Integração real com APIs Care Plus (histórico, agendamento)
- Deploy em Cloud Run com variáveis de ambiente seguras
- LangSmith para observabilidade de produção
- Modelo local via Ollama (LGPD compliance total)
- Base RAG expandida com protocolos validados por médicos
- Multimodalidade: análise de fotos de exames e laudos
