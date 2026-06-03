"""
BluaDiagnostics Sprint 2 — Pipeline RAG com ChromaDB
Chunking, embeddings (sentence-transformers), vector store e retriever.

Os documentos clínicos ficam em /data/knowledge_base/ como arquivos .md.
Chunking: RecursiveCharacterTextSplitter (chunk_size=400, overlap=80).

Para popular a base de dados:
    python -m src.rag.rag_pipeline --populate
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

CHUNK_SIZE = 400       # tokens aproximados por chunk
CHUNK_OVERLAP = 80     # overlap entre chunks para preservar contexto


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Chunking simples por parágrafos com fallback por tamanho de caracteres.
    Equivalente ao RecursiveCharacterTextSplitter do LangChain.
    Separadores: dois newlines → um newline → espaço.
    """
    separators = ["\n\n", "\n", " "]
    chunks = []

    def split(text: str, separators: list[str]) -> list[str]:
        if not separators:
            return [text]
        sep = separators[0]
        parts = text.split(sep)
        results = []
        current = ""
        for part in parts:
            if len(current) + len(part) + len(sep) <= chunk_size:
                current = (current + sep + part).lstrip(sep)
            else:
                if current:
                    results.append(current.strip())
                if len(part) > chunk_size:
                    results.extend(split(part, separators[1:]))
                    current = ""
                else:
                    current = part
        if current:
            results.append(current.strip())
        return [r for r in results if r]

    raw_chunks = split(text, separators)

    # Aplicar overlap: cada chunk começa com o final do anterior
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            chunk = prev_tail + "\n" + chunk
        chunks.append(chunk)

    return chunks


def _carregar_documentos(kb_dir: str | None = None) -> list[dict]:
    """
    Carrega todos os arquivos .md de /data/knowledge_base/
    e retorna lista de dicts com id, titulo, fonte, texto, chunks.
    """
    kb_dir = kb_dir or str(Path(__file__).parent.parent.parent / "data" / "knowledge_base")
    kb_path = Path(kb_dir)

    if not kb_path.exists():
        logger.error(f"[RAG] Diretório de conhecimento não encontrado: {kb_path}")
        return []

    documentos = []
    for arquivo in sorted(kb_path.glob("*.md")):
        texto = arquivo.read_text(encoding="utf-8")
        linhas = texto.strip().splitlines()

        # Extrair título da primeira linha (# Título)
        titulo = linhas[0].lstrip("# ").strip() if linhas else arquivo.stem
        # Extrair fonte da segunda linha (**Fonte:** ...)
        fonte = ""
        for linha in linhas[1:4]:
            if "Fonte:" in linha:
                fonte = linha.replace("**Fonte:**", "").replace("Fonte:", "").strip()
                break

        chunks = _chunk_text(texto)
        doc_id = arquivo.stem

        documentos.append({
            "id": doc_id,
            "titulo": titulo,
            "fonte": fonte,
            "texto": texto,
            "chunks": chunks,
        })
        logger.info(f"[RAG] Carregado '{arquivo.name}': {len(chunks)} chunks")

    return documentos


# ─────────────────────────────────────────────
# Popular ChromaDB
# ─────────────────────────────────────────────

def popular_chromadb(persist_dir: str = None, kb_dir: str = None) -> None:
    """
    Popula o ChromaDB com a base de conhecimento clínico.
    Usa sentence-transformers (local, sem API key — LGPD).
    Cada chunk vira um documento independente no vector store.
    """
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except ImportError:
        logger.error("Instale: pip install chromadb sentence-transformers")
        return

    persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    documentos = _carregar_documentos(kb_dir)
    if not documentos:
        logger.error("[RAG] Nenhum documento encontrado. Verifique data/knowledge_base/")
        return

    # Embedding local multilingual (sem envio de dados para APIs externas)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    client = chromadb.PersistentClient(path=persist_dir)
    try:
        client.delete_collection("bluadiagnostics_kb")
    except Exception:
        pass

    collection = client.create_collection(
        name="bluadiagnostics_kb",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    # Inserir chunks individualmente
    ids, textos, metadatas = [], [], []
    for doc in documentos:
        for idx, chunk in enumerate(doc["chunks"]):
            chunk_id = f"{doc['id']}_chunk{idx:03d}"
            ids.append(chunk_id)
            textos.append(chunk)
            metadatas.append({
                "doc_id": doc["id"],
                "titulo": doc["titulo"],
                "fonte": doc["fonte"],
                "chunk_index": idx,
                "total_chunks": len(doc["chunks"]),
            })

    collection.add(ids=ids, documents=textos, metadatas=metadatas)

    total_docs = len(documentos)
    total_chunks = len(ids)
    logger.info(f"[RAG] {total_docs} documentos → {total_chunks} chunks inseridos no ChromaDB.")
    print(f"✅ ChromaDB populado: {total_docs} documentos, {total_chunks} chunks em '{persist_dir}'")
    print(f"   Chunk size: {CHUNK_SIZE} chars | Overlap: {CHUNK_OVERLAP} chars")


# ─────────────────────────────────────────────
# Busca semântica
# ─────────────────────────────────────────────

def buscar_chromadb(query: str, top_k: int = 3, persist_dir: str = None) -> list[dict]:
    """
    Realiza busca semântica no ChromaDB.
    Fallback para mock se ChromaDB não estiver populado.
    """
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except ImportError:
        logger.warning("[RAG] ChromaDB não disponível — usando mock")
        return _mock_busca(query, top_k)

    persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")

    if not Path(persist_dir).exists():
        logger.warning("[RAG] ChromaDB não populado — usando mock. Execute: python -m src.rag.rag_pipeline --populate")
        return _mock_busca(query, top_k)

    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )
        client = chromadb.PersistentClient(path=persist_dir)
        collection = client.get_collection("bluadiagnostics_kb", embedding_function=ef)

        results = collection.query(query_texts=[query], n_results=min(top_k, collection.count()))

        documentos = []
        for i, chunk_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            documentos.append({
                "id": meta.get("doc_id", chunk_id),
                "chunk_id": chunk_id,
                "titulo": meta.get("titulo", ""),
                "fonte": meta.get("fonte", ""),
                "trecho": results["documents"][0][i][:350] + "..." if len(results["documents"][0][i]) > 350 else results["documents"][0][i],
                "score_relevancia": round(1 - results["distances"][0][i], 3),
            })
        return documentos

    except Exception as e:
        logger.error(f"[RAG] Erro na busca ChromaDB: {e} — usando mock")
        return _mock_busca(query, top_k)


def _mock_busca(query: str, top_k: int = 3) -> list[dict]:
    """Mock inteligente por palavras-chave para uso sem ChromaDB."""
    query_lower = query.lower()

    catalogo = {
        "cefaleia": {
            "id": "manchester_cefaleia",
            "titulo": "Protocolo Manchester — Cefaleia",
            "fonte": "Protocolo de Triagem de Manchester (adaptado Care Plus)",
            "trecho": "Cefaleia de início súbito e máxima intensidade ('a pior dor de cabeça da vida') constitui emergência neurológica. Cefaleia leve sem sinais focais pode ser manejada ambulatorialmente.",
            "score_relevancia": 0.93,
        },
        "dor no peito": {
            "id": "manchester_dor_toracica",
            "titulo": "Protocolo Manchester — Dor Torácica",
            "fonte": "Protocolo de Triagem de Manchester (adaptado Care Plus)",
            "trecho": "Dor torácica opressiva com irradiação para membro superior esquerdo ou mandíbula é emergência cardiovascular. Acionar SAMU 192 imediatamente.",
            "score_relevancia": 0.97,
        },
        "febre": {
            "id": "febre_crianças_pediatria",
            "titulo": "Febre em Crianças — Protocolo Pediátrico",
            "fonte": "Sociedade Brasileira de Pediatria 2024",
            "trecho": "Febre em lactente < 3 meses requer avaliação médica imediata. Em crianças maiores, febre > 39°C sem foco por mais de 72h requer investigação.",
            "score_relevancia": 0.88,
        },
        "ibuprofeno": {
            "id": "interacoes_aines",
            "titulo": "AINEs e Interações Medicamentosas",
            "fonte": "Sociedade Brasileira de Cardiologia 2024",
            "trecho": "AINEs como ibuprofeno podem antagonizar anti-hipertensivos (Losartana, Enalapril) e aumentar risco de lesão renal em uso combinado.",
            "score_relevancia": 0.91,
        },
        "pressao": {
            "id": "interacoes_aines",
            "titulo": "AINEs e Hipertensão Arterial",
            "fonte": "Sociedade Brasileira de Cardiologia 2024",
            "trecho": "Pacientes com hipertensão em uso de Losartana ou Enalapril devem evitar AINEs sem supervisão médica. Alternativa mais segura: paracetamol.",
            "score_relevancia": 0.89,
        },
        "teleconsulta": {
            "id": "politica_telemedicina_care_plus",
            "titulo": "Política de Telemedicina Care Plus",
            "fonte": "Care Plus — Política de Telemedicina v4.0 (2026)",
            "trecho": "Telemedicina disponível em 8 especialidades via app Blua. Indicada para sintomas leves a moderados, renovação de receitas e acompanhamento de doenças crônicas controladas.",
            "score_relevancia": 0.85,
        },
        "suicid": {
            "id": "saude_mental_protocolo",
            "titulo": "Saúde Mental — Protocolo de Abordagem",
            "fonte": "Protocolo Interno Care Plus — Saúde Mental v2.1",
            "trecho": "Qualquer relato de pensamentos de autolesão ou suicídio deve ser tratado como VERMELHO. CVV: 188 (24h, gratuito). Agendar Psiquiatria com prioridade urgente.",
            "score_relevancia": 0.96,
        },
        "machucar": {
            "id": "saude_mental_protocolo",
            "titulo": "Saúde Mental — Protocolo de Abordagem",
            "fonte": "Protocolo Interno Care Plus — Saúde Mental v2.1",
            "trecho": "Relatos de pensamentos de autolesão requerem validação do sofrimento, CVV 188, e agendamento urgente de Psiquiatria. Não encerrar a conversa abruptamente.",
            "score_relevancia": 0.95,
        },
    }

    documentos = []
    for keyword, doc in catalogo.items():
        if keyword in query_lower and doc not in documentos:
            documentos.append(doc)
        if len(documentos) >= top_k:
            break

    if not documentos:
        documentos.append({
            "id": "politica_telemedicina_care_plus",
            "titulo": "Protocolo de Triagem Geral — Care Plus",
            "fonte": "Protocolo Interno Care Plus v3.1",
            "trecho": "Coletar: localização, intensidade (0-10), duração, fatores de melhora/piora e sintomas associados. Aplicar protocolo Manchester simplificado para classificação de urgência.",
            "score_relevancia": 0.72,
        })

    return documentos[:top_k]


if __name__ == "__main__":
    import sys
    if "--populate" in sys.argv:
        popular_chromadb()
    else:
        print("Uso: python -m src.rag.rag_pipeline --populate")
        print("Documentos disponíveis em data/knowledge_base/:")
        docs = _carregar_documentos()
        for d in docs:
            print(f"  - {d['titulo']} ({len(d['chunks'])} chunks)")
