# EDGV RAG Agent - Assistente Geoespacial Local

Este projeto implementa um **Agente Inteligente RAG (Retrieval-Augmented Generation)** capaz de entender e responder perguntas sobre a norma técnica **EDGV 3.0 Topo** (Estrutura de Dados Geoespaciais Vetoriais).

O sistema opera **100% localmente**, sem custos de API, utilizando modelos Open Source.

## 🏗️ Arquitetura

O projeto segue uma arquitetura modular baseada nos princípios de RAG:

1.  **Ingestão (`src/ingestion.py`)**:
    *   Lê o arquivo mestre JSON da EDGV.
    *   Transforma definições de *Classes* e *Domínios* em documentos de texto enriquecidos semanticamente.

2.  **Memória Vetorial (`src/memory.py`)**:
    *   Usa **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) para converter texto em vetores.
    *   Armazena os vetores no **ChromaDB** (banco vetorial local persistente).

3.  **Agente Inteligente (`src/agent.py`)**:
    *   Recebe a pergunta do usuário.
    *   Busca os trechos mais relevantes na memória (Retrieval).
    *   Envia a pergunta + contexto para o **Ollama** (LLM Local) gerar a resposta final.

## 🚀 Como Executar

### Pré-requisitos
1.  **Python 3.11** recomendado.
2.  **Ollama** instalado e rodando.
    *   Baixe o modelo Llama 3: `ollama pull llama3`

### Instalação

1.  Clone o repositório.
2.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```

### Uso

Para iniciar o agente interativo:

```bash
python main.py
```

Se for a primeira execução ou se o JSON mudar, force a reindexação:

```bash
python main.py --reindex
```

Você também pode especificar outro modelo do Ollama (ex: mistral):

```bash
python main.py --model mistral
```

## � Estrutura do Projeto

```
pj-converter/
├── data/               # Banco de dados vetorial (gerado automaticamente)
├── src/                # Código fonte
│   ├── agent.py        # Lógica do Agente e LLM
│   ├── ingestion.py    # Processamento do JSON
│   └── memory.py       # Gerenciamento do ChromaDB
├── main.py             # Ponto de entrada (CLI)
├── requirements.txt    # Dependências Python
└── README.md           # Este arquivo
```

## 🛠️ Tecnologias
- **LangChain**: Framework de orquestração de IA.
- **ChromaDB**: Banco de dados vetorial open source.
- **Ollama**: Runtime para rodar LLMs locais.
- **HuggingFace**: Modelos de embeddings.

## 🧩 Compatibilidade e Versões
- Testado com **Python 3.11.9**.
- Dependências principais:
  - langchain, langchain-core, langchain-community, langchain-huggingface
  - chromadb
  - sentence-transformers
  - pydantic (>= 2)
- Observações:
  - O projeto usa os namespaces novos do LangChain (`langchain_core`, `langchain_community`), compatíveis com Pydantic v2.
  - O ChromaDB persistente é gerado em `./data/chroma_db`; este diretório é ignorado no versionamento.
  - Para desempenho, recomenda-se GPU para `sentence-transformers`, mas CPU funciona.

## 📦 Versionamento Git
1. Inicialize o repositório:
   ```bash
   git init
   git add .
   git commit -m "feat: agente RAG EDGV, ingestão e memória vetorial"
   ```
2. Configure o remoto e faça push:
   ```bash
   git remote add origin <URL_DO_SEU_REPO>
   git push -u origin main
   ```
3. Estrutura ignorada pelo Git:
   - `.venv/` (ambiente virtual)
   - `data/` (banco vetorial ChromaDB)
   - caches temporários e artefatos de build

## 🔍 Verificação Rápida
Para validar a ingestão e indexação sem iniciar o modo interativo:
```bash
python -c "import sys, os; sys.path.append(os.getcwd()); from src.ingestion import EDGVIngestor; from src.memory import VectorMemory; ing=EDGVIngestor('master_file_300_topo_14.json'); docs=ing.get_all_documents(); print('DOCS', len(docs)); mem=VectorMemory(); mem.load_or_create(docs); print('INDEX OK')"
```
