# Local Multi-Layer RAG System

![Python](https://img.shields.io/badge/python-3.13%2B-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20local-black)
[![Licença MIT](https://img.shields.io/badge/licença-MIT-green)](LICENSE)

**Sistema RAG 100% local para consultar a documentação e o código da sua
empresa sem mandar nada para a nuvem.** Indexa três domínios separados —
documentação do usuário, código/wikis técnicas (PHP/Python/JavaScript) e
tickets de suporte — com busca híbrida (BM25 + vetorial) e geração via
[Ollama](https://ollama.com) na própria máquina.

Projeto construído para aprendizado e uso real: cada decisão (chunking por
linguagem, roteamento por domínio, API somente de recuperação) está
documentada abaixo e coberta por testes.

![Busca híbrida local via API, retornando trechos do manual e de um ticket de suporte (dados de demonstração)](docs/assets/local-rag-system.png)

## Destaques

- **Chunking que respeita código** — Python dividido pela AST (`def`/`class`,
  com sub-divisão sem perder linhas), PHP por blocos `<?php`, JavaScript por
  separadores de declaração; Markdown e PDF com overlap.
- **Busca híbrida** — embeddings `bge-m3` (`sentence-transformers`) combinados
  com BM25, com pré-filtro por metadados e ingestão incremental.
- **Roteamento por domínio** — a consulta é direcionada automaticamente
  (user/tech/support) por keywords, ou você força o filtro.
- **API REST somente de recuperação** — `POST /api/search` devolve os chunks
  sem chamar o LLM: continua no ar com o Ollama desligado e nunca faz fallback
  silencioso para geração.
- **CLI completa** — ingestão, consulta única, REPL interativo com troca de
  modelo/domínio e integração com clipboard (montar o prompt e colar em
  qualquer LLM, se preferir).

## Arquitetura

```mermaid
flowchart LR
    subgraph Fontes
        U[data/raw/user<br/>docs do usuário]
        T[data/raw/tech<br/>código PHP/Py/JS · wikis]
        S[data/raw/support<br/>tickets]
    end
    U --> ING[Ingestão<br/>chunkers por linguagem]
    T --> ING
    S --> ING
    ING --> IDX[(Índice local<br/>bge-m3 + BM25)]
    Q[Consulta] --> ROUTER[Roteador de domínio<br/>keywords]
    ROUTER --> RET[Busca híbrida<br/>pré-filtro por metadados]
    IDX --> RET
    RET --> CLI[CLI / REPL]
    RET --> API[API REST<br/>somente recuperação]
    CLI --> OLL[Ollama local<br/>geração com fontes]
```

## Decisões de engenharia

- **Domínios separados desde a ingestão** (`user`/`tech`/`support`): a mesma
  pergunta ("como altero a senha?") tem respostas diferentes para usuário final
  e para suporte — misturar tudo num índice só degrada as duas.
- **Chunk de código por estrutura, não por tamanho**: cortar uma função no meio
  destrói o contexto que o embedding precisa capturar; por isso AST no Python
  e blocos naturais nas outras linguagens, ignorando `vendor/`,
  `node_modules/`, builds e bundles minificados.
- **Recuperação e geração desacopladas**: a API é *retrieval-only* por
  especificação (REQ-F08) — quem consome decide o que fazer com os chunks, e a
  busca pode ser testada e medida sem LLM no caminho.
- **Tudo local, inclusive o modelo**: embeddings e geração rodam na máquina;
  o custo é RAM/disco, o ganho é privacidade e zero custo por consulta.

## Requisitos

- Python 3.13+
- [Ollama](https://ollama.com) com um modelo baixado (ex.: `ollama pull llama3.2`)

O modelo de embedding `bge-m3` é baixado automaticamente no primeiro `ingest`.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
mkdir data/raw/user data/raw/tech data/raw/support data/processed data/vector_db
```

## Uso

### 1. Coloque os documentos em `data/raw/`

```text
data/raw/
├── user/       # PDFs e .md de documentação do usuário
├── tech/       # Código PHP/Python/JS e wikis técnicas (.md)
└── support/    # Tickets de suporte (.pdf, .md)
```

Formatos suportados: `.md`, `.pdf`, `.php`, `.py`, `.js`.

### 2. Ingestão

```bash
python main.py ingest
```

Processa, chunkifica e indexa todos os documentos (incremental: só o que mudou
é reprocessado).

### 3. Consultas

```bash
python main.py chat                                   # REPL interativo
python main.py query "Como alterar a senha?"
python main.py query "Função de login no PHP" --doc-type tech
python main.py query "O que esse código faz?" --paste  # clipboard como contexto
python main.py query "Explique isso" --clipboard      # só monta o prompt e copia
```

Comandos do REPL: `/help`, `/clear`, `/model [nome]`, `/doc-type [auto|user|tech|support]`,
`/paste [query]`, `/clip [query]`, `/quit`, `/reset` (libera RAM e apaga o índice).

### 4. API REST (busca)

```bash
python main.py serve    # http://127.0.0.1:8000 · Swagger em /docs
```

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Status do índice (carregado? nº de chunks) |
| `POST` | `/api/search` | Busca híbrida; retorna chunks recuperados (sem LLM) |

```bash
curl -s -X POST http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"Função de login no PHP","doc_type":"tech","top_k":10}'
```

Sem índice (`data/vector_db/`), a API responde `503` — rode `ingest` primeiro.
Query vazia responde `422`.

## Estrutura

```text
src/
├── models.py              # Contrato DocumentChunk
├── ingestion/
│   ├── chunkers.py        # Chunkers: PHP, Python (AST), JS, Markdown, PDF
│   └── pipeline.py        # Orquestrador de ingestão (incremental)
├── retrieval/
│   ├── vector_store.py    # Busca híbrida (bge-m3 + BM25)
│   └── router.py          # Roteamento por keywords
├── generation/
│   ├── prompts.py         # Templates de prompt por domínio
│   └── llm_client.py      # Cliente Ollama (HTTP + streaming)
├── cli/repl.py            # Modo interativo (prompt_toolkit + rich)
├── clipboard/loader.py    # Leitura e chunk do clipboard
└── api/                   # FastAPI: app, service, schemas, config
```

## Testes

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

A suíte cobre chunking (incl. fronteiras de AST), recuperação, ingestão
incremental e a API — incluindo a garantia de que a API permanece
somente-recuperação.

## Configuração

Edite `config.yaml` para modelo de embedding, modelo LLM, `top_k` e o bloco
`server` (host/porta padrão da API, sobrescritos por `--host`/`--port`).

## Limitações atuais e próximos passos

- Sem CI ainda e dependências via `requirements.txt` (migrar para
  `pyproject.toml` + `uv` está no roadmap).
- Qualidade de recuperação ainda não medida com um conjunto de avaliação
  (recall@k) — hoje a validação é por testes e uso.
- Roteamento de domínio por keywords; um classificador leve pode melhorar os
  casos ambíguos.
- Ingestão pensada para um operador local; sem autenticação na API (rode em
  loopback).

## Licença

MIT.
