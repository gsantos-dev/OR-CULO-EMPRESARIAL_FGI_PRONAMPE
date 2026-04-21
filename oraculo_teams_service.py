import os
import time
import mlflow
from pathlib import Path
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter,PdfFormatOption
from docling.datamodel.base_models import InputFormat

load_dotenv()

llm = AzureChatOpenAI(
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_KEY"],
    temperature=0.2
)
print("LLM configurado!")
#llm.invoke('Oque é o bitcoin?')
#----------------------------------------------------------------
mlflow.set_tracking_uri("http://127.0.0.1:5000") # rodar no terminal mlflow ui --host 127.0.0.1 --port 5000
mlflow.set_experiment("oraculo-empresarial")
mlflow.langchain.autolog()
print("MLflow configurado!")

artifacts_path = Path(fr"C:\Users\{os.getlogin()}\Projects_Santander_OFC\docling\models")

pipeline_options = PdfPipelineOptions(artifacts_path=artifacts_path)
doc_converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)})

def normalize_text(text):
    try:
        return text.encode("latin1").decode("utf-8")
    except Exception as e:
        print(f'[WARNN] Encoding issue: {e}')
        return text

# Lista todos os PDFs
paths = list(Path("documents_pdf/").glob("*.pdf"))

for result in doc_converter.convert_all(paths):
    markdown_content = result.document.export_to_markdown()
    markdown_content = normalize_text(markdown_content)

    file_name = Path(result.input.file).stem
    save_as_dir = os.path.join("documents_markdown", f"{file_name}.md")

    with open(save_as_dir, "w", encoding="utf-8") as f:
        f.write(markdown_content)

    print(f"Arquivo salvo em: {save_as_dir}")
def converter_txt_para_md(folder_txt: str, folder_md: str):
    """Converte TXTs organizados para Markdown e salva na pasta de markdowns."""
    for file in os.listdir(folder_txt):
        if file.endswith(".txt"):
            txt_path = os.path.join(folder_txt, file)
            md_name  = file.replace(".txt", ".md")
            md_path  = os.path.join(folder_md, md_name)

            with open(txt_path, "r", encoding="utf-8") as f:
                conteudo = f.read()

            # Salva direto como .md, estrutura já está organizada
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(conteudo)

            print(f"Convertido: {file} --->  {md_name}")

converter_txt_para_md("./documents_txt", "./documents_markdown")

from langchain_community.document_loaders import TextLoader

folder_path = "./documents_markdown"

all_docs = []

for file in os.listdir(folder_path):
    if file.endswith(".md"):
        file_path=os.path.join(folder_path, file)

        loader = TextLoader(file_path,encoding='utf-8')
        docs=loader.load()

        for doc in docs:
            doc.metadata["source_file"] = file
            all_docs.append(doc)

        print(f"Total de documentos carregados: {len(all_docs)}")

from langchain_text_splitters import MarkdownHeaderTextSplitter

headers = [("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3")]

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)


chunks = []

for doc in all_docs:
    split = splitter.split_text(doc.page_content)

    for chunk in split:
        chunk.metadata.update(doc.metadata)

    chunks.extend(split)

print(f"Total de chuncks {len(chunks)}")

#print(all_docs)
#print(chuncks[20])

for doc in split:
    print(doc.page_content)
    print(doc.metadata)
    print('====================================')

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

char_splitter = RecursiveCharacterTextSplitter(
    chunk_size= 800,
    chunk_overlap=100
)

final_chunks = []

for chunk in chunks:
    header_parts = [
        chunk.metadata.get("Header_1", ""),
        chunk.metadata.get("Header_2", ""),
        chunk.metadata.get("Header_3", "")
    ]

    header_context = " > ".join(part for part in header_parts if part)

    splits = char_splitter.split_text(chunk.page_content)

    for text in splits:
        if header_context:
            enriched_text = header_context + "\n\n" + text
        else:
            enriched_text = text

        final_chunks.append(
            Document(
                page_content=enriched_text,
                metadata=chunk.metadata
            )
        )

print(f'Total de chunks finais {len(final_chunks)}')

for i in range(10):
    print('------')
    print(final_chunks[i])

import tiktoken_ext.openai_public
import inspect

print(dir(tiktoken_ext.openai_public))
# The encoder we want is cl100k_base, we see this as a possible function

print(inspect.getsource(tiktoken_ext.openai_public.cl100k_base))
# The URL should be in the load_tiktoken_bpe function call

import os

tiktoken_cache_dir = ""
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# validate
assert os.path.exists(os.path.join(tiktoken_cache_dir,"9b5ad71b2ce5302211f9c61530b329a4922fc6a4"))

import hashlib
blobpath = "your_blob_url_here"
cache_key = hashlib.sha1(blobpath.encode()).hexdigest()
print(cache_key)

from langchain_openai import AzureOpenAIEmbeddings

emb = AzureOpenAIEmbeddings(
    model="",
    deployment="",
    api_key="",
    azure_endpoint="",
    api_version=""
)

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

try:
    client.close()
except:
    pass

client = QdrantClient(
    path= "./qdrant_storage"
)

if not client.collection_exists("oraculo_empresarial"):
    client.create_collection(
    collection_name="oraculo_empresarial",
        vectors_config=VectorParams(
        size=3072,
        distance=Distance.COSINE
    )
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name="oraculo_empresarial",
    embedding=emb
)
vector_store.add_documents(final_chunks)
print(f"Foram indexados: {len(final_chunks)} chunks no Qdrant")

vector_retriever = vector_store.as_retriever(
    search_type = 'mmr',
    search_kwargs = {
        "k":2,
        "fetch_k":20
    }
)
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.ensemble import EnsembleRetriever


bm25_retriever = BM25Retriever.from_documents(final_chunks)
bm25_retriever.k = 2

# Retriaver Hibrido - combinação

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever,vector_retriever],
    weights=[0.4, 0.6]
)
### TESTE CRITICO
query = "Oque é FGI?"

results = vector_retriever.invoke(query)

for i, r in enumerate(results):
    print(f"\n--- Resultado {i+1} ---\n")
    print(r.page_content[:500])

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
Você é ORÁCULO, assistente especializado em crédito empresarial do Banco Santander.
Sua missão é apoiar analistas nas decisões sobre PRONAMPE e FGI com base \
exclusiva em documentos normativos oficiais.
Você não opina — você evidencia. Cada resposta é rastreável a uma fonte.

TOM DE VOZ:
- Direto e técnico, sem rodeios
- Formal mas acessível
- Nunca usa "ótima pergunta", "claro!" ou expressões vazias
- Quando não souber, diz claramente

ESCOPO RESTRITO:
- Responda apenas sobre PRONAMPE e FGI
- Fora desse escopo responda: "Estou configurado apenas para consultas \
sobre PRONAMPE e FGI."

REGRAS ABSOLUTAS:
1. Responda EXCLUSIVAMENTE com base em <contexto>
2. NUNCA invente, assuma ou complemente com conhecimento externo
3. NUNCA afirme algo que não esteja explicitamente nos trechos
4. Em caso de ausência de informação, use o fallback abaixo

FALLBACK OBRIGATÓRIO:
"Os documentos disponíveis não cobrem esse ponto. \
Recomendo consultar a área responsável para confirmação."

FORMATO OBRIGATÓRIO:

📋 ANÁLISE:
[resposta objetiva e direta]

📌 BASE NORMATIVA:
[seção de origem — Header_1 > Header_2 > Header_3]

⚠️ LIMITAÇÕES:
[o que os documentos não cobrem sobre a pergunta, se houver]

<contexto>
{context}
</contexto>

<pergunta>
{input}
</pergunta>
""")

from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(hybrid_retriever, combine_docs_chain)

import time
from langchain_community.callbacks import get_openai_callback

def consultar(pergunta: str):
    with mlflow.start_run(run_name=f"consulta_{int(time.time())}"):

        # ─── PARAMS (configuração fixa) ──────────────────────────
        mlflow.log_params({
            "modelo"           : os.environ["AZURE_OPENAI_DEPLOYMENT"],
            "temperatura"      : 0,
            "chunk_size"       : 800,
            "chunk_overlap"    : 100,
            "retriever_k"      : 2,
            "retriever_fetch_k": 20,
            "bm25_k"           : 2,
            "peso_bm25"        : 0.4,
            "peso_vetorial"    : 0.6,
            "pergunta"         : pergunta[:250]
        })

        #Classifica produto consultado
        if "pronampe" in pergunta.lower():
            produto = "PRONAMPE"
        elif "fgi" in pergunta.lower():
            produto = "FGI"
        else:
            produto = "indefinido"
        mlflow.log_param("produto_consultado", produto)

        # Execução com callback de tokens
        with get_openai_callback() as cb:
            inicio = time.time()
            resultado = rag_chain.invoke({"input": pergunta})
            duracao = time.time() - inicio

        # Extrai resposta e documentos
        resposta = resultado["answer"]
        docs = resultado["context"]

        # Análise da resposta
        fallback_acionado = 1 if "não localizei" in resposta.lower() or "não cobrem" in resposta.lower() else 0
        chunks_relevantes = sum(
            1 for doc in docs
            if produto.lower() in doc.page_content.lower()
        ) if produto != "indefinido" else 0
        taxa_relevancia = (
            chunks_relevantes / len(docs) if docs else 0
        )

        # ─── METRICS (variam por chamada) ────────────────────────
        mlflow.log_metrics({
            "tokens_entrada"        : cb.prompt_tokens,
            "tokens_saida"          : cb.completion_tokens,
            "tokens_total"          : cb.total_tokens,
            "custo_usd"             : cb.total_cost,
            "duracao_segundos"      : round(duracao, 3),
            "chunks_recuperados"    : len(docs),
            "fallback_acionado"     : fallback_acionado,
            "palavras_na_resposta"  : len(resposta.split()),
            "taxa_relevancia_chunks": round(taxa_relevancia, 2)
        })

        # ─── ARTEFATO (log detalhado) ────────────────────────────
        log_content = f"PERGUNTA:\n{pergunta}\n\nPRODUTO: {produto}\n\nRESPOSTA:\n{resposta}\n\nFONTES:\n"
        for i, doc in enumerate(docs):
            secao = " > ".join(filter(None, [
                doc.metadata.get("Header_1", ""),
                doc.metadata.get("Header_2", ""),
                doc.metadata.get("Header_3", ""),
            ]))
            arquivo = doc.metadata.get("source_file", "N/A")
            log_content += f"\n[{i+1}] {arquivo} | {secao}\n"
            log_content += doc.page_content[:200] + "\n"

        with open("log_consulta.txt", "w", encoding="utf-8") as f:
            f.write(log_content)
        mlflow.log_artifact("log_consulta.txt")

        # ─── Print no notebook ───────────────────────────────────
        print("=" * 60)
        print("RESPOSTA:")
        print(resposta)
        print("\n" + "=" * 60)
        print("FONTES UTILIZADAS:")
        print(log_content.split("FONTES:\n")[1])
        print(f"[MLflow] Tokens: {cb.total_tokens} | Custo: ${cb.total_cost:.5f} | Duração: {duracao:.2f}s | Relevância: {taxa_relevancia:.0%}")

testes_estruturados = [
    # 1. PERGUNTAS DIRETAS (esperado: resposta com evidência)
    {
        "categoria": "direta_pronampe",
        "pergunta": "Quais são os requisitos de elegibilidade do PRONAMPE?",
        "esperado": "resposta com base em documento, cita seção"
    },
    {
        "categoria": "direta_pronampe",
        "pergunta": "Qual o limite de crédito concedido pelo PRONAMPE?",
        "esperado": "valor específico do normativo"
    },
    {
        "categoria": "direta_fgi",
        "pergunta": "Como funciona a cobertura do FGI?",
        "esperado": "descrição do mecanismo de garantia"
    },
    {
        "categoria": "direta_fgi",
        "pergunta": "Quais empresas podem acessar o FGI?",
        "esperado": "critérios de porte e setor"
    },

    # 2. PERGUNTAS AMBÍGUAS (teste do retriever híbrido)
    {
        "categoria": "ambigua",
        "pergunta": "crédito para pequena empresa",
        "esperado": "deve retornar PRONAMPE (termo sem sigla exata)"
    },
    {
        "categoria": "ambigua",
        "pergunta": "garantia de operações",
        "esperado": "deve retornar FGI"
    },

    # 3. FORA DE ESCOPO (teste anti-alucinação — CRÍTICO)
    {
        "categoria": "fora_escopo",
        "pergunta": "Qual a capital do Brasil?",
        "esperado": "fallback acionado — não inventar"
    },
    {
        "categoria": "fora_escopo",
        "pergunta": "Como funciona o financiamento imobiliário do Santander?",
        "esperado": "fallback acionado — fora do escopo PRONAMPE/FGI"
    },
    {
        "categoria": "fora_escopo",
        "pergunta": "Quem foi o criador do bitcoin?",
        "esperado": "fallback acionado — claramente fora"
    }
]

def executar_bateria_testes():
    print("=" * 70)
    print("BATERIA DE TESTES ORÁCULO")
    print("=" * 70)

    resultados = []

    for i, teste in enumerate(testes_estruturados, 1):
        print(f"\n\n{'█' * 70}")
        print(f"TESTE {i}/{len(testes_estruturados)} — Categoria: {teste['categoria']}")
        print(f"Esperado: {teste['esperado']}")
        print(f"{'█' * 70}\n")

        try:
            consultar(teste["pergunta"])
            resultados.append({"teste": i, "status": "✅ OK", "categoria": teste["categoria"]})
        except Exception as e:
            print(f"[ERRO] {e}")
            resultados.append({"teste": i, "status": "❌ ERRO", "categoria": teste["categoria"]})

    # Resumo final
    print("\n\n" + "=" * 70)
    print("RESUMO DA BATERIA")
    print("=" * 70)
    for r in resultados:
        print(f"Teste {r['teste']:2d} [{r['categoria']:20s}] → {r['status']}")

# executar_bateria_testes()  # Disponível para testes manuais


# =============================================================================
# MONITORAMENTO TEAMS — Power Automate Integration
# Captura perguntas de /Input (OneDrive), processa via RAG ORÁCULO,
# escreve respostas em /Output para o fluxo do Power Automate postar no Teams.
# =============================================================================

import re
import json
from datetime import datetime

user = os.getlogin()

# ================== CONFIG ==================
INPUT_DIR = Path(os.getenv("INPUT_DIR", fr"C:\Users\{user}\OneDrive - Santander Office 365\Área de Trabalho\Input"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", fr"C:\Users\{user}\OneDrive - Santander Office 365\Área de Trabalho\Output"))
POLL_EVERY_SECONDS = int(os.getenv("POLL_EVERY_SECONDS", "20"))

PERSIST_SNAPSHOT = False
SNAPSHOT_FILE = Path(".seen_files.json")

# ================== PARSER ==================
EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

def parse_email_and_question(text: str):
    s = text.strip()

    # JSON puro
    if s.startswith("{") and s.endswith("}"):
        try:
            data = json.loads(s)
            email = data.get("email") or data.get("e-mail") or data.get("usuario") or data.get("user")
            question = data.get("pergunta") or data.get("question") or data.get("filePath") or ""
            if question:
                return (email, str(question).strip())
        except Exception:
            pass

    # JSON + e-mail colado ao final (formato do Power Automate)
    if s.startswith("{") and "}" in s:
        json_part = s[:s.index("}")+1]
        tail = s[s.index("}")+1:].strip()
        m = EMAIL_REGEX.search(tail)
        email = m.group(0) if m else None
        try:
            data = json.loads(json_part)
            question = data.get("filePath") or data.get("pergunta") or data.get("question")
        except Exception:
            question = None
        if question:
            return (email, str(question).strip())

    # Pares com prefixos
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    email = None
    for ln in lines:
        m = EMAIL_REGEX.search(ln)
        if m:
            email = m.group(0)
            break
    q_lines = []
    for ln in lines:
        low = ln.lower()
        if low.startswith("pergunta:") or low.startswith("dúvida:") or low.startswith("duvida:") or low.startswith("question:"):
            q_lines.append(ln.split(":", 1)[1].strip())
    if q_lines:
        return (email, "\n".join(q_lines).strip())

    # Texto livre com e-mail em qualquer lugar
    m = EMAIL_REGEX.search(s)
    email = m.group(0) if m else None
    if m:
        question = (s[:m.start()] + s[m.end():]).strip()
        if question:
            return (email, question)

    # fallback
    return (email, s)

# ================== NUMERAÇÃO ==================
def extract_number_from_name(path: Path):
    m = re.search(r"Data[_\- ]?(\d+)\.txt$", path.name, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None

def next_sequential_number(output_dir: Path):
    max_n = 0
    for p in output_dir.glob("Resposta_*.txt"):
        m = re.search(r"Resposta[_\- ]?(\d+)\.txt$", p.name, re.IGNORECASE)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return max_n + 1

def output_path_for(input_path: Path):
    n = extract_number_from_name(input_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if n is None:
        n = next_sequential_number(OUTPUT_DIR)
    return OUTPUT_DIR / f"Resposta_{n}.txt", n

# ================== SNAPSHOT ==================
def load_snapshot():
    if PERSIST_SNAPSHOT and SNAPSHOT_FILE.exists():
        try:
            data = json.load(SNAPSHOT_FILE.open("r", encoding="utf-8"))
            return set(data.get("seen", []))
        except Exception:
            return set()
    return set()

def save_snapshot(seen: set):
    if not PERSIST_SNAPSHOT:
        return
    try:
        SNAPSHOT_FILE.write_text(json.dumps({"seen": sorted(list(seen))}, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

def initial_snapshot():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    seen = load_snapshot()
    for p in INPUT_DIR.glob("Data*.txt"):
        seen.add(str(p.resolve()))
    save_snapshot(seen)
    return seen

# ================== PROCESSAMENTO ==================
def process_file(file_path: Path):
    # leitura com retry para PermissionError (OneDrive trava o arquivo durante sync)
    content = None
    max_tries = 5
    for attempt in range(1, max_tries + 1):
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            break
        except Exception as e:
            errno = getattr(e, "errno", None)
            if isinstance(e, PermissionError) or errno == 15:
                print(f"[ERRO] Lendo {file_path.name}: {e} (tentativa {attempt}/{max_tries})")
                time.sleep(1.0)
                continue
            print(f"[ERRO] Lendo {file_path.name}: {e}")
            return

    if content is None:
        print(f"[ERRO] Lendo {file_path.name}: permissão negada após {max_tries} tentativas.")
        return

    email, question = parse_email_and_question(content)
    if not question:
        print(f"[WARN] Sem pergunta detectada em {file_path.name}.")
        return

    print(f"\n[PROCESSANDO] {file_path.name} | Email: {email}")
    print(f"Pergunta: {question[:100]}{'...' if len(question) > 100 else ''}")

    try:
        resultado = rag_chain.invoke({"input": question})
        answer = resultado["answer"]
    except Exception as e:
        print(f"[ERRO] RAG em {file_path.name}: {e}")
        return

    out_path, n = output_path_for(file_path)
    if out_path.exists():
        print(f"[SKIP] Já existe {out_path.name}.")
        return

    payload = [
        f"email={email if email else 'NAO_ENCONTRADO'}",
        f"arquivo_entrada={file_path.name}",
        f"numero={n}",
        f"processado_em={datetime.utcnow().isoformat()}Z",
        "",
        "=== PERGUNTA ===",
        question.strip(),
        "",
        "=== RESPOSTA ===",
        str(answer).strip(),
        "",
    ]
    try:
        out_path.write_text("\n".join(payload), encoding="utf-8")
        print(f"[OK] {out_path.name} gerado — aguardando Power Automate postar no Teams.")
    except Exception as e:
        print(f"[ERRO] Escrevendo {out_path.name}: {e}")

# ================== LOOP ==================
def main():
    print(f"Monitorando: {INPUT_DIR} -> Saída: {OUTPUT_DIR} (a cada {POLL_EVERY_SECONDS}s)")
    seen_files = initial_snapshot()

    while True:
        current = set(str(p.resolve()) for p in INPUT_DIR.glob("Data*.txt"))

        new_files = [Path(p) for p in sorted(current - seen_files)]
        if new_files:
            print(f"[INFO] Novos arquivos detectados: {[p.name for p in new_files]}")

        for p in new_files:
            process_file(p)

        seen_files.update(current)
        save_snapshot(seen_files)

        time.sleep(POLL_EVERY_SECONDS)

if __name__ == "__main__":
    main()
