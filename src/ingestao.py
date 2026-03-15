import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PERSIST_DIR = "chromadb_data"

def criar_base_conhecimento():

    # CARREGAMENTO 

    # usando documento fictício sobre painéis do SUS
    documento_exemplo = """
    ## Guia de Monitoramento de Indicadores de Saúde - SUS
    
    Este guia detalha o uso do painel de monitoramento de saúde pública do SUS. 
    O painel 'Visão Geral' exibe indicadores como taxa de mortalidade infantil, 
    cobertura vacinal e número de internações por região.

    O painel 'Doenças Crônicas' foca especificamente em hipertensão e diabetes, 
    mostrando a distribuição geográfica dos casos notificados.
    
    É crucial que os gestores estaduais atualizem os dados até o dia 5 de cada mês.
    Os dados da Região Sul são atualizados automaticamente via integração com o sistema SIVEP-Gripe.
    """

    with open("temp_doc_sus.txt", "w", encoding='utf-8') as f:
        f.write(documento_exemplo)

    loader = TextLoader("temp_doc_sus.txt", encoding='utf-8')
    documentos = loader.load()
    print(f"1. Documento carregado ({len(documentos)} arquivo).")

    # DIVISÃO (CHUNKING)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,     # Tamanho máximo de cada pedaço (caracteres)
        chunk_overlap=50,   # Quantos caracteresde sobreposição entre os pedaços (para contexto)
        separators=["\n\n", "\n", ".", " "] # Tenta quebrar nessas ordens
    )
    documentos_divididos = text_splitter.split_documents(documentos)
    print(f" Documento dividido em {len(documentos_divididos)} pedaços (chunks).")

    # VETORIZAÇÃO (EMBEDDINGS)
    print("Iniciando vetorização...")

    nome_modelo = "sentence-transformers/all-MiniLM-L6-v2"
    modelo_embeddings = HuggingFaceEmbeddings(model_name=nome_modelo)
    print(f"    Modelo de Embeddings '{nome_modelo}' carregado localmente.")

    # ARMAZENAMENTO (VECTOR DB)
    print("Salvando vetores no ChromaDB local...")

    # Se a pasta já existir, recriar para o teste
    import shutil 
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
    
    vector_db = Chroma.from_documents(
        documents=documentos_divididos,
        embedding=modelo_embeddings,
        persist_directory=PERSIST_DIR
    )

    print(f"Banco de dados vetorial criado na pasta: '{PERSIST_DIR}'")

    os.remove("temp_doc_sus.txt")

    return vector_db

def testar_recuperacao(vector_db):
    print("Testando a Busca Semântica (Recuperação)")

    pergunta = "Qual painel fala sobre hipertensao?"
    print(f"Pergunta do Usuário: '{pergunta}'")

    # O ChromeDB faz a busca semântica, não por palavra-chave
    # Ele busca o que é 'semanticamente similar' à pergunta.
    resultados = vector_db.similarity_search(pergunta, k=2) # Pega os top 2 resultados

    print(f"\nResultados encontrados ({len(resultados)})")
    for i, doc in enumerate(resultados):
        print(f"\n--- RESULTADO {i+1} ---")
        print(doc.page_content)

if __name__ == "__main__":
    db = criar_base_conhecimento()

    testar_recuperacao(db)


