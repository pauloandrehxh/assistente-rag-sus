import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# 1. Carregar variáveis de ambiente (sua GROQ_API_KEY)
load_dotenv()

# Pasta onde salvamos o banco de dados na Fase 1
PERSIST_DIR = "chromadb_data"

def iniciar_assistente():
    print("--- Inicializando o Assistente RAG ---")

    # 2. Carregar o mesmo modelo de Embeddings usado na Fase 1
    # Se usarmos um diferente, a busca matemática não vai funcionar!
    nome_modelo = "sentence-transformers/all-MiniLM-L6-v2"
    modelo_embeddings = HuggingFaceEmbeddings(model_name=nome_modelo)

    # 3. Conectar ao banco de dados vetorial existente
    if not os.path.exists(PERSIST_DIR):
        print("Erro: Banco de dados não encontrado. Rode o ingestao.py primeiro!")
        return None

    vector_db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=modelo_embeddings
    )
    
    # Criar o "recuperador" (retriever) que vai buscar os top 3 pedaços de texto mais relevantes
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 4. Inicializar o LLM (Llama 3 rodando via Groq)
    # O modelo 8b é excelente e muito rápido para tarefas de RAG
    llm = ChatGroq(model_name="llama3-8b-8192", temperature=0.2)

    # 5. Criar o Prompt (As instruções para a IA)
    # Aqui é onde evitamos alucinações, forçando a IA a usar APENAS o contexto fornecido
    system_prompt = (
        "Você é um assistente técnico especializado em responder perguntas de forma clara e direta.\n"
        "Use APENAS os pedaços de contexto recuperados abaixo para responder à pergunta.\n"
        "Se você não souber a resposta com base no contexto, diga 'Não encontrei essa informação nos documentos'.\n\n"
        "Contexto:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. Montar a "Corrente" (Chain) do LangChain
    # Primeiro, criamos uma chain que junta os documentos recuperados e passa para o LLM
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    
    # Depois, criamos a chain principal que engloba a busca no banco + a geração da resposta
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain

def executar_chat():
    rag_chain = iniciar_assistente()
    if not rag_chain:
        return

    print("\nAssistente pronto! Digite 'sair' para encerrar.")
    print("-" * 50)

    # Loop infinito para você conversar com o terminal
    while True:
        pergunta = input("\nVocê: ")
        
        if pergunta.lower() in ['sair', 'exit', 'quit']:
            print("Encerrando assistente...")
            break
            
        if not pergunta.strip():
            continue

        print("\nPensando (buscando no ChromaDB e gerando resposta)...")
        
        # Executa o fluxo completo do RAG
        resposta = rag_chain.invoke({"input": pergunta})
        
        print("\nAssistente: " + resposta["answer"])
        
        # Opcional: Mostrar quais documentos ele usou como base
        # print("\n[Fontes utilizadas]:")
        # for doc in resposta["context"]:
        #     print(f"- {doc.page_content[:100]}...")

if __name__ == "__main__":
    executar_chat()