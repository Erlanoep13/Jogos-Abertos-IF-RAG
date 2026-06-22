import os
from dotenv import load_dotenv

# 1. Carregamento de Variáveis de Ambiente
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

PASTA_DOCS = "./docs"

if not os.path.exists(PASTA_DOCS):
    os.makedirs(PASTA_DOCS)
    print(f"A pasta '{PASTA_DOCS}' foi criada. Insira os PDFs nela.")

# 2. Configuração de Embeddings e Banco Vetorial
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

def inicializar_banco_vetorial():
    """Carrega os PDFs da pasta docs, divide em chunks e cria o banco FAISS."""
    loader = PyPDFDirectoryLoader(PASTA_DOCS)
    documentos = loader.load()
    
    if not documentos:
        raise FileNotFoundError(f"Nenhum arquivo PDF foi encontrado dentro da pasta '{PASTA_DOCS}'.")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documentos)
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

try:
    vectorstore = inicializar_banco_vetorial()
except Exception as e:
    print(f"Aviso/Erro na carga dos documentos: {e}")
    vectorstore = None

# 3. Criação da Ferramenta de Busca (RAG - k=5)
@tool
def buscar_regulamento_jogos_ifce(query: str) -> str:
    """
    Use esta ferramenta para buscar informações nos PDFs sobre o regulamento, tabelas e informações dos Jogos Abertos do IFCE.
    """
    if vectorstore is None:
        return "Erro: O banco de dados vetorial não foi inicializado."
    
    resultados = vectorstore.similarity_search(query, k=5)
    return "\n\n".join([f"[Trecho]: {doc.page_content}" for doc in resultados])

# 4. Estruturação do Agente com LangGraph
class AssistenteJogosIFCE:
    def __init__(self, nome_bot: str):
        self.nome_bot = nome_bot
        
        self.llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.5)
        self.tools = [buscar_regulamento_jogos_ifce]

        prompt_sistema = (
            f"Você é o {self.nome_bot}, árbitro oficial e guia dos Jogos Abertos do IFCE. "
            "Sempre use a ferramenta 'buscar_regulamento_jogos_ifce' para consultar os boletins oficiais antes de responder. "
            "REGRAS CRÍTICAS:\n"
            "1. Responda APENAS com base nos trechos retornados pela ferramenta.\n"
            "2. Se a informação completa não estiver disponível, responda apenas com o que você encontrou, sem inventar regras ou datas.\n"
            "3. Se a informação não existir de forma alguma nos trechos, diga: 'Não encontrei essa informação nos boletins oficiais dos Jogos Abertos do IFCE.'\n"
            "4. Seja direto e encorage o espírito esportivo na resposta."
        )

        self.agent_executor = create_react_agent(self.llm, self.tools, prompt=prompt_sistema)

    def perguntar(self, pergunta: str) -> str:
        resposta = self.agent_executor.invoke({"messages": [("user", pergunta)]})
        return resposta["messages"][-1].content

# 5. Loop de Execução Interativa via Terminal
if __name__ == "__main__":
    if vectorstore is not None:
        meu_bot = AssistenteJogosIFCE(nome_bot="Arbitro_IFCE")
        
        print("-" * 60)
        print(f"🏅 [{meu_bot.nome_bot} apita o início do jogo!]")
        print("Tire suas dúvidas sobre os boletins e tabelas dos Jogos Abertos do IFCE (ou digite 'sair' para desistir da partida).")
        print("-" * 60)
        
        while True:
            pergunta = input("\n[Atleta] > ")
            
            if pergunta.strip().lower() in ['sair', 'exit', 'quit']:
                print(f"\n[{meu_bot.nome_bot}]: Fim de jogo! Até a próxima competição!")
                break
            
            if not pergunta.strip():
                continue
                
            try:
                print(f"\n[{meu_bot.nome_bot} consultando as regras e placares...]")
                resposta_final = meu_bot.perguntar(pergunta)
                print(f"[{meu_bot.nome_bot}]: {resposta_final}")
            except Exception as e:
                print(f"\n[Falta técnica! Erro de execução]: {e}")