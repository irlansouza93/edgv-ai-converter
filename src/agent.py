from typing import List
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_core.documents import Document

class EDGVAgent:
    """
    Agente RAG (Retrieval-Augmented Generation) que combina:
    1. Memória Vetorial (para buscar contexto)
    2. LLM Local (Ollama) para gerar respostas naturais
    """

    def __init__(self, vector_memory, model_name: str = "llama3"):
        """
        Inicializa o agente.
        
        Args:
            vector_memory: Instância da classe VectorMemory já carregada.
            model_name: Nome do modelo Ollama a ser usado (ex: "llama3", "mistral").
        """
        self.memory = vector_memory
        self.llm = Ollama(model=model_name)
        
        # Template do prompt para instruir o modelo
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
            Você é um especialista em Geoprocessamento e na norma técnica EDGV 3.0 Topo.
            Use APENAS o contexto abaixo (extraído da documentação oficial) para responder à pergunta do usuário.
            Se a informação não estiver no contexto, diga que não sabe. Não invente dados.

            --- CONTEXTO TÉCNICO ---
            {context}
            ------------------------

            PERGUNTA DO USUÁRIO: {question}

            RESPOSTA (Seja direto, técnico e cite as tabelas/códigos quando relevante):
            """
        )

    def ask(self, question: str) -> str:
        """
        Processa uma pergunta do usuário usando RAG.
        """
        # 1. Recuperação (Retrieval)
        print("Agente: Consultando memória...")
        related_docs = self.memory.query(question, k=4)
        
        if not related_docs:
            return "Não encontrei informações relevantes na base de dados para responder a isso."

        # 2. Construção do Contexto
        context_text = "\n\n".join([doc.page_content for doc in related_docs])
        
        # 3. Geração (Generation)
        print("Agente: Raciocinando...")
        prompt = self.prompt_template.format(context=context_text, question=question)
        
        try:
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            return f"Erro ao comunicar com o Ollama: {str(e)}. Verifique se o Ollama está rodando ('ollama serve')."
