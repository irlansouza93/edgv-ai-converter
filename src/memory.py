import os
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

class VectorMemory:
    """
    Gerencia a memória vetorial persistente do agente usando ChromaDB.
    """

    def __init__(self, persist_directory: str = "./data/chroma_db", model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Inicializa a memória vetorial.
        
        Args:
            persist_directory: Caminho onde o banco vetorial será salvo.
            model_name: Nome do modelo de embeddings da HuggingFace.
        """
        self.persist_directory = persist_directory
        self.embedding_function = HuggingFaceEmbeddings(model_name=model_name)
        self.vector_store = None
        
        # Garante que o diretório existe
        os.makedirs(persist_directory, exist_ok=True)

    def load_or_create(self, documents: List[Document] = None):
        """
        Carrega o banco existente ou cria um novo se documentos forem fornecidos.
        """
        if documents:
            print(f"Indexando {len(documents)} documentos na memória vetorial...")
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embedding_function,
                persist_directory=self.persist_directory
            )
        else:
            print("Carregando memória vetorial existente...")
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embedding_function
            )
            
        return self.vector_store

    def query(self, query_text: str, k: int = 3) -> List[Document]:
        """
        Realiza uma busca semântica na memória.
        
        Args:
            query_text: A pergunta ou termo de busca.
            k: Número de resultados a retornar.
        """
        if not self.vector_store:
            raise ValueError("Memória vetorial não inicializada. Chame load_or_create primeiro.")
            
        return self.vector_store.similarity_search(query_text, k=k)
