import json
import os
from typing import List, Dict, Any
from langchain_core.documents import Document

class EDGVIngestor:
    """
    Classe responsável por carregar e processar o arquivo JSON da EDGV,
    transformando-o em documentos estruturados para o sistema RAG.
    """

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.data = self._load_json()

    def _load_json(self) -> Dict[str, Any]:
        """Carrega o arquivo JSON."""
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"Arquivo não encontrado: {self.json_path}")
        
        with open(self.json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def process_classes(self) -> List[Document]:
        """Processa as classes (tabelas) do modelo EDGV."""
        documents = []
        
        for classe in self.data.get('classes', []):
            nome = classe.get('nome')
            categoria = classe.get('categoria')
            primitivas = classe.get('primitivas', [])
            
            atributos_texto = []
            for attr in classe.get('atributos', []):
                desc_attr = f"- {attr['nome']} ({attr['tipo']})"
                if 'mapa_valor' in attr:
                    desc_attr += f" [Domínio: {attr['mapa_valor']}]"
                atributos_texto.append(desc_attr)
                
            # Criação de conteúdo rico semanticamente
            content = (
                f"CLASSE: {nome}\n"
                f"CATEGORIA: {categoria}\n"
                f"TIPO GEOMETRIA: {', '.join(primitivas)}\n"
                f"TABELAS SQL: edgv.{categoria}_{nome}_[sufixo_geometria]\n"
                f"DESCRIÇÃO: Entidade da categoria {categoria} representando {nome}.\n"
                f"ATRIBUTOS:\n" + "\n".join(atributos_texto)
            )
            
            metadata = {
                "source": "edgv_json",
                "type": "class", 
                "name": nome, 
                "category": categoria
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
            
        return documents

    def process_domains(self) -> List[Document]:
        """Processa os domínios (listas de valores) do modelo EDGV."""
        documents = []
        
        for dominio in self.data.get('dominios', []):
            nome = dominio.get('nome')
            valores = []
            for v in dominio.get('valores', []):
                valores.append(f"{v['code']} = {v['value']}")
                
            content = (
                f"DOMÍNIO: {nome}\n"
                f"TIPO: Lista de Valores Controlada\n"
                f"VALORES VÁLIDOS:\n" + "\n".join(valores)
            )
            
            metadata = {
                "source": "edgv_json",
                "type": "domain", 
                "name": nome
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
            
        return documents

    def get_all_documents(self) -> List[Document]:
        """Retorna todos os documentos processados (classes + domínios)."""
        return self.process_classes() + self.process_domains()
