import argparse
import os
import sys

# Adiciona o diretório atual ao path para imports
sys.path.append(os.getcwd())

from src.ingestion import EDGVIngestor
from src.memory import VectorMemory
from src.agent import EDGVAgent

def main():
    parser = argparse.ArgumentParser(description="EDGV RAG Agent - Assistente Inteligente para Dados Geoespaciais")
    parser.add_argument("--json", type=str, default="master_file_300_topo_14.json", help="Caminho para o arquivo JSON mestre")
    parser.add_argument("--reindex", action="store_true", help="Força a reindexação da base de conhecimento")
    parser.add_argument("--model", type=str, default="llama3", help="Modelo Ollama a ser usado (default: llama3)")
    
    args = parser.parse_args()

    # 1. Configuração da Memória
    memory = VectorMemory()
    
    # Verifica se precisa reindexar ou se é a primeira vez
    db_exists = os.path.exists("./data/chroma_db")
    
    if args.reindex or not db_exists:
        print("Iniciando processo de ingestão de dados...")
        ingestor = EDGVIngestor(args.json)
        documents = ingestor.get_all_documents()
        
        if not documents:
            print("Erro: Nenhum documento encontrado para indexar.")
            return
            
        memory.load_or_create(documents)
        print("Ingestão concluída com sucesso!")
    else:
        # Apenas carrega o banco existente
        memory.load_or_create()

    # 2. Inicialização do Agente
    agent = EDGVAgent(vector_memory=memory, model_name=args.model)
    
    print("\n" + "="*60)
    print(f"🤖 AGENTE EDGV ONLINE (Modelo: {args.model})")
    print("Digite 'sair' para encerrar.")
    print("="*60)

    # 3. Loop Interativo
    while True:
        try:
            user_input = input("\n[Você]: ")
            if user_input.lower() in ["sair", "exit", "quit"]:
                print("Encerrando agente. Até logo!")
                break
            
            if not user_input.strip():
                continue
                
            response = agent.ask(user_input)
            print(f"\n[Agente]: {response}")
            
        except KeyboardInterrupt:
            print("\nEncerrando...")
            break
        except Exception as e:
            print(f"Erro inesperado: {e}")

if __name__ == "__main__":
    main()
