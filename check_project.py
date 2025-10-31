#!/usr/bin/env python3
"""
Script para verificar a integridade do projeto COVID-19
"""

import os
import pandas as pd
import joblib
from config import *

def check_file_exists(filepath, description):
    """Verifica se um arquivo existe"""
    if os.path.exists(filepath):
        print(f"✅ {description}: {filepath}")
        return True
    else:
        print(f"❌ {description}: {filepath} - ARQUIVO NÃO ENCONTRADO")
        return False

def check_data_file(filepath, description):
    """Verifica se um arquivo de dados pode ser carregado"""
    if check_file_exists(filepath, description):
        try:
            df = pd.read_csv(filepath)
            print(f"   📊 Linhas: {len(df)}, Colunas: {len(df.columns)}")
            return True
        except Exception as e:
            print(f"   ❌ Erro ao carregar: {e}")
            return False
    return False

def check_model_file(filepath, description):
    """Verifica se um modelo pode ser carregado"""
    if check_file_exists(filepath, description):
        try:
            model = joblib.load(filepath)
            print(f"   🤖 Tipo: {type(model).__name__}")
            return True
        except Exception as e:
            print(f"   ❌ Erro ao carregar: {e}")
            return False
    return False

def main():
    print("🔍 VERIFICAÇÃO DE INTEGRIDADE DO PROJETO COVID-19")
    print("=" * 50)
    
    # Verificar estrutura de diretórios
    print("\n📁 ESTRUTURA DE DIRETÓRIOS:")
    directories = [DATASET_PATH, MODELS_PATH, IMAGES_PATH]
    for directory in directories:
        if os.path.exists(directory):
            print(f"✅ {directory}/")
        else:
            print(f"❌ {directory}/ - DIRETÓRIO NÃO ENCONTRADO")
    
    # Verificar arquivos de dados
    print("\n📊 ARQUIVOS DE DADOS:")
    data_files = [
        (COVID_PROCESSED, "Dataset Processado"),
        (COVID_CLUSTERED, "Dataset com Clusters"),
        (CLASSIFICATION_REPORT, "Relatório de Classificação")
    ]
    
    data_ok = 0
    for filepath, description in data_files:
        if check_data_file(filepath, description):
            data_ok += 1
    
    # Verificar modelos
    print("\n🤖 MODELOS:")
    model_files = [
        (LR_MODEL, "Modelo de Regressão Logística"),
        (KMEANS_MODEL, "Modelo K-Means"),
        (FEATURE_IMPORTANCE, "Importância das Features")
    ]
    
    models_ok = 0
    for filepath, description in model_files:
        if check_model_file(filepath, description):
            models_ok += 1
    
    # Verificar imagens
    print("\n🖼️ IMAGENS:")
    images_ok = 0
    for key, filepath in IMAGES.items():
        if check_file_exists(filepath, f"Imagem {key}"):
            images_ok += 1
    
    # Resumo final
    print("\n" + "=" * 50)
    print("📋 RESUMO:")
    print(f"   Dados: {data_ok}/{len(data_files)} OK")
    print(f"   Modelos: {models_ok}/{len(model_files)} OK")
    print(f"   Imagens: {images_ok}/{len(IMAGES)} OK")
    
    total_files = len(data_files) + len(model_files) + len(IMAGES)
    total_ok = data_ok + models_ok + images_ok
    
    if total_ok == total_files:
        print("🎉 PROJETO COMPLETO E PRONTO PARA EXECUÇÃO!")
    else:
        print(f"⚠️  {total_files - total_ok} arquivo(s) em falta. Verifique os arquivos marcados com ❌")
    
    print("\n💡 Para executar o projeto:")
    print("   streamlit run main.py")
    print("   ou")
    print("   python -m streamlit run main.py")

if __name__ == "__main__":
    main()