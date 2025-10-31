#!/usr/bin/env python3
"""
Script para gerar automaticamente todos os gráficos necessários para a aplicação
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import joblib
import os
from config import *

# Configurar matplotlib para português
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

def ensure_directory_exists(filepath):
    """Garante que o diretório existe"""
    directory = os.path.dirname(filepath)
    if not os.path.exists(directory):
        os.makedirs(directory)

def generate_hospitalized_distribution():
    """Gera gráfico de distribuição de hospitalização"""
    try:
        df = pd.read_csv(COVID_PROCESSED)
        
        plt.figure(figsize=(8, 6))
        hospitalized_counts = df['hospitalized'].value_counts()
        labels = ['Não Hospitalizado', 'Hospitalizado']
        colors = ['lightblue', 'salmon']
        
        plt.pie(hospitalized_counts.values, labels=labels, autopct='%1.1f%%', 
                colors=colors, startangle=90)
        plt.title('Distribuição de Pacientes por Status de Hospitalização', fontsize=14, fontweight='bold')
        
        ensure_directory_exists(IMAGES["hospitalized_dist"])
        plt.savefig(IMAGES["hospitalized_dist"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Gráfico de distribuição de hospitalização gerado")
        
    except Exception as e:
        print(f"❌ Erro ao gerar distribuição de hospitalização: {e}")

def generate_age_hospitalized():
    """Gera gráfico de idade vs hospitalização"""
    try:
        df = pd.read_csv(COVID_PROCESSED)
        
        plt.figure(figsize=(10, 6))
        
        # Boxplot
        hospitalized_labels = df['hospitalized'].map({0: 'Não Hospitalizado', 1: 'Hospitalizado'})
        sns.boxplot(data=df, x=hospitalized_labels, y='age', palette=['lightblue', 'salmon'])
        
        plt.title('Distribuição de Idade por Status de Hospitalização', fontsize=14, fontweight='bold')
        plt.xlabel('Status de Hospitalização', fontsize=12)
        plt.ylabel('Idade (anos)', fontsize=12)
        
        # Adicionar estatísticas
        for i, status in enumerate([0, 1]):
            subset = df[df['hospitalized'] == status]['age']
            mean_age = subset.mean()
            plt.text(i, mean_age + 5, f'Média: {mean_age:.1f}', 
                    ha='center', fontweight='bold', color='red')
        
        ensure_directory_exists(IMAGES["age_hospitalized"])
        plt.savefig(IMAGES["age_hospitalized"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Gráfico de idade vs hospitalização gerado")
        
    except Exception as e:
        print(f"❌ Erro ao gerar idade vs hospitalização: {e}")

def generate_correlation_heatmap():
    """Gera mapa de calor de correlação"""
    try:
        df = pd.read_csv(COVID_PROCESSED)
        
        # Selecionar apenas colunas numéricas relevantes
        numeric_cols = ['age', 'fever', 'cough', 'fatigue', 'shortness_of_breath', 
                       'loss_of_smell', 'headache', 'diabetes', 'hypertension', 
                       'heart_disease', 'asthma', 'cancer', 'hospitalized']
        
        df_numeric = df[numeric_cols]
        
        plt.figure(figsize=(14, 12))
        correlation_matrix = df_numeric.corr()
        
        # Traduzir labels
        translated_labels = [TRANSLATION_DICT.get(col, col) for col in correlation_matrix.columns]
        
        sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu_r', center=0,
                   xticklabels=translated_labels, yticklabels=translated_labels,
                   fmt='.2f', square=True)
        
        plt.title('Mapa de Calor - Correlação entre Variáveis', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()  # Ajustar layout para evitar sobreposição

        ensure_directory_exists(IMAGES["correlation_heatmap"])
        plt.savefig(IMAGES["correlation_heatmap"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Mapa de calor de correlação gerado")
        
    except Exception as e:
        print(f"❌ Erro ao gerar mapa de correlação: {e}")

def generate_confusion_matrix():
    """Gera matriz de confusão do modelo"""
    try:
        df = pd.read_csv(COVID_PROCESSED)
        model = joblib.load(LR_MODEL)
        
        # Preparar dados para predição
        X = df.drop(['hospitalized'], axis=1)
        y_true = df['hospitalized']
        
        # Fazer predições
        y_pred = model.predict(X)
        
        # Gerar matriz de confusão
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Não Hospitalizado', 'Hospitalizado'],
                   yticklabels=['Não Hospitalizado', 'Hospitalizado'])
        
        plt.title('Matriz de Confusão - Modelo de Regressão Logística', fontsize=14, fontweight='bold')
        plt.xlabel('Predição', fontsize=12)
        plt.ylabel('Valor Real', fontsize=12)
        
        ensure_directory_exists(IMAGES["confusion_matrix"])
        plt.savefig(IMAGES["confusion_matrix"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Matriz de confusão gerada")
        
    except Exception as e:
        print(f"❌ Erro ao gerar matriz de confusão: {e}")

def generate_elbow_method():
    """Gera gráfico do método do cotovelo"""
    try:
        df = pd.read_csv(COVID_PROCESSED)
        
        # Preparar dados (remover variáveis categóricas)
        X = df.drop(['hospitalized'], axis=1)
        
        # Testar diferentes números de clusters
        from sklearn.cluster import KMeans
        
        K_range = range(1, 11)
        inertias = []
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        
        plt.figure(figsize=(10, 6))
        plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
        plt.axvline(x=4, color='red', linestyle='--', alpha=0.7, label='K=4 (Escolhido)')
        
        plt.title('Método do Cotovelo para Determinação do K Ideal', fontsize=14, fontweight='bold')
        plt.xlabel('Número de Clusters (K)', fontsize=12)
        plt.ylabel('Inércia (WCSS)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        ensure_directory_exists(IMAGES["elbow_method"])
        plt.savefig(IMAGES["elbow_method"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Gráfico do método do cotovelo gerado")
        
    except Exception as e:
        print(f"❌ Erro ao gerar método do cotovelo: {e}")

def generate_clusters_pca():
    """Gera visualização dos clusters com PCA"""
    try:
        df = pd.read_csv(COVID_CLUSTERED)
        
        # Preparar dados
        X = df.drop(['hospitalized', 'Cluster'], axis=1)
        clusters = df['Cluster']
        
        # Aplicar PCA
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)
        
        plt.figure(figsize=(10, 8))
        
        # Cores para cada cluster
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for cluster in sorted(clusters.unique()):
            mask = clusters == cluster
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       c=colors[cluster], label=f'Grupo {cluster}', 
                       alpha=0.6, s=50)
        
        plt.title('Visualização dos Clusters via PCA', fontsize=14, fontweight='bold')
        plt.xlabel(f'Componente Principal 1 ({pca.explained_variance_ratio_[0]:.1%} da variância)', fontsize=12)
        plt.ylabel(f'Componente Principal 2 ({pca.explained_variance_ratio_[1]:.1%} da variância)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        ensure_directory_exists(IMAGES["clusters_pca"])
        plt.savefig(IMAGES["clusters_pca"], dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Visualização PCA dos clusters gerada")
        
    except Exception as e:
        print(f"❌ Erro ao gerar visualização PCA: {e}")

def generate_all_plots():
    """Gera todos os gráficos necessários"""
    print("🎨 Gerando todos os gráficos necessários...")
    print("=" * 50)
    
    generate_hospitalized_distribution()
    generate_age_hospitalized()
    generate_correlation_heatmap()
    generate_confusion_matrix()
    generate_elbow_method()
    generate_clusters_pca()
    
    print("=" * 50)
    print("🎉 Geração de gráficos concluída!")

if __name__ == "__main__":
    generate_all_plots()