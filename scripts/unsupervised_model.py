import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from yellowbrick.cluster import KElbowVisualizer
import matplotlib.pyplot as plt
import joblib

# 1. Carregar os dados pré-processados
df = pd.read_csv('../dataset/covid_processed.csv')

# 2. Preparar Features (X) para o modelo não supervisionado
# Usar todas as features exceto a variável alvo supervisionada ('hospitalized')
X_unsupervised = df.drop(columns=['hospitalized'])

print("--- Modelo de Aprendizagem Não Supervisionada (K-Means) ---")

# 3. Determinar o número ideal de clusters (Método do Cotovelo)
# Usaremos o visualizador KElbowVisualizer para determinar o K ideal.
model = KMeans(random_state=42, n_init=10)
visualizer = KElbowVisualizer(model, k=(2,11), metric='distortion', timings=False)

plt.figure(figsize=(10, 6))
visualizer.fit(X_unsupervised)
visualizer.show(outpath="../dataset/eda_images/unsupervised_elbow_method.png")
plt.close()

optimal_k = visualizer.elbow_value_
if optimal_k is None:
    # Se o método do cotovelo não for claro, definimos um valor padrão, por exemplo, 3.
    # O valor 3 é uma escolha razoável para "leve", "moderado" e "grave" em um contexto médico.
    optimal_k = 3 

print(f"\nNúmero ideal de clusters (K) determinado pelo Método do Cotovelo: {optimal_k}")

# 4. Treinar o modelo K-Means com o K ideal
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans.fit(X_unsupervised)

# 5. Adicionar os rótulos de cluster ao dataset original
df['Cluster'] = kmeans.labels_

# 6. Salvar o modelo e o dataset com os clusters
joblib.dump(kmeans, f'../models/kmeans_model_k{optimal_k}.joblib')
df.to_csv('../dataset/covid_clustered.csv', index=False)

print(f"Modelo K-Means (K={optimal_k}) salvo em '../models/kmeans_model_k{optimal_k}.joblib'")
print("Dataset com rótulos de cluster salvo em '../dataset/covid_clustered.csv'")

# 7. Análise dos Clusters (Média das Features por Cluster)
cluster_analysis = df.groupby('Cluster').mean()
print("\nAnálise das Características Médias por Cluster:")
print(cluster_analysis)

# 8. Visualização dos Clusters (Usando PCA para reduzir a 2D)
from sklearn.decomposition import PCA
import seaborn as sns

pca = PCA(n_components=2)
components = pca.fit_transform(X_unsupervised)
pca_df = pd.DataFrame(data = components, columns = ['PCA1', 'PCA2'])
pca_df['Cluster'] = df['Cluster']

plt.figure(figsize=(10, 8))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=pca_df, palette='viridis', legend='full')
plt.title(f'Visualização dos Clusters (K={optimal_k}) via PCA')
plt.savefig(f'../dataset/eda_images/unsupervised_clusters_pca_k{optimal_k}.png')
plt.close()

print(f"Gráfico de Clusters (PCA) salvo em '../dataset/eda_images/unsupervised_clusters_pca_k{optimal_k}.png'")
