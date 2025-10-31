import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Configuração de exibição do pandas
pd.set_option('display.max_columns', None)

# 1. Carregar os dados
file_path = '../dataset/covid_symptoms_severity_prediction.csv'
df = pd.read_csv(file_path)

print("--- EDA Inicial ---")
print(f"Formato do dataset: {df.shape}")
print("\nPrimeiras 5 linhas:")
print(df.head())
print("\nInformações sobre as colunas e tipos de dados:")
print(df.info())
print("\nNomes das colunas:")
print(df.columns.tolist())

# 2. Análise e Preparação dos Dados
# Variável alvo para o modelo supervisionado: 'hospitalized' (Classificação Binária)

df_processed = df.copy()

# Label Encoding para 'gender' (Male: 1, Female: 0, Other: 2)
le_gender = LabelEncoder()
df_processed['gender_encoded'] = le_gender.fit_transform(df_processed['gender'])

# One-Hot Encoding para 'vaccination_status'
df_processed = pd.get_dummies(df_processed, columns=['vaccination_status'], prefix='vax')

# Colunas a serem usadas para ML
# Features: 'age', 'gender_encoded', 'vax_*', sintomas e comorbidades
# Target (Supervisionado): 'hospitalized'

# Remover colunas originais categóricas e colunas de resultado que não serão features
cols_to_drop = ['gender', 'icu_admission', 'mortality']
df_ml = df_processed.drop(columns=cols_to_drop)

# Separar features (X) e target (y)
X = df_ml.drop(columns=['hospitalized'])
y = df_ml['hospitalized']

# Escalar as features numéricas para o modelo não supervisionado (e supervisionado)
numerical_cols = ['age']
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Salvar o dataset pré-processado para uso nas próximas fases
df_ml.to_csv('../dataset/covid_processed.csv', index=False)

print("\n--- Dataset Processado (Amostra) ---")
print(X.head())
print(f"\nFormato do dataset após o pré-processamento: {X.shape}")

print("\nDataset pré-processado salvo em '../dataset/covid_processed.csv'")

# 3. Geração de Gráficos para EDA (Top 3)
# 3.1. Distribuição da Variável Alvo 'hospitalized'
plt.figure(figsize=(8, 6))
sns.countplot(x='hospitalized', data=df)
plt.title('Distribuição de Pacientes Hospitalizados (Target)')
plt.xlabel('Hospitalizado (0: Não, 1: Sim)')
plt.ylabel('Contagem de Pacientes')
plt.savefig('../dataset/eda_images/eda_hospitalized_distribution.png')
print("\nGráfico 1 (Distribuição de Hospitalização) salvo em '../dataset/eda_images/eda_hospitalized_distribution.png'")

# 3.2. Distribuição de Idade por Hospitalização
plt.figure(figsize=(10, 6))
sns.boxplot(x='hospitalized', y='age', data=df)
plt.title('Distribuição de Idade por Status de Hospitalização')
plt.xlabel('Hospitalizado (0: Não, 1: Sim)')
plt.ylabel('Idade')
plt.savefig('../dataset/eda_images/eda_age_hospitalized.png')
print("Gráfico 2 (Idade por Hospitalização) salvo em '../dataset/eda_images/eda_age_hospitalized.png'")

# 3.3. Mapa de Calor da Correlação entre Sintomas/Comorbidades e Hospitalização
# Selecionar colunas binárias de sintomas e comorbidades e a coluna alvo
symptom_comorbidity_cols = ['fever', 'cough', 'fatigue', 'shortness_of_breath', 'loss_of_smell', 'headache', 'diabetes', 'hypertension', 'heart_disease', 'asthma', 'cancer', 'hospitalized']
corr_df = df[symptom_comorbidity_cols].copy()
correlation_matrix = corr_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Mapa de Calor da Correlação entre Sintomas/Comorbidades e Hospitalização')
plt.savefig('../dataset/eda_images/eda_correlation_heatmap.png')
print("Gráfico 3 (Mapa de Calor da Correlação) salvo em '../dataset/eda_images/eda_correlation_heatmap.png'")

print("\nEDA e Pré-processamento concluídos.")
