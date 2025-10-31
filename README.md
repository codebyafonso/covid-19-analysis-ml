# 🏥 Machine Learning Aplicado à Saúde: Análise COVID-19

## 📋 Visão Geral do Projeto

Este projeto demonstra a aplicação prática de técnicas de **Machine Learning** em dados de saúde, utilizando um dataset sintético de COVID-19. A aplicação web interativa foi desenvolvida com **Streamlit** e inclui:

- 📊 **Análise Exploratória de Dados (EDA)**
- 🤖 **Modelo Supervisionado**: Previsão de hospitalização com Regressão Logística
- 🔍 **Modelo Não Supervisionado**: Segmentação de pacientes com K-Means
- 🎯 **Simulador Interativo**: Predição em tempo real

## 🚀 Como Executar

### Pré-requisitos
- Python 3.8+
- pip

### Instalação e Execução

1. **Instalar dependências:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verificar integridade do projeto:**
   ```bash
   python check_project.py
   ```

3. **Executar a aplicação:**
   ```bash
   streamlit run main.py
   ```

4. **Acessar no navegador:** `http://localhost:8501`

## 📁 Estrutura do Projeto

```
covid-19/
├── 📄 main.py                    # Aplicação principal Streamlit
├── ⚙️ config.py                  # Configurações e constantes
├── 🛠️ utils.py                   # Funções utilitárias
├── 🔍 check_project.py           # Script de verificação
├── 📋 requirements.txt           # Dependências Python
├── 📖 README.md                  # Documentação
├── 📊 dataset/
│   ├── covid_processed.csv       # Dataset processado
│   ├── covid_clustered.csv       # Dataset com clusters
│   ├── classification_report.csv # Métricas do modelo
│   └── eda_images/               # Gráficos e visualizações
├── 🤖 models/
│   ├── logistic_regression_model.joblib
│   ├── kmeans_model_k4.joblib
│   └── feature_importance_lr.joblib
└── 📝 scripts/                   # Scripts de processamento
```

## 🎯 Funcionalidades

### 1. 📊 Análise Exploratória (EDA)
- Distribuição de hospitalizações
- Correlação entre idade e hospitalização
- Mapa de calor de correlações

### 2. 🤖 Aprendizagem Supervisionada
- **Modelo**: Regressão Logística
- **Objetivo**: Prever necessidade de hospitalização
- **Métricas**: Acurácia ~99%

### 3. 🔍 Aprendizagem Não Supervisionada
- **Modelo**: K-Means (K=4)
- **Objetivo**: Segmentar pacientes por perfil de risco

### 4. 🎯 Simulador Interativo
- Interface amigável para predição
- Entrada de dados demográficos, sintomas e comorbidades
- Resultado em tempo real com probabilidades

## 📊 Dataset

- **Fonte**: COVID-19 Symptoms and Severity Prediction Dataset (Kaggle)
- **Tipo**: Sintético

## 🛠️ Tecnologias Utilizadas

- **Python 3.12**
- **Streamlit**
- **Pandas**
- **Scikit-learn**
- **Matplotlib/Seaborn**