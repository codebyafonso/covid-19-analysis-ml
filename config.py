# Configurações do projeto
import os

# Caminhos dos arquivos
DATASET_PATH = "dataset"
MODELS_PATH = "models"
IMAGES_PATH = "dataset/eda_images"

# Arquivos de dados
COVID_CLUSTERED = os.path.join(DATASET_PATH, "covid_clustered.csv")
COVID_PROCESSED = os.path.join(DATASET_PATH, "covid_processed.csv")
CLASSIFICATION_REPORT = os.path.join(DATASET_PATH, "classification_report.csv")

# Modelos
LR_MODEL = os.path.join(MODELS_PATH, "logistic_regression_model.joblib")
KMEANS_MODEL = os.path.join(MODELS_PATH, "kmeans_model_k4.joblib")
FEATURE_IMPORTANCE = os.path.join(MODELS_PATH, "feature_importance_lr.joblib")

# Imagens
IMAGES = {
    "hospitalized_dist": os.path.join(IMAGES_PATH, "eda_hospitalized_distribution.png"),
    "age_hospitalized": os.path.join(IMAGES_PATH, "eda_age_hospitalized.png"),
    "correlation_heatmap": os.path.join(IMAGES_PATH, "eda_correlation_heatmap.png"),
    "confusion_matrix": os.path.join(IMAGES_PATH, "supervised_confusion_matrix.png"),
    "elbow_method": os.path.join(IMAGES_PATH, "unsupervised_elbow_method.png"),
    "clusters_pca": os.path.join(IMAGES_PATH, "unsupervised_clusters_pca_k4.png")
}

# Mapeamentos para tradução
GENDER_MAPPING = {
    "Feminino": 0,
    "Masculino": 1, 
    "Outro": 2
}

VACCINATION_MAPPING = {
    "Totalmente Vacinado": "vax_Fully Vaccinated",
    "Parcialmente Vacinado": "vax_Partially Vaccinated",
    "Não Vacinado": "vax_Unvaccinated", 
    "Dose de Reforço": "vax_Booster Dose"
}

# Sistema completo de tradução PT-BR
TRANSLATION_DICT = {
    # Variáveis demográficas
    "age": "Idade",
    "gender_encoded": "Gênero Codificado",
    "hospitalized": "Hospitalizado",
    
    # Sintomas
    "fever": "Febre",
    "cough": "Tosse", 
    "fatigue": "Fadiga",
    "shortness_of_breath": "Falta de Ar",
    "loss_of_smell": "Perda de Olfato",
    "headache": "Dor de Cabeça",
    
    # Comorbidades
    "diabetes": "Diabetes",
    "hypertension": "Hipertensão",
    "heart_disease": "Doença Cardíaca", 
    "asthma": "Asma",
    "cancer": "Câncer",
    
    # Status de vacinação
    "vax_Booster Dose": "Dose de Reforço",
    "vax_Fully Vaccinated": "Totalmente Vacinado",
    "vax_Partially Vaccinated": "Parcialmente Vacinado", 
    "vax_Unvaccinated": "Não Vacinado",
    
    # Clustering
    "Cluster": "Grupo",
    
    # Valores binários
    "0": "Não",
    "1": "Sim",
    "False": "Não",
    "True": "Sim",
    
    # Gêneros
    "Female": "Feminino",
    "Male": "Masculino",
    "Other": "Outro",
    
    # Status de hospitalização
    "Not Hospitalized": "Não Hospitalizado",
    "Hospitalized": "Hospitalizado"
}

# Labels específicos por categoria
SYMPTOMS_LABELS = {
    "fever": "Febre",
    "cough": "Tosse", 
    "fatigue": "Fadiga",
    "shortness_of_breath": "Falta de Ar",
    "loss_of_smell": "Perda de Olfato",
    "headache": "Dor de Cabeça"
}

COMORBIDITIES_LABELS = {
    "diabetes": "Diabetes",
    "hypertension": "Hipertensão",
    "heart_disease": "Doença Cardíaca", 
    "asthma": "Asma",
    "cancer": "Câncer"
}

DEMOGRAPHIC_LABELS = {
    "age": "Idade",
    "gender_encoded": "Gênero",
    "hospitalized": "Hospitalizado"
}

VACCINATION_LABELS = {
    "vax_Booster Dose": "Dose de Reforço",
    "vax_Fully Vaccinated": "Totalmente Vacinado",
    "vax_Partially Vaccinated": "Parcialmente Vacinado", 
    "vax_Unvaccinated": "Não Vacinado"
}