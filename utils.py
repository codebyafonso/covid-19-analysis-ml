import streamlit as st
import pandas as pd
import joblib
from config import *

@st.cache_data
def load_data(path):
    """Carrega dados CSV com cache"""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error(f"Arquivo não encontrado: {path}")
        return None

@st.cache_resource
def load_model(path):
    """Carrega modelo com cache"""
    try:
        return joblib.load(path)
    except FileNotFoundError:
        st.error(f"Modelo não encontrado: {path}")
        return None

def get_accuracy_from_report(classification_report_df):
    """Extrai a acurácia do relatório de classificação"""
    try:
        accuracy_row = classification_report_df[classification_report_df.iloc[:, 0] == 'accuracy']
        if not accuracy_row.empty:
            return accuracy_row['precision'].iloc[0]
        else:
            return None
    except Exception as e:
        st.error(f"Erro ao extrair acurácia: {e}")
        return None

def prepare_prediction_input(age, gender, vax_status, symptoms, comorbidities, model_features):
    """Prepara os dados de entrada para predição"""
    # Criar série com zeros para todas as features
    input_data = pd.Series(0, index=model_features)
    
    # Idade (será escalada depois)
    input_data['age'] = age
    
    # Gênero
    input_data['gender_encoded'] = GENDER_MAPPING.get(gender, 0)
    
    # Status de vacinação
    vax_col = VACCINATION_MAPPING.get(vax_status)
    if vax_col and vax_col in input_data.index:
        input_data[vax_col] = 1
    
    # Sintomas
    for symptom, value in symptoms.items():
        if symptom in input_data.index:
            input_data[symptom] = 1 if value else 0
    
    # Comorbidades
    for comorbidity, value in comorbidities.items():
        if comorbidity in input_data.index:
            input_data[comorbidity] = 1 if value else 0
    
    return input_data

def scale_age(age, df_processed):
    """Escala a idade usando estatísticas do dataset"""
    age_mean = df_processed['age'].mean()
    age_std = df_processed['age'].std()
    return (age - age_mean) / age_std

def translate_column_names(df, translation_dict=None):
    """Traduz nomes das colunas do DataFrame"""
    if translation_dict is None:
        translation_dict = TRANSLATION_DICT
    
    df_translated = df.copy()
    
    # Traduzir nomes das colunas
    new_columns = {}
    for col in df_translated.columns:
        if col in translation_dict:
            new_columns[col] = translation_dict[col]
        else:
            new_columns[col] = col
    
    df_translated = df_translated.rename(columns=new_columns)
    return df_translated

def translate_values(df, translation_dict=None):
    """Traduz valores dentro do DataFrame"""
    if translation_dict is None:
        translation_dict = TRANSLATION_DICT
    
    df_translated = df.copy()
    
    # Traduzir valores categóricos
    for col in df_translated.columns:
        try:
            if df_translated[col].dtype == 'object' or df_translated[col].dtype == 'bool':
                df_translated[col] = df_translated[col].astype(str).map(
                    lambda x: translation_dict.get(str(x), x)
                )
        except Exception as e:
            # Se houver erro na tradução de uma coluna, manter original
            st.warning(f"Erro ao traduzir coluna {col}: {e}")
            continue
    
    return df_translated

def translate_dataframe(df, translate_columns=True, translate_vals=True):
    """Traduz completamente um DataFrame (colunas e valores)"""
    df_result = df.copy()
    
    if translate_columns:
        df_result = translate_column_names(df_result)
    
    if translate_vals:
        df_result = translate_values(df_result)
    
    return df_result

def get_translated_feature_importance(feature_importance_series):
    """Traduz os nomes das features na série de importância"""
    translated_series = feature_importance_series.copy()
    
    # Criar novo índice traduzido
    new_index = []
    for feature in translated_series.index:
        if feature in TRANSLATION_DICT:
            new_index.append(TRANSLATION_DICT[feature])
        else:
            new_index.append(feature)
    
    translated_series.index = new_index
    return translated_series

def format_cluster_analysis(cluster_df):
    """Formata e traduz a análise de clusters"""
    df_formatted = cluster_df.copy()
    
    # Traduzir índices (nomes das features)
    new_index = []
    for idx in df_formatted.index:
        if idx in TRANSLATION_DICT:
            new_index.append(TRANSLATION_DICT[idx])
        else:
            new_index.append(idx)
    
    df_formatted.index = new_index
    
    # Traduzir nomes das colunas (clusters)
    new_columns = []
    for col in df_formatted.columns:
        new_columns.append(f"Grupo {col}")
    
    df_formatted.columns = new_columns
    
    return df_formatted

def check_and_generate_images():
    """Verifica se as imagens existem e gera as que estão faltando"""
    import os
    from generate_plots import (
        generate_hospitalized_distribution,
        generate_age_hospitalized, 
        generate_correlation_heatmap,
        generate_confusion_matrix,
        generate_elbow_method,
        generate_clusters_pca
    )
    
    # Mapeamento de imagens para suas funções geradoras
    image_generators = {
        "hospitalized_dist": generate_hospitalized_distribution,
        "age_hospitalized": generate_age_hospitalized,
        "correlation_heatmap": generate_correlation_heatmap,
        "confusion_matrix": generate_confusion_matrix,
        "elbow_method": generate_elbow_method,
        "clusters_pca": generate_clusters_pca
    }
    
    missing_images = []
    
    # Verificar quais imagens estão faltando
    for key, filepath in IMAGES.items():
        if not os.path.exists(filepath):
            missing_images.append(key)
    
    # Gerar imagens faltantes
    if missing_images:
        st.info(f"🎨 Gerando {len(missing_images)} imagem(ns) faltante(s)...")
        
        for img_key in missing_images:
            try:
                if img_key in image_generators:
                    st.write(f"Gerando: {img_key}")
                    image_generators[img_key]()
                    st.success(f"✅ {img_key} gerada com sucesso!")
            except Exception as e:
                st.error(f"❌ Erro ao gerar {img_key}: {e}")
        
        st.success("🎉 Todas as imagens foram geradas!")
        st.rerun()  # Recarregar a página para mostrar as imagens
    
    return len(missing_images) == 0

def safe_show_image(image_key, caption, fallback_func=None, width=None):
    """Mostra uma imagem de forma segura, gerando se necessário"""
    import os
    
    if image_key in IMAGES and os.path.exists(IMAGES[image_key]):
        st.image(IMAGES[image_key], caption=caption, width=width)
        return True
    else:
        st.warning(f"📊 Imagem não encontrada: {caption}")
        
        # Tentar gerar a imagem
        if st.button(f"🎨 Gerar {caption}", key=f"gen_{image_key}"):
            try:
                from generate_plots import generate_all_plots
                generate_all_plots()
                st.success("✅ Imagens geradas! Recarregue a página.")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Erro ao gerar imagens: {e}")
        
        # Executar função alternativa se fornecida
        if fallback_func:
            fallback_func()
        
        return False