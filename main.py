import streamlit as st
import pandas as pd
import numpy as np
from config import *
from utils import *

# --- Configurações Iniciais ---
st.set_page_config(
    page_title="ML Aplicado à Saúde: Análise COVID-19",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Carregamento de Dados e Modelos ---
@st.cache_data
def load_all_data():
    """Carrega todos os dados necessários"""
    data = {}
    data['clustered'] = load_data(COVID_CLUSTERED)
    data['processed'] = load_data(COVID_PROCESSED)
    data['classification_report'] = load_data(CLASSIFICATION_REPORT)
    return data

@st.cache_resource
def load_all_models():
    """Carrega todos os modelos necessários"""
    models = {}
    models['lr'] = load_model(LR_MODEL)
    models['kmeans'] = load_model(KMEANS_MODEL)
    models['feature_importance'] = load_model(FEATURE_IMPORTANCE)
    return models

# Carregar dados e modelos
try:
    data = load_all_data()
    models = load_all_models()
    
    # Verificar se todos os dados foram carregados
    if any(v is None for v in data.values()) or any(v is None for v in models.values()):
        st.error("Erro ao carregar alguns arquivos. Verifique se todos os arquivos necessários estão presentes.")
        st.stop()
        
except Exception as e:
    st.error(f"Erro ao carregar arquivos: {e}")
    st.stop()

# --- Título Principal ---
st.title("🏥 Machine Learning Aplicado à Saúde")
st.subheader("Análise de Severidade e Agrupamento de Pacientes COVID-19")

# --- Navegação Vertical (Sidebar) ---
st.sidebar.title("📋 Navegação")
st.sidebar.markdown("---")

# Opções de navegação
nav_options = [
    "📊 Exploração de Dados (EDA)",
    "🤖 Aprendizagem Supervisionada", 
    "🔍 Aprendizagem Não Supervisionada",
    "ℹ️ Sobre o Projeto"
]

# Seleção da página
selected_page = st.sidebar.radio("Selecione uma seção:", nav_options)

# --- Seção 1: EDA ---
if selected_page == "📊 Exploração de Dados (EDA)":
    st.header("📊 Exploração de Dados (EDA)")
    
    # Verificar e gerar imagens se necessário
    check_and_generate_images()
    st.markdown("""
    A Análise Exploratória de Dados (EDA) é o primeiro passo para entender a estrutura, distribuição e relações entre as variáveis do nosso dataset sintético de COVID-19.
    O dataset contém informações demográficas, sintomas, comorbidades e status de hospitalização.
    """)

    st.subheader("Distribuição da Variável Alvo: Hospitalização")
    
    def fallback_hospitalized():
        if data['processed'] is not None:
            hospitalized_counts = data['processed']['hospitalized'].value_counts()
            hospitalized_counts.index = ['Não Hospitalizado', 'Hospitalizado']
            st.bar_chart(hospitalized_counts)
    
    safe_show_image("hospitalized_dist", "Gráfico 1: Distribuição de Pacientes Hospitalizados", fallback_hospitalized, width=700)
    
    st.markdown("A variável alvo para o modelo supervisionado é binária (Hospitalizado: Sim/Não).")

    st.subheader("Idade vs. Hospitalização")
    
    def fallback_age():
        if data['processed'] is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Idade Média - Não Hospitalizados", 
                         f"{data['processed'][data['processed']['hospitalized']==0]['age'].mean():.1f} anos")
            with col2:
                st.metric("Idade Média - Hospitalizados", 
                         f"{data['processed'][data['processed']['hospitalized']==1]['age'].mean():.1f} anos")
    
    safe_show_image("age_hospitalized", "Gráfico 2: Distribuição de Idade por Status de Hospitalização", fallback_age, width=700)
    
    st.markdown("Observa-se que a média de idade dos pacientes hospitalizados é significativamente maior, indicando a idade como um fator de risco importante.")

    st.subheader("Mapa de Calor de Correlação")
    
    def fallback_correlation():
        if data['processed'] is not None:
            correlations = data['processed'].corr()['hospitalized'].sort_values(ascending=False)
            correlations_translated = correlations.copy()
            correlations_translated.index = [TRANSLATION_DICT.get(idx, idx) for idx in correlations.index]
            st.dataframe(correlations_translated.head(10).to_frame('Correlação com Hospitalização'))
    
    safe_show_image("correlation_heatmap", "Gráfico 3: Correlação entre Sintomas/Comorbidades e Hospitalização", fallback_correlation, width=700)
    
    st.markdown("""
    As correlações mostram a relação entre as variáveis e o status de hospitalização.
    **Falta de ar** e **hipertensão** apresentam as correlações positivas mais fortes com a hospitalização.
    """)
    st.subheader("Amostra do Dataset Processado")
    # Traduzir dataset para exibição
    df_display = translate_dataframe(data['processed'].head())
    st.dataframe(df_display)

# --- Seção 2: Aprendizagem Supervisionada ---
elif selected_page == "🤖 Aprendizagem Supervisionada":
    st.header("🤖 Aprendizagem Supervisionada: Previsão de Hospitalização")
    st.markdown("""
    Utilizamos a **Regressão Logística** para classificar se um paciente será hospitalizado (1) ou não (0), com base em seus dados demográficos, sintomas e comorbidades.
    """)

    st.subheader("Métricas de Avaliação do Modelo")
    # Traduzir relatório de classificação
    classification_report_translated = data['classification_report'].copy()
    classification_report_translated.iloc[:, 0] = classification_report_translated.iloc[:, 0].map({
        'Não Hospitalizado': 'Não Hospitalizado',
        'Hospitalizado': 'Hospitalizado', 
        'accuracy': 'Acurácia',
        'macro avg': 'Média Macro',
        'weighted avg': 'Média Ponderada'
    }).fillna(classification_report_translated.iloc[:, 0])
    
    # Traduzir nomes das colunas
    classification_report_translated.columns = ['Classe', 'Precisão', 'Recall', 'F1-Score', 'Suporte']
    
    st.dataframe(classification_report_translated.set_index('Classe'))
    safe_show_image("confusion_matrix", "Matriz de Confusão do Modelo de Regressão Logística", width=700)
    
    # Extrair acurácia corretamente
    accuracy_value = get_accuracy_from_report(data['classification_report'])
    if accuracy_value:
        st.markdown(f"**Acurácia Geral do Modelo:** {accuracy_value:.4f}")
        st.markdown("""
        O modelo demonstrou alta performance, com acurácia próxima a 99%, indicando excelente capacidade de prever a necessidade de hospitalização.
        """)

    st.subheader("Importância das Features (Coeficientes do Modelo)")
    if models['feature_importance'] is not None:
        # Traduzir nomes das features
        feature_importance_translated = get_translated_feature_importance(models['feature_importance'])
        st.bar_chart(feature_importance_translated.head(10).sort_values())
        st.markdown("""
        Os coeficientes do modelo de Regressão Logística indicam a influência de cada variável na probabilidade de hospitalização.
        - Coeficientes positivos aumentam a chance de hospitalização.
        - Coeficientes negativos diminuem a chance de hospitalização.
        """)

    st.subheader("Simulador de Previsão")
    
    # Inicializar session_state
    if 'example_type' not in st.session_state:
        st.session_state.example_type = None
    
    # Botões de exemplo
    st.markdown("**🎯 Exemplos Pré-definidos:**")
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        if st.button("✅ Exemplo: Baixo Risco", use_container_width=True):
            st.session_state.example_type = "baixo_risco"
    
    with col_btn2:
        if st.button("� Eixemplo: Alto Risco", use_container_width=True):
            st.session_state.example_type = "alto_risco"
    
    with col_btn3:
        if st.button("🔄 Limpar Dados", use_container_width=True):
            st.session_state.example_type = "limpar"
    
    # Mostrar explicação do exemplo selecionado
    if st.session_state.example_type == "baixo_risco":
        st.info("� **Exemplo Baimxo Risco**: Paciente jovem (25 anos), totalmente vacinado, sem sintomas graves nem comorbidades.")
    elif st.session_state.example_type == "alto_risco":
        st.warning("📋 **Exemplo Alto Risco**: Paciente idoso (75 anos), não vacinado, com múltiplos sintomas e comorbidades.")
    elif st.session_state.example_type == "limpar":
        st.success("📋 **Dados Limpos**: Formulário resetado para valores padrão.")
    
    st.divider()
    
    # Definir valores padrão baseados no exemplo selecionado
    
    # Valores padrão para baixo risco (jovem, vacinado, sem sintomas/comorbidades)
    if st.session_state.example_type == "baixo_risco":
        default_age = 25
        default_gender = "Feminino"
        default_vax = "Totalmente Vacinado"
        default_symptoms = {
            'fever': True, 'cough': False, 'fatigue': False,
            'shortness_of_breath': False, 'loss_of_smell': True, 'headache': False
        }
        default_comorbidities = {
            'diabetes': False, 'hypertension': False, 'heart_disease': False,
            'asthma': False, 'cancer': False
        }
    # Valores padrão para alto risco (idoso, não vacinado, com sintomas/comorbidades)
    elif st.session_state.example_type == "alto_risco":
        default_age = 75
        default_gender = "Masculino"
        default_vax = "Não Vacinado"
        default_symptoms = {
            'fever': True, 'cough': True, 'fatigue': True,
            'shortness_of_breath': True, 'loss_of_smell': False, 'headache': True
        }
        default_comorbidities = {
            'diabetes': True, 'hypertension': True, 'heart_disease': True,
            'asthma': False, 'cancer': False
        }
    # Valores padrão limpos
    else:
        default_age = 50
        default_gender = "Feminino"
        default_vax = "Totalmente Vacinado"
        default_symptoms = {
            'fever': False, 'cough': False, 'fatigue': False,
            'shortness_of_breath': False, 'loss_of_smell': False, 'headache': False
        }
        default_comorbidities = {
            'diabetes': False, 'hypertension': False, 'heart_disease': False,
            'asthma': False, 'cancer': False
        }

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        # Coluna 1: Dados Demográficos
        with col1:
            st.markdown("**Dados Demográficos**")
            age = st.slider("Idade", 0, 100, default_age)
            gender_options = ["Feminino", "Masculino", "Outro"]
            gender_index = gender_options.index(default_gender) if default_gender in gender_options else 0
            gender = st.selectbox("Gênero", gender_options, index=gender_index)
            
            vax_options = ["Totalmente Vacinado", "Parcialmente Vacinado", "Não Vacinado", "Dose de Reforço"]
            vax_index = vax_options.index(default_vax) if default_vax in vax_options else 0
            vax_status = st.selectbox("Status de Vacinação", vax_options, index=vax_index)

        # Coluna 2: Sintomas
        with col2:
            st.markdown("**Sintomas**")
            symptoms = {}
            symptoms['fever'] = st.checkbox("Febre", value=default_symptoms['fever'])
            symptoms['cough'] = st.checkbox("Tosse", value=default_symptoms['cough'])
            symptoms['fatigue'] = st.checkbox("Fadiga", value=default_symptoms['fatigue'])
            symptoms['shortness_of_breath'] = st.checkbox("Falta de Ar", value=default_symptoms['shortness_of_breath'])
            symptoms['loss_of_smell'] = st.checkbox("Perda de Olfato", value=default_symptoms['loss_of_smell'])
            symptoms['headache'] = st.checkbox("Dor de Cabeça", value=default_symptoms['headache'])

        # Coluna 3: Comorbidades
        with col3:
            st.markdown("**Comorbidades**")
            comorbidities = {}
            comorbidities['diabetes'] = st.checkbox("Diabetes", value=default_comorbidities['diabetes'])
            comorbidities['hypertension'] = st.checkbox("Hipertensão", value=default_comorbidities['hypertension'])
            comorbidities['heart_disease'] = st.checkbox("Doença Cardíaca", value=default_comorbidities['heart_disease'])
            comorbidities['asthma'] = st.checkbox("Asma", value=default_comorbidities['asthma'])
            comorbidities['cancer'] = st.checkbox("Câncer", value=default_comorbidities['cancer'])
        
        submitted = st.form_submit_button("🔍 Prever Hospitalização", use_container_width=True)

    if submitted and models['lr'] is not None:
        try:
            # Preparar dados de entrada
            input_data = prepare_prediction_input(
                age, gender, vax_status, symptoms, comorbidities, 
                models['lr'].feature_names_in_
            )
            
            # Escalar idade
            input_data['age'] = scale_age(age, data['processed'])
            
            # Criar DataFrame para predição
            X_pred = pd.DataFrame([input_data])
            
            # Garantir que todas as colunas do modelo estão presentes
            missing_cols = set(models['lr'].feature_names_in_) - set(X_pred.columns)
            for col in missing_cols:
                X_pred[col] = 0
            
            # Reordenar colunas
            X_pred = X_pred[models['lr'].feature_names_in_]
            
            # Fazer predição
            prediction = models['lr'].predict(X_pred)[0]
            prediction_proba = models['lr'].predict_proba(X_pred)[0]
            
            # Mostrar resultados
            st.subheader("🎯 Resultado da Previsão")
            
            col_result1, col_result2 = st.columns(2)
            
            with col_result1:
                if prediction == 1:
                    st.error("**🚨 ALTO RISCO**\n\nO modelo prevê necessidade de **HOSPITALIZAÇÃO**")
                else:
                    st.success("**✅ BAIXO RISCO**\n\nO modelo prevê **NÃO HOSPITALIZAÇÃO**")
            
            with col_result2:
                st.metric("Probabilidade de Hospitalização", f"{prediction_proba[1]*100:.1f}%")
                st.metric("Probabilidade de Não Hospitalização", f"{prediction_proba[0]*100:.1f}%")
                
        except Exception as e:
            st.error(f"Erro na predição: {e}")
            st.info("Verifique se todos os modelos foram carregados corretamente.")

# --- Seção 3: Aprendizagem Não Supervisionada ---
elif selected_page == "🔍 Aprendizagem Não Supervisionada":
    st.header("🔍 Aprendizagem Não Supervisionada: Segmentação de Pacientes")
    st.markdown("""
    Utilizamos o algoritmo de **K-Means** para agrupar pacientes com características e perfis de risco semelhantes, sem rótulos pré-definidos.
    O objetivo é identificar **perfis de pacientes** que podem ser úteis para estratégias de saúde pública.
    """)

    st.subheader("Determinação do Número de Clusters (K)")
    safe_show_image("elbow_method", "Método do Cotovelo para K-Means", width=700)
    
    if models['kmeans'] is not None:
        st.markdown(f"O Método do Cotovelo sugeriu **K = {models['kmeans'].n_clusters}** como o número ideal de clusters.")

    st.subheader("Visualização dos Clusters (PCA)")
    safe_show_image("clusters_pca", "Visualização dos Clusters via Análise de Componentes Principais (PCA)", width=700)
    
    st.markdown("Os dados foram reduzidos a duas dimensões (PCA1 e PCA2) para visualização, mostrando a separação dos grupos.")

    st.subheader("Análise dos Perfis de Cluster")
    if data['clustered'] is not None:
        # Verificar se as colunas existem antes de tentar removê-las
        columns_to_drop = []
        if 'gender' in data['clustered'].columns:
            columns_to_drop.append('gender')
        if 'vaccination_status' in data['clustered'].columns:
            columns_to_drop.append('vaccination_status')
        
        cluster_data = data['clustered'].drop(columns=columns_to_drop, errors='ignore')
        if 'Cluster' in cluster_data.columns:
            cluster_analysis = cluster_data.groupby('Cluster').mean().T
            # Traduzir e formatar análise de clusters
            cluster_analysis_translated = format_cluster_analysis(cluster_analysis)
            st.dataframe(cluster_analysis_translated)
        else:
            st.warning("Coluna 'Cluster' não encontrada nos dados.")
    
    st.markdown("""
    A tabela acima mostra a média das características para cada grupo de pacientes. Analisando as médias, podemos inferir os perfis:
    
    - **Grupo 0:** Pacientes de meia-idade com perfil de risco moderado
    - **Grupo 1:** Pacientes jovens com baixo risco de complicações  
    - **Grupo 2:** Pacientes idosos com alto risco de hospitalização
    - **Grupo 3:** Pacientes adultos com perfil de risco variado
    
    Esta segmentação permite que o sistema de saúde direcione recursos e campanhas de conscientização de forma mais eficaz para cada grupo de risco.
    """)

# --- Seção 4: Sobre o Projeto ---
elif selected_page == "ℹ️ Sobre o Projeto":
    st.header("ℹ️ Sobre o Projeto")
    st.markdown("""
    Este projeto foi desenvolvido como Atividade Final do curso de Machine Learning Aplicado à Saúde.

    **Objetivo:** Desenvolver uma aplicação prática e interativa em Streamlit que demonstre a aplicação de técnicas de aprendizagem supervisionada e não supervisionada em um dataset real da área de saúde.

    **Dataset:**
    - **Nome:** COVID-19 Symptoms and Severity Prediction Dataset (Kaggle)
    - **Descrição:** Dataset sintético que simula dados clínicos de indivíduos afetados pela COVID-19, incluindo sintomas, comorbidades e status de hospitalização.

    **Técnicas de Machine Learning:**
    - **Supervisionada (Classificação):** **Regressão Logística** para prever a necessidade de hospitalização.
    - **Não Supervisionada (Agrupamento):** **K-Means** para segmentar pacientes em perfis de risco distintos.

    **Tecnologias Utilizadas:**
    - **Linguagem:** Python
    - **Análise de Dados/ML:** Pandas, NumPy, Scikit-learn
    - **Visualização:** Matplotlib, Seaborn, Yellowbrick
    - **Aplicação Web:** Streamlit
    """)
# --- Seção Padrão (caso nenhuma seja selecionada) ---
else:
    st.header("🏠 Bem-vindo ao Sistema de Análise COVID-19")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Objetivo do Projeto
        
        Este sistema utiliza **Machine Learning** para:
        - 📊 Analisar dados de pacientes COVID-19
        - 🤖 Prever necessidade de hospitalização
        - 🔍 Segmentar pacientes por perfil de risco
        - 📈 Fornecer insights para tomada de decisão
        """)
        
        st.info("👈 Use o menu lateral para navegar pelas seções")
    
    with col2:
        st.markdown("""
        ### 📋 Seções Disponíveis
        
        **📊 EDA**: Análise exploratória dos dados
        
        **🤖 Supervisionado**: Modelo de predição
        
        **🔍 Não Supervisionado**: Clustering de pacientes
        
        **ℹ️ Sobre**: Informações do projeto
        """)

# --- Rodapé da Sidebar ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Ferramentas")
st.sidebar.markdown("- Python 3.12")
st.sidebar.markdown("- Streamlit")
st.sidebar.markdown("- Scikit-learn")
st.sidebar.markdown("- Pandas")
