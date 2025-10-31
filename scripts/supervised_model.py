import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Carregar os dados pré-processados
df = pd.read_csv('../dataset/covid_processed.csv')

# 2. Preparar Features (X) e Target (y)
# A coluna 'hospitalized' será o alvo (Classificação Binária)
X = df.drop(columns=['hospitalized'])
y = df['hospitalized']

# 3. Dividir o dataset em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 4. Treinar o modelo de Regressão Logística
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

# 5. Avaliar o modelo
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=['Não Hospitalizado', 'Hospitalizado'], output_dict=True)
conf_matrix = confusion_matrix(y_test, y_pred)

print("--- Modelo de Aprendizagem Supervisionada (Regressão Logística) ---")
print(f"Acurácia: {accuracy:.4f}")
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred, target_names=['Não Hospitalizado', 'Hospitalizado']))
print("\nMatriz de Confusão:")
print(conf_matrix)

# 6. Análise de Importância de Features (Coeficientes)
feature_importance = pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False)

# 7. Salvar o modelo e os resultados
joblib.dump(model, '../models/logistic_regression_model.joblib')
joblib.dump(feature_importance, '../models/feature_importance_lr.joblib')

# 8. Visualização da Matriz de Confusão
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Não Hospitalizado', 'Hospitalizado'],
            yticklabels=['Não Hospitalizado', 'Hospitalizado'])
plt.title('Matriz de Confusão - Regressão Logística')
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.savefig('../dataset/eda_images/supervised_confusion_matrix.png')

print("\nModelo de Regressão Logística salvo em '../models/logistic_regression_model.joblib'")
print("Importância de Features salva em '../models/feature_importance_lr.joblib'")
print("Matriz de Confusão salva em '../dataset/eda_images/supervised_confusion_matrix.png'")

# Salvar o relatório de classificação em um arquivo para uso posterior no Streamlit
report_df = pd.DataFrame(report).transpose()
report_df.to_csv('../dataset/classification_report.csv')
print("Relatório de Classificação salvo em '../dataset/classification_report.csv'")
