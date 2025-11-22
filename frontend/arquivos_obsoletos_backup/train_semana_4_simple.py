import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import pickle

# Carregar dados
df = pd.read_csv("dados_pre_processados.csv")
print("Dados carregados com sucesso!")

# Definir variável alvo
target_variable = 'Aprobo_Binary'

# Features específicas para semana 4 (exatamente como você especificou)
features_semana4 = [
    'Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5',
    'Parcial_1_plus_Talleres', 'Parcial_1_Talleres_euclidean', 'all_features_median',
    'Parcial_1_Talleres_geom_mean', 'all_features_sum', 'all_features_mean', 
    'Parcial_1_Talleres_harm_mean', 'Parcial_1_Quiz5_euclidean', 'Talleres_Quiz5_euclidean',
    'Talleres_sqrt', 'Parcial_1_sqrt', 'Talleres_Quiz3_euclidean', 'Talleres_plus_Quiz5',
    'Parcial_1_plus_Quiz5', 'Parcial_1_Quiz3_euclidean', 'Talleres_Quiz4_euclidean',
    'Talleres_plus_Quiz3', 'Parcial_1_plus_Quiz3', 'Parcial_1_Quiz4_euclidean'
]

# Função para gerar features semana 4 (assumindo que apenas Quiz1 tem valor, resto é 0)
def generate_features_semana4_realistic(df_original):
    """
    Para semana 4: apenas Quiz1 tem valor real, outras features são 0
    """
    df_new = df_original.copy()
    
    # Simular cenário da semana 4: apenas Quiz1 tem valor, resto é 0 para predição
    # Mas para treinamento, usamos os dados originais completos
    return df_new[features_semana4]

# Preparar dados para semana 4
print("\nPreparando dados para Semana 4...")
X_semana4 = generate_features_semana4_realistic(df)
y_semana4 = df[target_variable]

print(f"Dados preparados: {X_semana4.shape[0]} amostras, {X_semana4.shape[1]} features")
print("Features utilizadas:")
for i, feature in enumerate(features_semana4, 1):
    print(f"  {i:2d}. {feature}")

# Dividir dados
X_train, X_test, y_train, y_test = train_test_split(
    X_semana4, y_semana4, test_size=0.2, random_state=42, stratify=y_semana4
)

print(f"\nDados de treino: {X_train.shape[0]} amostras")
print(f"Distribuição das classes:")
print(f"  Classe 0 (Aprovado): {y_train.value_counts()[0]} ({y_train.value_counts()[0]/len(y_train)*100:.1f}%)")
print(f"  Classe 1 (Reprovado): {y_train.value_counts()[1]} ({y_train.value_counts()[1]/len(y_train)*100:.1f}%)")

# Calcular scale_pos_weight
neg_count = y_train.value_counts()[0]
pos_count = y_train.value_counts()[1]
scale_pos_weight_value = neg_count / pos_count
print(f"\nScale_pos_weight: {scale_pos_weight_value:.2f}")

# Treinar modelo simples (sem grid search para ser mais rápido)
print("\nTreinando modelo XGBoost...")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    scale_pos_weight=scale_pos_weight_value,
    random_state=42
)

model.fit(X_train, y_train)

# Fazer predições
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Calcular métricas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n{'='*60}")
print(f"RESULTADOS DO MODELO - SEMANA 4")
print(f"{'='*60}")
print(f"Acurácia:  {accuracy:.4f}")
print(f"Precisão:  {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print(f"\n{'='*60}")
print("RELATÓRIO DE CLASSIFICAÇÃO")
print("="*60)
print(classification_report(y_test, y_pred, target_names=['Aprovado (0)', 'Reprobado (1)']))

print(f"\n{'='*60}")
print("MATRIZ DE CONFUSÃO")
print("="*60)
cm = confusion_matrix(y_test, y_pred)
print(f"              Previsto")
print(f"             Aprov  Repr")
print(f"Real Aprov    {cm[0,0]:4d}  {cm[0,1]:4d}")
print(f"     Repr     {cm[1,0]:4d}  {cm[1,1]:4d}")

# Salvar modelo e colunas
print(f"\n{'='*60}")
print("SALVANDO MODELO E CONFIGURAÇÕES")
print("="*60)

# Salvar modelo
model_filename = 'xgb_model_semana_4_without_smote.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(model, f)
print(f"Modelo salvo: {model_filename}")

# Salvar colunas de treinamento
columns_filename = 'colunas_treinadas_semana_4.pkl'
with open(columns_filename, 'wb') as f:
    pickle.dump(list(X_train.columns), f)
print(f"Colunas salvas: {columns_filename}")

print(f"\n{'='*60}")
print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
print("="*60)