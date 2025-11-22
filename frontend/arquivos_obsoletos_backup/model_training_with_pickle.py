import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# 1. Carregar os dados pré-processados
try:
    df = pd.read_csv("dados_pre_processados.csv")
    print("Arquivo CSV 'dados_pre_processados.csv' carregado com sucesso.")
except FileNotFoundError:
    print("Erro: O arquivo 'dados_pre_processados.csv' não foi encontrado.")
    exit()

# 2. Definir a variável alvo
target_variable = 'Aprobo_Binary'
columns_to_drop_base = ['Grupo', 'Calificación_Oficial', 'Aprobo', 'Cuánto mejora?']

# 3. Seleção de Features Semana 4 - Usando apenas as features específicas mencionadas
# Para semana 4, assumimos que todas as features base (exceto Quiz1) são 0, e geramos as features derivadas necessárias
base_features_semana4 = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
features_semana4 = [
    'Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5',
    'Parcial_1_plus_Talleres', 'Parcial_1_Talleres_euclidean', 'all_features_median',
    'Parcial_1_Talleres_geom_mean', 'all_features_sum', 'all_features_mean', 
    'Parcial_1_Talleres_harm_mean', 'Parcial_1_Quiz5_euclidean', 'Talleres_Quiz5_euclidean',
    'Talleres_sqrt', 'Parcial_1_sqrt', 'Talleres_Quiz3_euclidean', 'Talleres_plus_Quiz5',
    'Parcial_1_plus_Quiz5', 'Parcial_1_Quiz3_euclidean', 'Talleres_Quiz4_euclidean',
    'Talleres_plus_Quiz3', 'Parcial_1_plus_Quiz3', 'Parcial_1_Quiz4_euclidean'
]

# 4. Seleção de Features Semana 8
base_features_semana8 = ['Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Parcial_1']
features_semana8 = [col for col in df.columns if any(f in col for f in base_features_semana8) 
                    and target_variable not in col and col not in columns_to_drop_base]

# Função para salvar o modelo em formato pickle
def save_model_to_pickle(model, filename):
    try:
        with open(filename, 'wb') as f:
            pickle.dump(model, f)
        print(f"Modelo salvo em {filename}")
    except Exception as e:
        print(f"Erro ao salvar o modelo em {filename}: {e}")

# Função para carregar o modelo em formato pickle (para demonstração)
def load_model_from_pickle(filename):
    try:
        with open(filename, 'rb') as f:
            model = pickle.load(f)
        print(f"Modelo carregado de {filename}")
        return model
    except FileNotFoundError:
        print(f"Erro: O arquivo {filename} não foi encontrado.")
        return None
    except Exception as e:
        print(f"Erro ao carregar o modelo de {filename}: {e}")
        return None

# Função para gerar features específicas para semana 4
def generate_features_semana4(df):
    """
    Gera as features específicas para o modelo da semana 4.
    Para semana 4, assumimos que apenas Quiz1 tem valor real, outras features base são 0.
    """
    df_features = df.copy()
    epsilon = 1e-10
    
    # Garantir que todas as features base existam
    base_features = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
    for feature in base_features:
        if feature not in df_features.columns:
            df_features[feature] = 0.0
    
    # Para semana 4: definir todas as features como 0, exceto Quiz1
    df_features['Parcial_1'] = 0.0
    df_features['Talleres'] = 0.0
    df_features['Quiz2'] = 0.0
    df_features['Quiz3'] = 0.0
    df_features['Quiz4'] = 0.0
    df_features['Quiz5'] = 0.0
    # Quiz1 mantém o valor original
    
    # Gerar features derivadas necessárias
    parcial1 = df_features['Parcial_1'].fillna(0)
    talleres = df_features['Talleres'].fillna(0)
    quiz1 = df_features['Quiz1'].fillna(0)
    quiz3 = df_features['Quiz3'].fillna(0)
    quiz4 = df_features['Quiz4'].fillna(0)
    quiz5 = df_features['Quiz5'].fillna(0)
    
    # Features binárias específicas
    df_features['Parcial_1_plus_Talleres'] = parcial1 + talleres
    df_features['Parcial_1_Talleres_euclidean'] = np.sqrt(parcial1**2 + talleres**2)
    df_features['Parcial_1_Talleres_geom_mean'] = np.sqrt(np.abs(parcial1 * talleres))
    df_features['Parcial_1_Talleres_harm_mean'] = 2 / (1/(np.abs(parcial1) + epsilon) + 1/(np.abs(talleres) + epsilon))
    df_features['Parcial_1_Quiz5_euclidean'] = np.sqrt(parcial1**2 + quiz5**2)
    df_features['Talleres_Quiz5_euclidean'] = np.sqrt(talleres**2 + quiz5**2)
    df_features['Talleres_Quiz3_euclidean'] = np.sqrt(talleres**2 + quiz3**2)
    df_features['Talleres_plus_Quiz5'] = talleres + quiz5
    df_features['Parcial_1_plus_Quiz5'] = parcial1 + quiz5
    df_features['Parcial_1_Quiz3_euclidean'] = np.sqrt(parcial1**2 + quiz3**2)
    df_features['Talleres_Quiz4_euclidean'] = np.sqrt(talleres**2 + quiz4**2)
    df_features['Talleres_plus_Quiz3'] = talleres + quiz3
    df_features['Parcial_1_plus_Quiz3'] = parcial1 + quiz3
    df_features['Parcial_1_Quiz4_euclidean'] = np.sqrt(parcial1**2 + quiz4**2)
    
    # Features unárias específicas
    df_features['Talleres_sqrt'] = np.sqrt(np.abs(talleres))
    df_features['Parcial_1_sqrt'] = np.sqrt(np.abs(parcial1))
    
    # Features complexas específicas
    df_features['all_features_sum'] = df_features[base_features].fillna(0).sum(axis=1)
    df_features['all_features_mean'] = df_features[base_features].fillna(0).mean(axis=1)
    df_features['all_features_median'] = df_features[base_features].fillna(0).median(axis=1)
    
    return df_features

# 5. Função para treinar SEM SMOTE
def train_without_smote(X_data, y_data, week_name):
    print(f"\n{'='*60}")
    print(f"  {week_name.upper()} - SEM SMOTE (Scale Pos Weight)")
    print(f"{'='*60}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )
    
    print(f"\nDados de treino: {X_train.shape[0]} amostras")
    print(f"Distribuição das classes:")
    print(f"  Classe 0 (Aprovado): {y_train.value_counts()[0]} ({y_train.value_counts()[0]/len(y_train)*100:.1f}%)")
    print(f"  Classe 1 (Reprovado): {y_train.value_counts()[1]} ({y_train.value_counts()[1]/len(y_train)*100:.1f}%)")
    
    neg_count = y_train.value_counts()[0]
    pos_count = y_train.value_counts()[1]
    scale_pos_weight_value = neg_count / pos_count
    print(f"\nScale_pos_weight calculado: {scale_pos_weight_value:.2f}")
    
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        seed=42,
        scale_pos_weight=scale_pos_weight_value
    )
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        scoring='f1',
        cv=3,
        verbose=0,
        n_jobs=-1
    )
    
    print("\nTreinando modelo SEM SMOTE...")
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

    save_model_to_pickle(best_model, f'xgb_model_{week_name.lower().replace(" ", "_")}_without_smote.pkl')
    
    # Salvar também as colunas de treinamento
    week_number = week_name.lower().replace("semana ", "").replace(" ", "_")
    columns_filename = f'colunas_treinadas_semana_{week_number}.pkl'
    try:
        with open(columns_filename, 'wb') as f:
            pickle.dump(list(X_train.columns), f)
        print(f"Colunas de treinamento salvas em {columns_filename}")
    except Exception as e:
        print(f"Erro ao salvar colunas: {e}")
    
    return {
        'model': best_model,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'best_params': grid_search.best_params_
    }

# 6. Função para treinar COM SMOTE
def train_with_smote(X_data, y_data, week_name):
    print(f"\n{'='*60}")
    print(f"  {week_name.upper()} - COM SMOTE")
    print(f"{'='*60}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )
    
    print(f"\nDados de treino ANTES do SMOTE: {X_train.shape[0]} amostras")
    print(f"Distribuição das classes:")
    print(f"  Classe 0 (Aprovado): {y_train.value_counts()[0]} ({y_train.value_counts()[0]/len(y_train)*100:.1f}%)")
    print(f"  Classe 1 (Reprovado): {y_train.value_counts()[1]} ({y_train.value_counts()[1]/len(y_train)*100:.1f}%)")
    
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"\nDados de treino DEPOIS do SMOTE: {X_train_balanced.shape[0]} amostras")
    print(f"Distribuição das classes:")
    y_balanced_counts = pd.Series(y_train_balanced).value_counts()
    print(f"  Classe 0 (Aprovado): {y_balanced_counts[0]} ({y_balanced_counts[0]/len(y_train_balanced)*100:.1f}%)")
    print(f"  Classe 1 (Reprovado): {y_balanced_counts[1]} ({y_balanced_counts[1]/len(y_train_balanced)*100:.1f}%)")
    
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        seed=42
    )
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        scoring='f1',
        cv=3,
        verbose=0,
        n_jobs=-1
    )
    
    print("\nTreinando modelo COM SMOTE...")
    grid_search.fit(X_train_balanced, y_train_balanced)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

    save_model_to_pickle(best_model, f'xgb_model_{week_name.lower().replace(" ", "_")}_with_smote.pkl')
    
    return {
        'model': best_model,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'best_params': grid_search.best_params_
    }

# 7. Função para exibir resultados e comparação
def display_results_and_comparison(results_without, results_with, week_name):
    print(f"\n{'#'*60}")
    print(f"  COMPARAÇÃO DE RESULTADOS - {week_name.upper()}")
    print(f"{'#'*60}")
    
    # Calcular métricas para ambos
    metrics = {}
    for name, results in [('SEM SMOTE', results_without), ('COM SMOTE', results_with)]:
        y_test = results['y_test']
        y_pred = results['y_pred']
        y_pred_proba = results['y_pred_proba']
        
        metrics[name] = {
            'Acurácia': accuracy_score(y_test, y_pred),
            'Precisão': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'AUC': roc_auc_score(y_test, y_pred_proba)
        }
    
    # Exibir tabela comparativa
    print("\n" + "="*60)
    print(f"{'MÉTRICA':<20} {'SEM SMOTE':<15} {'COM SMOTE':<15} {'DIFERENÇA':<10}")
    print("="*60)
    
    for metric in ['Acurácia', 'Precisão', 'Recall', 'F1-Score', 'AUC']:
        sem = metrics['SEM SMOTE'][metric]
        com = metrics['COM SMOTE'][metric]
        diff = com - sem
        symbol = '↑' if diff > 0 else '↓' if diff < 0 else '='
        
        print(f"{metric:<20} {sem:<15.4f} {com:<15.4f} {diff:>+.4f} {symbol}")
    
    print("="*60)
    
    # Melhores hiperparâmetros
    print(f"\nMelhores hiperparâmetros SEM SMOTE:")
    print(results_without['best_params'])
    print(f"\nMelhores hiperparâmetros COM SMOTE:")
    print(results_with['best_params'])
    
    # Relatórios de classificação
    print(f"\n{'='*60}")
    print("RELATÓRIO DE CLASSIFICAÇÃO - SEM SMOTE")
    print("="*60)
    print(classification_report(results_without['y_test'], results_without['y_pred'], 
                                target_names=['Aprovado (0)', 'Reprovado (1)']))
    
    print(f"\n{'='*60}")
    print("RELATÓRIO DE CLASSIFICAÇÃO - COM SMOTE")
    print("="*60)
    print(classification_report(results_with['y_test'], results_with['y_pred'], 
                                target_names=['Aprovado (0)', 'Reprovado (1)']))
    
    # Matrizes de confusão lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Matriz SEM SMOTE
    cm_without = confusion_matrix(results_without['y_test'], results_without['y_pred'])
    sns.heatmap(cm_without, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Aprovado', 'Reprovado'], 
                yticklabels=['Aprovado', 'Reprovado'])
    axes[0].set_xlabel('Previsto')
    axes[0].set_ylabel('Real')
    axes[0].set_title(f'Matriz de Confusão - SEM SMOTE\n{week_name.capitalize()}')
    
    # Matriz COM SMOTE
    cm_with = confusion_matrix(results_with['y_test'], results_with['y_pred'])
    sns.heatmap(cm_with, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Aprovado', 'Reprovado'], 
                yticklabels=['Aprovado', 'Reprovado'])
    axes[1].set_xlabel('Previsto')
    axes[1].set_ylabel('Real')
    axes[1].set_title(f'Matriz de Confusão - COM SMOTE\n{week_name.capitalize()}')
    
    plt.tight_layout()
    # plt.show() # Comentar para evitar que o plot bloqueie a execução em ambientes não-interativos

# 8. EXECUTAR ANÁLISE PARA SEMANA 4
print("\n" + "#"*60)
print("#" + " "*58 + "#")
print("#" + " "*15 + "ANÁLISE: SEMANA 4" + " "*26 + "#")
print("#" + " "*58 + "#")
print("#"*60)

# Preparar dados para semana 4 com a lógica específica
print("Preparando dados específicos para Semana 4...")
df_semana4_processed = generate_features_semana4(df)
X_semana4 = df_semana4_processed[features_semana4]
y_semana4 = df[target_variable]

print(f"Dados da Semana 4 preparados: {X_semana4.shape[0]} amostras, {X_semana4.shape[1]} features")
print("Features utilizadas para Semana 4:")
for i, feature in enumerate(features_semana4, 1):
    print(f"  {i:2d}. {feature}")

results_s4_without = train_without_smote(X_semana4, y_semana4, 'Semana 4')
results_s4_with = train_with_smote(X_semana4, y_semana4, 'Semana 4')
display_results_and_comparison(results_s4_without, results_s4_with, 'Semana 4')

# 9. EXECUTAR ANÁLISE PARA SEMANA 8
print("\n\n" + "#"*60)
print("#" + " "*58 + "#")
print("#" + " "*15 + "ANÁLISE: SEMANA 8" + " "*26 + "#")
print("#" + " "*58 + "#")
print("#"*60)

X_semana8 = df[features_semana8]
y_semana8 = df[target_variable]

results_s8_without = train_without_smote(X_semana8, y_semana8, 'Semana 8')
results_s8_with = train_with_smote(X_semana8, y_semana8, 'Semana 8')
display_results_and_comparison(results_s8_without, results_s8_with, 'Semana 8')

print("\n" + "="*60)
print("ANÁLISE COMPLETA FINALIZADA")
print("="*60)

