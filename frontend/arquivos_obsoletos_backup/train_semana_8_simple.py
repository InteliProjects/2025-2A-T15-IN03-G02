#!/usr/bin/env python3
"""
Script para treinar o modelo da semana 8 com as features corretas
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import xgboost as xgb
from itertools import combinations

def generate_features_semana8_realistic(df):
    """
    Gera apenas as 26 features específicas necessárias para o modelo da semana 8
    baseado nas features que realmente estão sendo usadas pelo modelo treinado.
    """
    df_features = df.copy()
    epsilon = 1e-10
    
    # Features base disponíveis na semana 8
    base_features = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
    
    # Garantir que todas as features base existem
    for feature in base_features:
        if feature not in df_features.columns:
            df_features[feature] = 0.0
    
    # Lista das 26 features específicas que o modelo espera
    required_features = [
        'Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5',
        'Parcial_1_plus_Talleres', 'Parcial_1_Talleres_euclidean', 'all_features_median',
        'Parcial_1_Talleres_geom_mean', 'all_features_sum', 'all_features_mean',
        'Parcial_1_Talleres_harm_mean', 'Parcial_1_Quiz5_euclidean', 'Talleres_Quiz5_euclidean',
        'Talleres_sqrt', 'Parcial_1_sqrt', 'Talleres_Quiz3_euclidean', 'Talleres_plus_Quiz5',
        'Parcial_1_plus_Quiz5', 'Parcial_1_Quiz3_euclidean', 'Talleres_Quiz4_euclidean',
        'Talleres_plus_Quiz3', 'Parcial_1_plus_Quiz3', 'Parcial_1_Quiz4_euclidean'
    ]
    
    # Gerar features derivadas específicas
    
    # 1. Transformações unárias específicas
    df_features['Talleres_sqrt'] = np.sqrt(np.abs(df_features['Talleres']))
    df_features['Parcial_1_sqrt'] = np.sqrt(np.abs(df_features['Parcial_1']))
    
    # 2. Transformações binárias específicas
    # Parcial_1 + Talleres
    df_features['Parcial_1_plus_Talleres'] = df_features['Parcial_1'] + df_features['Talleres']
    df_features['Parcial_1_Talleres_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Talleres']**2)
    df_features['Parcial_1_Talleres_geom_mean'] = np.sqrt(np.abs(df_features['Parcial_1'] * df_features['Talleres']))
    df_features['Parcial_1_Talleres_harm_mean'] = 2 / (1/(np.abs(df_features['Parcial_1']) + epsilon) + 1/(np.abs(df_features['Talleres']) + epsilon))
    
    # Quiz5 relacionadas
    df_features['Parcial_1_Quiz5_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz5']**2)
    df_features['Talleres_Quiz5_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz5']**2)
    df_features['Talleres_plus_Quiz5'] = df_features['Talleres'] + df_features['Quiz5']
    df_features['Parcial_1_plus_Quiz5'] = df_features['Parcial_1'] + df_features['Quiz5']
    
    # Quiz3 relacionadas
    df_features['Talleres_Quiz3_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz3']**2)
    df_features['Parcial_1_Quiz3_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz3']**2)
    df_features['Talleres_plus_Quiz3'] = df_features['Talleres'] + df_features['Quiz3']
    df_features['Parcial_1_plus_Quiz3'] = df_features['Parcial_1'] + df_features['Quiz3']
    
    # Quiz4 relacionadas
    df_features['Talleres_Quiz4_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz4']**2)
    df_features['Parcial_1_Quiz4_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz4']**2)
    
    # 3. Transformações agregadas
    df_features['all_features_sum'] = df_features[base_features].sum(axis=1)
    df_features['all_features_mean'] = df_features[base_features].mean(axis=1)
    df_features['all_features_median'] = df_features[base_features].median(axis=1)
    
    # Retornar apenas as features necessárias na ordem correta
    return df_features[required_features]

def main():
    print("🚀 Iniciando treinamento do modelo da semana 8...")
    
    # Carregar dados
    print("📊 Carregando dados...")
    try:
        df = pd.read_csv('../notebooks/data23-2s-limpo.csv')
        print(f"✅ Dados carregados: {df.shape}")
    except FileNotFoundError:
        print("❌ Arquivo data23-2s-limpo.csv não encontrado. Tentando outro...")
        try:
            df = pd.read_csv('../notebooks/dados/data23-2s-limpo.csv')
            print(f"✅ Dados carregados: {df.shape}")
        except FileNotFoundError:
            print("❌ Não foi possível encontrar o arquivo de dados.")
            return
    
    print("\nColunas disponíveis:")
    print(df.columns.tolist())
    
    # Verificar se a coluna target existe
    target_col = 'Status_Semestre'
    if target_col not in df.columns:
        # Tentar outras possíveis colunas de target
        possible_targets = ['Status', 'Status_Final', 'target', 'Target', 'Aprobo', 'Calificación_Oficial']
        for col in possible_targets:
            if col in df.columns:
                target_col = col
                break
        else:
            print(f"❌ Coluna target não encontrada. Colunas disponíveis: {df.columns.tolist()}")
            return
    
    print(f"🎯 Usando coluna target: {target_col}")
    
    # Preparar dados para semana 8
    features_base = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
    
    # Verificar se as features base existem
    missing_features = [f for f in features_base if f not in df.columns]
    if missing_features:
        print(f"❌ Features faltando: {missing_features}")
        print(f"Colunas disponíveis: {df.columns.tolist()}")
        return
    
    # Filtrar dados válidos
    df_clean = df.dropna(subset=features_base + [target_col]).copy()
    print(f"📊 Dados após limpeza: {df_clean.shape}")
    
    # Gerar features
    print("🔧 Gerando features...")
    X = generate_features_semana8_realistic(df_clean[features_base])
    print(f"✅ Features geradas: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Preparar target
    y = df_clean[target_col].copy()
    
    # Mapear status para binário (assumindo que 'Aprobado' = 0, 'Reprobado' = 1)
    if y.dtype == 'object':
        unique_values = y.unique()
        print(f"Valores únicos no target: {unique_values}")
        
        # Mapear para binário
        if 'Aprobado' in unique_values:
            y = y.map({'Aprobado': 0, 'Reprobado': 1})
        elif 'APROBADO' in unique_values:
            y = y.map({'APROBADO': 0, 'REPROBADO': 1})
        else:
            # Se não são strings conhecidas, assumir que 0 = aprovado, 1 = reprovado
            print(f"Mapeamento automático de valores: {dict(zip(unique_values, range(len(unique_values))))}")
    else:
        # Se é numérico, assumir que 1 = aprovado, 0 = reprovado (inverter para nosso padrão)
        unique_values = y.unique()
        print(f"Valores únicos no target (numérico): {unique_values}")
        if set(unique_values).issubset({0, 1}):
            # Inverter: se 1 = aprovado no dataset, converter para 0 = aprovado no nosso modelo
            y = 1 - y
    
    print(f"Distribuição do target: {y.value_counts().to_dict()}")
    
    # Dividir dados
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Dados de treinamento: {X_train.shape}")
    print(f"📊 Dados de teste: {X_test.shape}")
    
    # Treinar modelo XGBoost
    print("🤖 Treinando modelo XGBoost...")
    
    # Calcular peso para balanceamento
    aprovados = sum(y_train == 0)
    reprovados = sum(y_train == 1)
    scale_pos_weight = aprovados / reprovados if reprovados > 0 else 1
    
    print(f"Aprovados: {aprovados}, Reprovados: {reprovados}")
    print(f"Scale pos weight: {scale_pos_weight:.4f}")
    
    modelo = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    modelo.fit(X_train, y_train)
    
    # Avaliar modelo
    print("📈 Avaliando modelo...")
    y_pred = modelo.predict(X_test)
    y_pred_proba = modelo.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"✅ Acurácia: {accuracy:.4f}")
    print(f"✅ F1-Score: {f1:.4f}")
    
    print("\n📊 Relatório de classificação:")
    print(classification_report(y_test, y_pred, target_names=['Aprovado', 'Reprobado']))
    
    print("\n📊 Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    
    # Salvar modelo e metadados
    print("💾 Salvando modelo...")
    
    # Salvar modelo
    with open('xgb_model_semana_8_without_smote.pkl', 'wb') as f:
        pickle.dump(modelo, f)
    
    # Salvar colunas treinadas
    with open('colunas_treinadas_semana_8.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)
    
    print("✅ Modelo da semana 8 treinado e salvo com sucesso!")
    print(f"📁 Arquivos salvos:")
    print(f"   - xgb_model_semana_8_without_smote.pkl")
    print(f"   - colunas_treinadas_semana_8.pkl")
    
    # Testar predição de exemplo
    print("\n🧪 Testando predição de exemplo...")
    exemplo = X_test.iloc[0:1]
    pred = modelo.predict(exemplo)[0]
    proba = modelo.predict_proba(exemplo)[0]
    
    print(f"Exemplo: {exemplo.iloc[0].to_dict()}")
    print(f"Predição: {'Aprovado' if pred == 0 else 'Reprobado'}")
    print(f"Probabilidades: Aprovado={proba[0]:.3f}, Reprobado={proba[1]:.3f}")

if __name__ == "__main__":
    main()