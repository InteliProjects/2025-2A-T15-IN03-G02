#!/usr/bin/env python3
"""
Script corrigido para treinar o modelo da semana 8 com balanceamento adequado
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from itertools import combinations

def generate_features_semana8_realistic(df):
    """
    Gera apenas as 26 features específicas necessárias para o modelo da semana 8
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
    print("🚀 Iniciando treinamento CORRIGIDO do modelo da semana 8...")
    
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
    
    print("\\nColunas disponíveis:")
    print(df.columns.tolist())
    
    # Usar coluna target correta
    target_col = 'Aprobo'
    if target_col not in df.columns:
        print(f"❌ Coluna target {target_col} não encontrada. Colunas disponíveis: {df.columns.tolist()}")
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
    
    # Preparar target COM CORREÇÃO
    y = df_clean[target_col].copy()
    
    # CORREÇÃO CRÍTICA: Inverter os labels
    # Dataset: 1=Aprovado, 0=Reprovado
    # Modelo: 0=Aprovado, 1=Reprovado
    print(f"\\n📊 Distribuição original do target:")
    print(f"  1 (Aprovado no dataset): {sum(y == 1)}")
    print(f"  0 (Reprovado no dataset): {sum(y == 0)}")
    
    print("🔄 Aplicando correção de labels...")
    y = 1 - y  # Inverter: 1->0 (aprovado), 0->1 (reprovado)
    
    print(f"📊 Distribuição após correção:")
    print(f"  0 (Aprovado no modelo): {sum(y == 0)}")  
    print(f"  1 (Reprovado no modelo): {sum(y == 1)}")
    
    # Detectar desbalanceamento extremo
    min_class_count = min(sum(y == 0), sum(y == 1))
    min_class_ratio = min_class_count / len(y)
    
    print(f"\\n⚠️  Ratio da classe minoritária: {min_class_ratio:.1%}")
    
    if min_class_ratio < 0.05:
        print("🔧 Dataset extremamente desbalanceado detectado!")
        
        if min_class_count >= 2:
            print("Aplicando SMOTE...")
            # Aplicar SMOTE
            smote = SMOTE(random_state=42, k_neighbors=min(min_class_count-1, 1))
            X_balanced, y_balanced = smote.fit_resample(X, y)
            
            print(f"📊 Após SMOTE:")
            print(f"  Shape: {X_balanced.shape}")
            print(f"  Aprovados: {sum(y_balanced == 0)}")
            print(f"  Reprovados: {sum(y_balanced == 1)}")
            
            X, y = X_balanced, y_balanced
        else:
            print(f"⚠️  Apenas {min_class_count} exemplo(s) da classe minoritária!")
            print("Não é possível aplicar SMOTE. Usando balanceamento por peso no modelo.")
            
            # Criar alguns exemplos sintéticos simples manualmente
            if min_class_count <= 2:
                print("Criando exemplos sintéticos básicos...")
                minority_class = 1 if sum(y == 1) <= 2 else 0
                minority_indices = y[y == minority_class].index
                
                # Criar 5 variações para cada exemplo minoritário
                synthetic_examples = []
                synthetic_labels = []
                
                for idx in minority_indices:
                    minority_features = X.iloc[idx].copy()
                    
                    for i in range(5):
                        noise = np.random.normal(0, 0.1, len(minority_features))
                        synthetic_example = minority_features + noise
                        # Garantir que valores não ficam negativos
                        synthetic_example = np.maximum(synthetic_example, 0)
                        synthetic_examples.append(synthetic_example)
                        synthetic_labels.append(minority_class)
                
                # Adicionar ao dataset
                synthetic_df = pd.DataFrame(synthetic_examples, columns=X.columns)
                X = pd.concat([X, synthetic_df], ignore_index=True)
                y = pd.concat([y, pd.Series(synthetic_labels)], ignore_index=True)
                
                print(f"📊 Após criar exemplos sintéticos:")
                print(f"  Shape: {X.shape}")
                print(f"  Aprovados: {sum(y == 0)}")
                print(f"  Reprovados: {sum(y == 1)}")
    
    # Dividir dados
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Dados de treinamento: {X_train.shape}")
    print(f"📊 Dados de teste: {X_test.shape}")
    
    # Treinar modelo XGBoost
    print("🤖 Treinando modelo XGBoost...")
    
    # Calcular peso para balanceamento adicional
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
    
    print("\\n📊 Relatório de classificação:")
    print(classification_report(y_test, y_pred, target_names=['Aprovado', 'Reprobado']))
    
    print("\\n📊 Matriz de confusão:")
    print(confusion_matrix(y_test, y_pred))
    
    # Salvar modelo e metadados
    print("💾 Salvando modelo...")
    
    # Salvar modelo
    with open('xgb_model_semana_8_without_smote.pkl', 'wb') as f:
        pickle.dump(modelo, f)
    
    # Salvar colunas treinadas
    with open('colunas_treinadas_semana_8.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)
    
    print("✅ Modelo da semana 8 CORRIGIDO e salvo com sucesso!")
    print(f"📁 Arquivos salvos:")
    print(f"   - xgb_model_semana_8_without_smote.pkl")
    print(f"   - colunas_treinadas_semana_8.pkl")
    
    # Testar predição de exemplo com valores extremos
    print("\\n🧪 Testando predições extremas...")
    
    # Teste 1: Estudante com notas baixas (deveria reprovar)
    input_baixo = {'Parcial_1': 1.0, 'Talleres': 1.0, 'Quiz1': 1.0, 'Quiz2': 1.0, 'Quiz3': 1.0, 'Quiz4': 1.0, 'Quiz5': 1.0}
    df_baixo = pd.DataFrame([input_baixo])
    df_proc_baixo = generate_features_semana8_realistic(df_baixo)
    pred_baixo = modelo.predict(df_proc_baixo)[0]
    prob_baixo = modelo.predict_proba(df_proc_baixo)[0]
    
    print(f"\\n📉 Notas baixas (1.0): {'Aprovado' if pred_baixo == 0 else 'Reprovado'}")
    print(f"   Probabilidades: Aprovado={prob_baixo[0]:.3f}, Reprovado={prob_baixo[1]:.3f}")
    
    # Teste 2: Estudante com notas altas (deveria aprovar)
    input_alto = {'Parcial_1': 5.0, 'Talleres': 5.0, 'Quiz1': 5.0, 'Quiz2': 5.0, 'Quiz3': 5.0, 'Quiz4': 5.0, 'Quiz5': 5.0}
    df_alto = pd.DataFrame([input_alto])
    df_proc_alto = generate_features_semana8_realistic(df_alto)
    pred_alto = modelo.predict(df_proc_alto)[0]
    prob_alto = modelo.predict_proba(df_proc_alto)[0]
    
    print(f"\\n📈 Notas altas (5.0): {'Aprovado' if pred_alto == 0 else 'Reprovado'}")
    print(f"   Probabilidades: Aprovado={prob_alto[0]:.3f}, Reprovado={prob_alto[1]:.3f}")
    
    # Teste 3: Estudante médio
    input_medio = {'Parcial_1': 3.0, 'Talleres': 3.0, 'Quiz1': 3.0, 'Quiz2': 3.0, 'Quiz3': 3.0, 'Quiz4': 3.0, 'Quiz5': 3.0}
    df_medio = pd.DataFrame([input_medio])
    df_proc_medio = generate_features_semana8_realistic(df_medio)
    pred_medio = modelo.predict(df_proc_medio)[0]
    prob_medio = modelo.predict_proba(df_proc_medio)[0]
    
    print(f"\\n📊 Notas médias (3.0): {'Aprovado' if pred_medio == 0 else 'Reprovado'}")
    print(f"   Probabilidades: Aprovado={prob_medio[0]:.3f}, Reprovado={prob_medio[1]:.3f}")

if __name__ == "__main__":
    main()