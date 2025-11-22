#!/usr/bin/env python3
"""
Script CORRETO para treinar o modelo da semana 8
IMPORTANTE: Na semana 8, usar as features especificadas pelo usuário
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
import xgboost as xgb
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 80)
    print("🚀 TREINAMENTO MODELO SEMANA 8 - FEATURES SELECIONADAS")
    print("=" * 80)

    # Carregar dados pré-processados
    print("\n📊 Carregando dados pré-processados...")
    try:
        df = pd.read_csv('dados_pre_processados.csv')
        print(f"✅ Dados carregados: {df.shape}")
    except FileNotFoundError:
        print("❌ Arquivo dados_pre_processados.csv não encontrado!")
        return

    print(f"\nColunas disponíveis: {len(df.columns)}")
    print(f"Total de registros: {len(df)}")

    # Verificar coluna target
    if 'Aprobo' not in df.columns:
        print("❌ Coluna 'Aprobo' não encontrada!")
        return

    # =================================================================
    # SEMANA 8: USAR FEATURES ESPECIFICADAS
    # =================================================================
    print("\n" + "=" * 80)
    print("📝 FEATURES PARA SEMANA 8 (conforme especificação):")
    print("=" * 80)

    # FEATURES ESPECIFICADAS PELO USUÁRIO
    features_to_use = [
        'Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5',
        'Parcial_1_plus_Talleres', 'Parcial_1_Talleres_euclidean', 'all_features_median',
        'Parcial_1_Talleres_geom_mean', 'all_features_sum', 'all_features_mean',
        'Parcial_1_Talleres_harm_mean', 'Parcial_1_Quiz5_euclidean', 'Talleres_Quiz5_euclidean',
        'Talleres_sqrt', 'Parcial_1_sqrt', 'Talleres_Quiz3_euclidean', 'Talleres_plus_Quiz5',
        'Parcial_1_plus_Quiz5', 'Parcial_1_Quiz3_euclidean', 'Talleres_Quiz4_euclidean',
        'Talleres_plus_Quiz3', 'Parcial_1_plus_Quiz3', 'Parcial_1_Quiz4_euclidean'
    ]

    print(f"\nTotal de features: {len(features_to_use)}")
    for i, feat in enumerate(features_to_use, 1):
        print(f"   {i:2d}. {feat}")

    # Verificar se todas as features existem
    missing_features = [f for f in features_to_use if f not in df.columns]
    if missing_features:
        print(f"\n❌ Features faltando no arquivo:")
        for feat in missing_features:
            print(f"   - {feat}")
        print("\nFeatures disponíveis no arquivo:")
        print(df.columns.tolist())
        return

    # Preparar dados
    df_clean = df[features_to_use + ['Aprobo']].dropna().copy()
    print(f"\n📊 Dados após limpeza: {df_clean.shape}")

    # Separar features e target
    X = df_clean[features_to_use].copy()
    y = df_clean['Aprobo'].copy()

    # Análise do target
    print(f"\n📊 Distribuição do target ORIGINAL (Aprobo):")
    print(f"   1 (Aprovado): {sum(y == 1)} ({sum(y == 1)/len(y)*100:.1f}%)")
    print(f"   0 (Reprovado): {sum(y == 0)} ({sum(y == 0)/len(y)*100:.1f}%)")

    # CORREÇÃO CRÍTICA: Inverter labels
    # Dataset: 1=Aprovado, 0=Reprovado
    # Modelo: 0=Aprovado, 1=Reprovado (para consistência com app.py)
    print(f"\n🔄 Invertendo labels para o modelo...")
    y = 1 - y

    print(f"📊 Distribuição do target APÓS INVERSÃO:")
    print(f"   0 (Aprovado): {sum(y == 0)} ({sum(y == 0)/len(y)*100:.1f}%)")
    print(f"   1 (Reprovado): {sum(y == 1)} ({sum(y == 1)/len(y)*100:.1f}%)")

    # Detectar desbalanceamento
    min_class_count = min(sum(y == 0), sum(y == 1))
    max_class_count = max(sum(y == 0), sum(y == 1))
    ratio = min_class_count / len(y)

    print(f"\n⚖️  Desbalanceamento detectado:")
    print(f"   Classe minoritária: {min_class_count} exemplos ({ratio*100:.2f}%)")
    print(f"   Classe majoritária: {max_class_count} exemplos ({(1-ratio)*100:.2f}%)")
    print(f"   Razão: {max_class_count/min_class_count:.2f}:1")

    # Aplicar balanceamento SE necessário
    if ratio < 0.3:  # Se classe minoritária < 30%
        print(f"\n🔧 Aplicando balanceamento com SMOTE...")

        if min_class_count >= 2:
            k_neighbors = min(5, min_class_count - 1)
            smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
            X_balanced, y_balanced = smote.fit_resample(X, y)

            print(f"📊 Após SMOTE:")
            print(f"   Total: {len(X_balanced)} exemplos")
            print(f"   Aprovados: {sum(y_balanced == 0)} ({sum(y_balanced == 0)/len(y_balanced)*100:.1f}%)")
            print(f"   Reprovados: {sum(y_balanced == 1)} ({sum(y_balanced == 1)/len(y_balanced)*100:.1f}%)")

            X, y = X_balanced, y_balanced
        else:
            print(f"⚠️  Apenas {min_class_count} exemplo(s) da classe minoritária!")
            print("   Usando class_weight='balanced' no modelo")

    # Dividir dados
    print(f"\n📊 Dividindo dados em treino/teste (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"   Treino: {X_train.shape[0]} exemplos")
    print(f"   Teste: {X_test.shape[0]} exemplos")

    # Treinar modelo XGBoost
    print(f"\n🤖 Treinando modelo XGBoost...")

    # Calcular peso para classes
    aprovados_train = sum(y_train == 0)
    reprovados_train = sum(y_train == 1)
    scale_pos_weight = aprovados_train / reprovados_train if reprovados_train > 0 else 1

    print(f"   Treino - Aprovados: {aprovados_train}, Reprovados: {reprovados_train}")
    print(f"   Scale pos weight: {scale_pos_weight:.4f}")

    modelo = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )

    modelo.fit(X_train, y_train)

    # Avaliar modelo
    print(f"\n📈 Avaliando modelo...")
    y_pred = modelo.predict(X_test)
    y_pred_proba = modelo.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Calcular AUC se possível
    try:
        auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        print(f"   AUC-ROC: {auc:.4f}")
    except:
        pass

    print(f"   Acurácia: {accuracy:.4f}")
    print(f"   F1-Score: {f1:.4f}")

    print(f"\n📊 Relatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=['Aprovado (0)', 'Reprovado (1)']))

    print(f"\n📊 Matriz de Confusão:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Predito")
    print(f"                 0      1")
    print(f"Real  0 (Apr)   {cm[0,0]:4d}   {cm[0,1]:4d}")
    print(f"      1 (Rep)   {cm[1,0]:4d}   {cm[1,1]:4d}")

    # Validação cruzada
    print(f"\n🔄 Validação Cruzada (5-fold)...")
    cv_scores = cross_val_score(modelo, X, y, cv=5, scoring='accuracy')
    print(f"   Scores: {cv_scores}")
    print(f"   Média: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Feature importance
    print(f"\n🔍 Top 10 Features Mais Importantes:")
    feature_importance = pd.DataFrame({
        'feature': features_to_use,
        'importance': modelo.feature_importances_
    }).sort_values('importance', ascending=False)

    for idx, row in feature_importance.head(10).iterrows():
        print(f"   {row['feature']:<35s} {row['importance']:.4f}")

    # Salvar modelo
    print(f"\n💾 Salvando modelo...")
    with open('xgb_model_semana_8_without_smote.pkl', 'wb') as f:
        pickle.dump(modelo, f)

    with open('colunas_treinadas_semana_8.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)

    # Salvar métricas para dashboard
    metricas = {
        'accuracy_train': accuracy_score(y_train, modelo.predict(X_train)),
        'accuracy_test': accuracy,
        'f1_train': f1_score(y_train, modelo.predict(X_train), average='weighted'),
        'f1_test': f1,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(y_test, y_pred, target_names=['Aprovado', 'Reprovado'], output_dict=True),
        'cv_scores': cv_scores.tolist(),
        'feature_importance': feature_importance.to_dict('records'),
        'features': list(X.columns),
        'n_train': len(X_train),
        'n_test': len(X_test),
        'class_distribution_train': {
            'aprovados': int(aprovados_train),
            'reprovados': int(reprovados_train)
        },
        'class_distribution_test': {
            'aprovados': int(sum(y_test == 0)),
            'reprovados': int(sum(y_test == 1))
        }
    }

    with open('metricas_semana_8.pkl', 'wb') as f:
        pickle.dump(metricas, f)

    print(f"\n✅ Modelo da semana 8 treinado e salvo com sucesso!")
    print(f"📁 Arquivos salvos:")
    print(f"   - xgb_model_semana_8_without_smote.pkl")
    print(f"   - colunas_treinadas_semana_8.pkl")
    print(f"   - metricas_semana_8.pkl")

    # Testar predições extremas
    print(f"\n🧪 Testando predições extremas...")
    test_cases = [
        {'Parcial_1': 1.0, 'Talleres': 1.0, 'Quiz1': 1.0, 'Quiz2': 1.0, 'Quiz3': 1.0, 'Quiz4': 1.0, 'Quiz5': 1.0, 'desc': 'Todas BAIXAS'},
        {'Parcial_1': 2.5, 'Talleres': 2.5, 'Quiz1': 2.5, 'Quiz2': 2.5, 'Quiz3': 2.5, 'Quiz4': 2.5, 'Quiz5': 2.5, 'desc': 'Todas LIMÍTROFES'},
        {'Parcial_1': 3.0, 'Talleres': 3.0, 'Quiz1': 3.0, 'Quiz2': 3.0, 'Quiz3': 3.0, 'Quiz4': 3.0, 'Quiz5': 3.0, 'desc': 'Todas MÉDIAS'},
        {'Parcial_1': 4.0, 'Talleres': 4.0, 'Quiz1': 4.0, 'Quiz2': 4.0, 'Quiz3': 4.0, 'Quiz4': 4.0, 'Quiz5': 4.0, 'desc': 'Todas BOAS'},
        {'Parcial_1': 5.0, 'Talleres': 5.0, 'Quiz1': 5.0, 'Quiz2': 5.0, 'Quiz3': 5.0, 'Quiz4': 5.0, 'Quiz5': 5.0, 'desc': 'Todas MÁXIMAS'},
    ]

    print(f"\n{'Média Notas':<12} {'Predição':<12} {'Prob Aprov':<12} {'Prob Reprov':<12} {'Descrição'}")
    print("-" * 75)

    for case in test_cases:
        desc = case.pop('desc')

        # Criar DataFrame com features básicas
        df_test = pd.DataFrame([case])

        # Gerar features derivadas
        df_test['Parcial_1_plus_Talleres'] = df_test['Parcial_1'] + df_test['Talleres']
        df_test['Parcial_1_Talleres_euclidean'] = np.sqrt(df_test['Parcial_1']**2 + df_test['Talleres']**2)
        df_test['all_features_median'] = df_test[['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']].median(axis=1)
        df_test['Parcial_1_Talleres_geom_mean'] = np.sqrt(df_test['Parcial_1'] * df_test['Talleres'])
        df_test['all_features_sum'] = df_test[['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']].sum(axis=1)
        df_test['all_features_mean'] = df_test[['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']].mean(axis=1)
        df_test['Parcial_1_Talleres_harm_mean'] = 2 / (1/(df_test['Parcial_1'] + 1e-10) + 1/(df_test['Talleres'] + 1e-10))
        df_test['Parcial_1_Quiz5_euclidean'] = np.sqrt(df_test['Parcial_1']**2 + df_test['Quiz5']**2)
        df_test['Talleres_Quiz5_euclidean'] = np.sqrt(df_test['Talleres']**2 + df_test['Quiz5']**2)
        df_test['Talleres_sqrt'] = np.sqrt(df_test['Talleres'])
        df_test['Parcial_1_sqrt'] = np.sqrt(df_test['Parcial_1'])
        df_test['Talleres_Quiz3_euclidean'] = np.sqrt(df_test['Talleres']**2 + df_test['Quiz3']**2)
        df_test['Talleres_plus_Quiz5'] = df_test['Talleres'] + df_test['Quiz5']
        df_test['Parcial_1_plus_Quiz5'] = df_test['Parcial_1'] + df_test['Quiz5']
        df_test['Parcial_1_Quiz3_euclidean'] = np.sqrt(df_test['Parcial_1']**2 + df_test['Quiz3']**2)
        df_test['Talleres_Quiz4_euclidean'] = np.sqrt(df_test['Talleres']**2 + df_test['Quiz4']**2)
        df_test['Talleres_plus_Quiz3'] = df_test['Talleres'] + df_test['Quiz3']
        df_test['Parcial_1_plus_Quiz3'] = df_test['Parcial_1'] + df_test['Quiz3']
        df_test['Parcial_1_Quiz4_euclidean'] = np.sqrt(df_test['Parcial_1']**2 + df_test['Quiz4']**2)

        # Selecionar apenas as features do modelo
        X_test_case = df_test[features_to_use]

        pred = modelo.predict(X_test_case)[0]
        prob = modelo.predict_proba(X_test_case)[0]

        pred_label = "APROVADO" if pred == 0 else "REPROVADO"
        prob_aprov = prob[0] * 100
        prob_reprov = prob[1] * 100

        media = df_test['all_features_mean'].values[0]

        print(f"{media:<12.2f} {pred_label:<12} {prob_aprov:>10.2f}% {prob_reprov:>11.2f}% {desc}")

    print("\n" + "=" * 80)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 80)

if __name__ == "__main__":
    main()
