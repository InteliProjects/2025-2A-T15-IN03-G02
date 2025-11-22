#!/usr/bin/env python3
"""
Script CORRETO para treinar o modelo da semana 4
IMPORTANTE: Na semana 4, o aluno tem APENAS Quiz1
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
    print("TREINAMENTO MODELO SEMANA 4 - APENAS QUIZ1")
    print("=" * 80)

    # Carregar dados pré-processados
    print("\nCarregando dados pre-processados...")
    try:
        df = pd.read_csv('dados_pre_processados.csv')
        print(f"[OK] Dados carregados: {df.shape}")
    except FileNotFoundError:
        print("[ERRO] Arquivo dados_pre_processados.csv nao encontrado!")
        return

    print(f"\nColunas disponíveis: {len(df.columns)}")
    print(f"Total de registros: {len(df)}")

    # Verificar coluna target
    if 'Aprobo' not in df.columns:
        print("[ERRO] Coluna 'Aprobo' nao encontrada!")
        return

    # =================================================================
    # SEMANA 4: USAR APENAS QUIZ1
    # =================================================================
    print("\n" + "=" * 80)
    print("FEATURES PARA SEMANA 4: APENAS Quiz1")
    print("=" * 80)

    # FEATURES BASE: Apenas Quiz1
    features_to_use = ['Quiz1']

    # Verificar se Quiz1 existe
    if 'Quiz1' not in df.columns:
        print("❌ Coluna Quiz1 não encontrada!")
        return

    # Preparar dados
    df_clean = df[['Quiz1', 'Aprobo']].dropna().copy()
    print(f"\n📊 Dados após limpeza: {df_clean.shape}")

    # Separar features e target
    X = df_clean[['Quiz1']].copy()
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
        n_estimators=100,
        max_depth=4,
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

    # Salvar modelo
    print(f"\n💾 Salvando modelo...")
    with open('xgb_model_semana_4_without_smote.pkl', 'wb') as f:
        pickle.dump(modelo, f)

    with open('colunas_treinadas_semana_4.pkl', 'wb') as f:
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

    with open('metricas_semana_4.pkl', 'wb') as f:
        pickle.dump(metricas, f)

    print(f"\n✅ Modelo da semana 4 treinado e salvo com sucesso!")
    print(f"📁 Arquivos salvos:")
    print(f"   - xgb_model_semana_4_without_smote.pkl")
    print(f"   - colunas_treinadas_semana_4.pkl")
    print(f"   - metricas_semana_4.pkl")

    # Testar predições extremas
    print(f"\n🧪 Testando predições extremas...")
    test_cases = [
        {'Quiz1': 0.0, 'desc': 'Nota ZERO'},
        {'Quiz1': 1.0, 'desc': 'Nota MUITO BAIXA'},
        {'Quiz1': 2.5, 'desc': 'Nota LIMÍTROFE'},
        {'Quiz1': 3.0, 'desc': 'Nota MÉDIA'},
        {'Quiz1': 4.0, 'desc': 'Nota BOA'},
        {'Quiz1': 5.0, 'desc': 'Nota MÁXIMA'}
    ]

    print(f"\n{'Quiz1':<8} {'Predição':<12} {'Prob Aprov':<12} {'Prob Reprov':<12} {'Descrição'}")
    print("-" * 70)

    for case in test_cases:
        quiz1_val = case['Quiz1']
        desc = case['desc']

        X_test_case = pd.DataFrame([[quiz1_val]], columns=['Quiz1'])
        pred = modelo.predict(X_test_case)[0]
        prob = modelo.predict_proba(X_test_case)[0]

        pred_label = "APROVADO" if pred == 0 else "REPROVADO"
        prob_aprov = prob[0] * 100
        prob_reprov = prob[1] * 100

        print(f"{quiz1_val:<8.1f} {pred_label:<12} {prob_aprov:>10.2f}% {prob_reprov:>11.2f}% {desc}")

    print("\n" + "=" * 80)
    print("✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 80)

if __name__ == "__main__":
    main()
