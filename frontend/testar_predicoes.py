#!/usr/bin/env python3
"""
Script para testar as predições dos modelos
"""

import pandas as pd
import pickle
import numpy as np

def generate_features_semana8(df, required_features):
    """Gera as features engineered para semana 8"""
    df_features = df.copy()
    epsilon = 1e-10

    base_features = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']

    for feature in base_features:
        if feature not in df_features.columns:
            df_features[feature] = 0.0

    df_features['Talleres_sqrt'] = np.sqrt(np.abs(df_features['Talleres']))
    df_features['Parcial_1_sqrt'] = np.sqrt(np.abs(df_features['Parcial_1']))
    df_features['Parcial_1_plus_Talleres'] = df_features['Parcial_1'] + df_features['Talleres']
    df_features['Parcial_1_Talleres_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Talleres']**2)
    df_features['Parcial_1_Talleres_geom_mean'] = np.sqrt(np.abs(df_features['Parcial_1'] * df_features['Talleres']))
    df_features['Parcial_1_Talleres_harm_mean'] = 2 / (1/(np.abs(df_features['Parcial_1']) + epsilon) + 1/(np.abs(df_features['Talleres']) + epsilon))
    df_features['Parcial_1_Quiz5_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz5']**2)
    df_features['Talleres_Quiz5_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz5']**2)
    df_features['Talleres_plus_Quiz5'] = df_features['Talleres'] + df_features['Quiz5']
    df_features['Parcial_1_plus_Quiz5'] = df_features['Parcial_1'] + df_features['Quiz5']
    df_features['Talleres_Quiz3_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz3']**2)
    df_features['Parcial_1_Quiz3_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz3']**2)
    df_features['Talleres_plus_Quiz3'] = df_features['Talleres'] + df_features['Quiz3']
    df_features['Parcial_1_plus_Quiz3'] = df_features['Parcial_1'] + df_features['Quiz3']
    df_features['Talleres_Quiz4_euclidean'] = np.sqrt(df_features['Talleres']**2 + df_features['Quiz4']**2)
    df_features['Parcial_1_Quiz4_euclidean'] = np.sqrt(df_features['Parcial_1']**2 + df_features['Quiz4']**2)
    df_features['all_features_sum'] = df_features[base_features].sum(axis=1)
    df_features['all_features_mean'] = df_features[base_features].mean(axis=1)
    df_features['all_features_median'] = df_features[base_features].median(axis=1)

    return df_features[required_features]

def test_semana_4():
    print("=" * 80)
    print("TESTANDO MODELO SEMANA 4 (APENAS QUIZ1)")
    print("=" * 80)

    # Carregar modelo
    with open('xgb_model_semana_4_without_smote.pkl', 'rb') as f:
        modelo = pickle.load(f)

    with open('colunas_treinadas_semana_4.pkl', 'rb') as f:
        colunas_treinadas = pickle.load(f)

    print(f"\nFeatures do modelo: {colunas_treinadas}")

    # Testes individuais
    print("\n" + "-" * 80)
    print("PREDICOES INDIVIDUAIS:")
    print("-" * 80)
    print(f"{'Quiz1':<10} {'Predicao':<15} {'Prob Aprovado':<15} {'Prob Reprovado':<15}")
    print("-" * 80)

    test_values = [0.0, 1.0, 1.5, 2.5, 3.0, 4.0, 5.0]

    for quiz1_val in test_values:
        df_input = pd.DataFrame([[quiz1_val]], columns=['Quiz1'])
        pred = modelo.predict(df_input)[0]
        prob = modelo.predict_proba(df_input)[0]

        pred_label = "Aprovado" if pred == 0 else "Reprovado"
        print(f"{quiz1_val:<10.1f} {pred_label:<15} {prob[0]*100:>13.2f}% {prob[1]*100:>14.2f}%")

    # Teste em lote
    print("\n" + "-" * 80)
    print("PREDICOES EM LOTE (teste_semana_4.csv):")
    print("-" * 80)

    df_teste = pd.read_csv('teste_semana_4.csv')

    resultados = []
    for idx, row in df_teste.iterrows():
        quiz1_val = row['Quiz1']
        df_input = pd.DataFrame([[quiz1_val]], columns=['Quiz1'])
        pred = modelo.predict(df_input)[0]
        prob = modelo.predict_proba(df_input)[0]

        resultados.append({
            'Quiz1': quiz1_val,
            'Prediccion': 'Aprobado' if pred == 0 else 'Reprobado',
            'Probabilidad_Aprobado': round(prob[0] * 100, 2),
            'Probabilidad_Reprobado': round(prob[1] * 100, 2)
        })

    df_resultados = pd.DataFrame(resultados)
    print(df_resultados.to_string(index=False))

def test_semana_8():
    print("\n\n" + "=" * 80)
    print("TESTANDO MODELO SEMANA 8 (FEATURES COMPLETAS)")
    print("=" * 80)

    # Carregar modelo
    with open('xgb_model_semana_8_without_smote.pkl', 'rb') as f:
        modelo = pickle.load(f)

    with open('colunas_treinadas_semana_8.pkl', 'rb') as f:
        colunas_treinadas = pickle.load(f)

    print(f"\nTotal de features do modelo: {len(colunas_treinadas)}")
    print(f"Features: {colunas_treinadas}")

    # Testes individuais
    print("\n" + "-" * 80)
    print("PREDICOES INDIVIDUAIS (todas notas iguais):")
    print("-" * 80)
    print(f"{'Notas':<10} {'Predicao':<15} {'Prob Aprovado':<15} {'Prob Reprovado':<15}")
    print("-" * 80)

    test_values = [1.0, 2.0, 2.5, 3.0, 4.0, 5.0]

    for nota in test_values:
        input_data = {
            'Parcial_1': nota, 'Talleres': nota, 'Quiz1': nota,
            'Quiz2': nota, 'Quiz3': nota, 'Quiz4': nota, 'Quiz5': nota
        }

        df_input = pd.DataFrame([input_data])
        df_input = generate_features_semana8(df_input, colunas_treinadas)

        pred = modelo.predict(df_input)[0]
        prob = modelo.predict_proba(df_input)[0]

        pred_label = "Aprovado" if pred == 0 else "Reprovado"
        print(f"{nota:<10.1f} {pred_label:<15} {prob[0]*100:>13.2f}% {prob[1]*100:>14.2f}%")

    # Teste em lote
    print("\n" + "-" * 80)
    print("PREDICOES EM LOTE (teste_semana_8.csv):")
    print("-" * 80)

    df_teste = pd.read_csv('teste_semana_8.csv')

    resultados = []
    for idx, row in df_teste.iterrows():
        input_data = row.to_dict()

        df_input = pd.DataFrame([input_data])
        df_input = generate_features_semana8(df_input, colunas_treinadas)

        pred = modelo.predict(df_input)[0]
        prob = modelo.predict_proba(df_input)[0]

        resultado = input_data.copy()
        resultado['Prediccion'] = 'Aprobado' if pred == 0 else 'Reprobado'
        resultado['Probabilidad_Aprobado'] = round(prob[0] * 100, 2)
        resultado['Probabilidad_Reprobado'] = round(prob[1] * 100, 2)
        resultados.append(resultado)

    df_resultados = pd.DataFrame(resultados)
    print(df_resultados.to_string(index=False))

if __name__ == "__main__":
    test_semana_4()
    test_semana_8()

    print("\n" + "=" * 80)
    print("TESTES CONCLUIDOS COM SUCESSO!")
    print("=" * 80)
