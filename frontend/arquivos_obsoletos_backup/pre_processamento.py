import pandas as pd
import numpy as np
from itertools import combinations

def generate_mathematical_features_for_prediction(df, base_features_to_generate_from, colunas_treinadas):
    """
    Gera features matemáticas a partir de um conjunto específico de features base, 
    mas apenas aquelas que estão presentes na lista colunas_treinadas.
    
    Args:
        df: DataFrame de entrada com os dados do usuário.
        base_features_to_generate_from: Lista das features base a partir das quais as novas features serão geradas.
        colunas_treinadas: Lista das colunas que o modelo realmente espera.
    
    Returns:
        DataFrame com as features originais + features geradas (apenas as relevantes).
    """
    df_features = df.copy()
    
    # Constantes matemáticas
    E = np.e  # Euler
    PI = np.pi  # Pi
    GOLDEN_RATIO = (1 + np.sqrt(5)) / 2  # Golden ratio φ
    
    print("Gerando features matemáticas para predição...")
    
    # Garantir que as base_features_to_generate_from existam no df_features, preenchendo com 0 se ausentes
    for feature in base_features_to_generate_from:
        if feature not in df_features.columns:
            df_features[feature] = 0.0

    # 1. TRANSFORMAÇÕES UNÁRIAS (aplicadas a cada feature individualmente)
    for feature in base_features_to_generate_from:
        feature_data = df_features[feature].fillna(0)  # Preenche NaN com 0
        
        epsilon = 1e-10
        
        # Gerar apenas features unárias que estão em colunas_treinadas
        if f'{feature}_sqrt' in colunas_treinadas: df_features[f'{feature}_sqrt'] = np.sqrt(np.abs(feature_data))
        if f'{feature}_ln' in colunas_treinadas: df_features[f'{feature}_ln'] = np.log(np.abs(feature_data) + epsilon)
        if f'{feature}_log10' in colunas_treinadas: df_features[f'{feature}_log10'] = np.log10(np.abs(feature_data) + epsilon)
        if f'{feature}_squared' in colunas_treinadas: df_features[f'{feature}_squared'] = feature_data ** 2
        if f'{feature}_cubed' in colunas_treinadas: df_features[f'{feature}_cubed'] = feature_data ** 3
        if f'{feature}_sin' in colunas_treinadas: df_features[f'{feature}_sin'] = np.sin(feature_data)
        if f'{feature}_cos' in colunas_treinadas: df_features[f'{feature}_cos'] = np.cos(feature_data)
        if f'{feature}_tan' in colunas_treinadas: df_features[f'{feature}_tan'] = np.tan(feature_data.replace(0, epsilon)) 
        if f'e_power_{feature}' in colunas_treinadas: df_features[f'e_power_{feature}'] = np.exp(np.clip(feature_data, -50, 50)) 
        if f'pi_power_{feature}' in colunas_treinadas: df_features[f'pi_power_{feature}'] = np.power(PI, np.clip(feature_data, -10, 10))
        if f'golden_power_{feature}' in colunas_treinadas: df_features[f'golden_power_{feature}'] = np.power(GOLDEN_RATIO, np.clip(feature_data, -20, 20))
        if f'{feature}_inverse' in colunas_treinadas: df_features[f'{feature}_inverse'] = 1 / (np.abs(feature_data) + epsilon)
        if f'{feature}_abs' in colunas_treinadas: df_features[f'{feature}_abs'] = np.abs(feature_data)
            
    print(f"Features unárias geradas. Total de colunas: {df_features.shape[1]}")
    
    # 2. TRANSFORMAÇÕES BINÁRIAS (operações entre pares de features)
    print("Gerando features binárias (operações entre pares)...")
    
    feature_pairs = list(combinations(base_features_to_generate_from, 2))
    print(f"Total de pares de features: {len(feature_pairs)}")
    
    for feat1, feat2 in feature_pairs:
        data1 = df_features[feat1].fillna(0)
        data2 = df_features[feat2].fillna(0)
        
        # Gerar apenas features binárias que estão em colunas_treinadas
        if f'{feat1}_plus_{feat2}' in colunas_treinadas: df_features[f'{feat1}_plus_{feat2}'] = data1 + data2
        if f'{feat1}_minus_{feat2}' in colunas_treinadas: df_features[f'{feat1}_minus_{feat2}'] = data1 - data2
        if f'{feat2}_minus_{feat1}' in colunas_treinadas: df_features[f'{feat2}_minus_{feat1}'] = data2 - data1
        if f'{feat1}_mult_{feat2}' in colunas_treinadas: df_features[f'{feat1}_mult_{feat2}'] = data1 * data2
        if f'{feat1}_div_{feat2}' in colunas_treinadas: df_features[f'{feat1}_div_{feat2}'] = data1 / (np.abs(data2) + epsilon)
        if f'{feat2}_div_{feat1}' in colunas_treinadas: df_features[f'{feat2}_div_{feat1}'] = data2 / (np.abs(data1) + epsilon)
        if f'{feat1}_power_{feat2}' in colunas_treinadas: df_features[f'{feat1}_power_{feat2}'] = np.power(np.abs(data1) + epsilon, np.clip(data2, -5, 5))
        if f'{feat2}_power_{feat1}' in colunas_treinadas: df_features[f'{feat2}_power_{feat1}'] = np.power(np.abs(data2) + epsilon, np.clip(data1, -5, 5))
        if f'{feat1}_{feat2}_geom_mean' in colunas_treinadas: df_features[f'{feat1}_{feat2}_geom_mean'] = np.sqrt(np.abs(data1 * data2))
        if f'{feat1}_{feat2}_harm_mean' in colunas_treinadas: df_features[f'{feat1}_{feat2}_harm_mean'] = 2 / (1/(np.abs(data1) + epsilon) + 1/(np.abs(data2) + epsilon))
        if f'{feat1}_{feat2}_euclidean' in colunas_treinadas: df_features[f'{feat1}_{feat2}_euclidean'] = np.sqrt(data1**2 + data2**2)
        if f'{feat1}_{feat2}_max_min_ratio' in colunas_treinadas: df_features[f'{feat1}_{feat2}_max_min_ratio'] = np.maximum(np.abs(data1), np.abs(data2)) / (np.minimum(np.abs(data1), np.abs(data2)) + epsilon)
            
    print(f"Features binárias geradas. Total de colunas: {df_features.shape[1]}")
    
    # 3. TRANSFORMAÇÕES COMPLEXAS (combinações de múltiplas features)
    print("Gerando features complexas...")
    
    # Garantir que todas as base_features_to_generate_from estejam no df_features para as operações complexas
    for feature in base_features_to_generate_from:
        if feature not in df_features.columns:
            df_features[feature] = 0.0

    # Gerar apenas features complexas que estão em colunas_treinadas
    if 'all_features_sum' in colunas_treinadas: df_features['all_features_sum'] = df_features[base_features_to_generate_from].fillna(0).sum(axis=1)
    if 'all_features_product' in colunas_treinadas: df_features['all_features_product'] = df_features[base_features_to_generate_from].fillna(1).prod(axis=1)
    if 'all_features_mean' in colunas_treinadas: df_features['all_features_mean'] = df_features[base_features_to_generate_from].fillna(0).mean(axis=1)
    if 'all_features_std' in colunas_treinadas: df_features['all_features_std'] = df_features[base_features_to_generate_from].fillna(0).std(axis=1)
    if 'all_features_median' in colunas_treinadas: df_features['all_features_median'] = df_features[base_features_to_generate_from].fillna(0).median(axis=1)
    if 'all_features_max' in colunas_treinadas: df_features['all_features_max'] = df_features[base_features_to_generate_from].fillna(0).max(axis=1)
    if 'all_features_min' in colunas_treinadas: df_features['all_features_min'] = df_features[base_features_to_generate_from].fillna(0).min(axis=1)
    
    print(f"Features complexas geradas. Total final de colunas: {df_features.shape[1]}")
    
    return df_features

def preprocessar_dados_predicao(df, colunas_treinadas=None, base_features_para_geracao=None):
    """
    FUNÇÃO DE PREPROCESSAMENTO PARA PREDIÇÃO (SIMPLIFICADA)

    Realiza o pré-processamento dos dados para predição, sem variável alvo.
    - Gera features derivadas dinamicamente com base nas colunas_treinadas e base_features_para_geracao.
    - Reordena as colunas conforme o modelo foi treinado.

    Retorna as features preparadas (X).
    """
    if df is None or df.empty:
        print("⚠️ DataFrame vazio ou nulo recebido para predição.")
        return None

    print(" PREPROCESSAMENTO PARA PREDIÇÃO (SIMPLIFICADA)")
    print("=" * 60)

    df_processed = df.copy()

    # === 1. Gerar features derivadas ===
    # A função generate_mathematical_features_for_prediction agora recebe colunas_treinadas para filtrar a geração
    df_processed = generate_mathematical_features_for_prediction(df_processed, base_features_para_geracao, colunas_treinadas)

    # === 2. Preparar conjunto final ===
    if colunas_treinadas is not None:
        # Adicionar colunas que estão em colunas_treinadas mas não em df_processed
        for col in colunas_treinadas:
            if col not in df_processed.columns:
                df_processed[col] = 0.0 
        
        X = df_processed[colunas_treinadas] 
        print(f"Colunas reordenadas conforme o treinamento ({len(colunas_treinadas)} colunas).")
    else:
        X = df_processed
        print(f"Colunas não reordenadas (colunas_treinadas não fornecido).")

    print(f"\n✅ Dados finais preparados para predição: {X.shape[1]} features.")
    
    # ### MODIFICAÇÃO: Adicionar log para features e valores passados para o modelo
    print("--- Features e Valores Passados para o Modelo (pre_processamento.py) ---")
    for col in X.columns:
        print(f"  {col}: {X[col].iloc[0]}")
    print("------------------------------------------------------------------")

    return X
