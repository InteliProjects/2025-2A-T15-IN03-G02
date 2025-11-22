import streamlit as st
import pandas as pd
import pickle
import numpy as np
import io
from itertools import combinations

# Configuração da página
st.set_page_config(page_title="Dashboard Giuseps", layout="wide")

# Dicionário de modelos disponíveis
modelos = {
    4: "xgb_model_semana_4_without_smote.pkl",
    8: "xgb_model_semana_8_without_smote.pkl"
}

def generate_features_semana4(df, base_features, required_features):
    """
    Gera as 26 features específicas para o modelo da semana 4
    """
    df_features = df.copy()
    epsilon = 1e-10
    
    # Preencher features base ausentes com 0
    for feature in base_features:
        if feature not in df_features.columns:
            df_features[feature] = 0.0
    
    # 1. Transformações unárias específicas
    for feature in base_features:
        if feature in df_features.columns:
            feature_data = df_features[feature].fillna(0)
            if f'{feature}_sqrt' in required_features:
                df_features[f'{feature}_sqrt'] = np.sqrt(np.abs(feature_data))
    
    # 2. Transformações binárias específicas
    feature_pairs = list(combinations(base_features, 2))
    for feat1, feat2 in feature_pairs:
        if feat1 in df_features.columns and feat2 in df_features.columns:
            data1 = df_features[feat1].fillna(0)
            data2 = df_features[feat2].fillna(0)
            
            if f'{feat1}_plus_{feat2}' in required_features:
                df_features[f'{feat1}_plus_{feat2}'] = data1 + data2
            if f'{feat1}_{feat2}_euclidean' in required_features:
                df_features[f'{feat1}_{feat2}_euclidean'] = np.sqrt(data1**2 + data2**2)
            if f'{feat1}_{feat2}_geom_mean' in required_features:
                df_features[f'{feat1}_{feat2}_geom_mean'] = np.sqrt(np.abs(data1 * data2))
            if f'{feat1}_{feat2}_harm_mean' in required_features:
                df_features[f'{feat1}_{feat2}_harm_mean'] = 2 / (1/(np.abs(data1) + epsilon) + 1/(np.abs(data2) + epsilon))
    
    # 3. Transformações complexas
    if 'all_features_sum' in required_features:
        df_features['all_features_sum'] = df_features[base_features].fillna(0).sum(axis=1)
    if 'all_features_mean' in required_features:
        df_features['all_features_mean'] = df_features[base_features].fillna(0).mean(axis=1)
    if 'all_features_median' in required_features:
        df_features['all_features_median'] = df_features[base_features].fillna(0).median(axis=1)
    
    # Adicionar colunas ausentes preenchidas com 0
    for col in required_features:
        if col not in df_features.columns:
            df_features[col] = 0.0
    
    return df_features[required_features]

def generate_features_semana8(df, base_features, required_features):
    """
    Gera as 26 features específicas para o modelo da semana 8
    """
    df_features = df.copy()
    epsilon = 1e-10
    
    # Garantir que todas as features base existem
    for feature in base_features:
        if feature not in df_features.columns:
            df_features[feature] = 0.0
    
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

def generate_features(df, base_features, required_features, semana):
    """
    Gera features baseado na semana específica
    """
    if semana == 4:
        return generate_features_semana4(df, base_features, required_features)
    elif semana == 8:
        return generate_features_semana8(df, base_features, required_features)
    else:
        # Para outras semanas, usar a função genérica (código original comentado)
        return generate_features_semana4(df, base_features, required_features)

def predict_single_student(input_data, semana):
    """
    Faz predição para um único estudante
    """
    try:
        # Carregar modelo
        with open(modelos[semana], "rb") as f:
            modelo = pickle.load(f)
        
        # Carregar colunas treinadas
        with open(f"colunas_treinadas_semana_{semana}.pkl", "rb") as f:
            colunas_treinadas = pickle.load(f)
        
        # Definir features base baseado na semana
        if semana == 4:
            # Para semana 4, assumir que outras features não inseridas são 0
            base_features = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
            # Preencher com 0 as features não fornecidas pelo usuário
            for feat in base_features:
                if feat not in input_data:
                    input_data[feat] = 0.0
        else:
            # Para semanas 8 e 12, usar apenas as features fornecidas pelo usuário
            base_features = list(input_data.keys())
        
        # Criar DataFrame
        df_input = pd.DataFrame([input_data])
        
        # Gerar features
        df_processed = generate_features(df_input, base_features, colunas_treinadas, semana)
        
        # Fazer predição
        predicao = modelo.predict(df_processed)[0]
        probabilidade = modelo.predict_proba(df_processed)[0]
        
        return predicao, probabilidade, df_processed
        
    except Exception as e:
        st.error(f"Erro na predição: {str(e)}")
        return None, None, None

def predict_batch_students(df_csv, semana):
    """
    Faz predição para múltiplos estudantes a partir de um CSV
    """
    try:
        # Carregar modelo
        with open(modelos[semana], "rb") as f:
            modelo = pickle.load(f)
        
        # Carregar colunas treinadas
        with open(f"colunas_treinadas_semana_{semana}.pkl", "rb") as f:
            colunas_treinadas = pickle.load(f)
        
        resultados = []
        
        for idx, row in df_csv.iterrows():
            # Converter para dicionário, removendo valores NaN
            input_data = row.to_dict()
            input_data = {k: v for k, v in input_data.items() if pd.notna(v)}
            
            # Definir features base baseado na semana
            if semana == 4:
                base_features = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Quiz5']
                # Preencher com 0 as features não fornecidas
                for feat in base_features:
                    if feat not in input_data:
                        input_data[feat] = 0.0
            else:
                base_features = list(input_data.keys())
            
            # Criar DataFrame para esta linha
            df_input = pd.DataFrame([input_data])
            
            # Gerar features
            df_processed = generate_features(df_input, base_features, colunas_treinadas, semana)
            
            # Fazer predição
            predicao = modelo.predict(df_processed)[0]
            probabilidade = modelo.predict_proba(df_processed)[0]
            
            # Adicionar ao resultado
            resultado = input_data.copy()
            resultado['Prediccion'] = "Aprobado" if predicao == 0 else "Reprobado"
            resultado['Probabilidad_Aprobado'] = round(probabilidade[0] * 100, 2)
            resultado['Probabilidad_Reprobado'] = round(probabilidade[1] * 100, 2)
            resultados.append(resultado)
        
        return pd.DataFrame(resultados)
        
    except Exception as e:
        st.error(f"Erro na predição em lote: {str(e)}")
        return None

# Interface principal
st.title("🎓 Dashboard de Rendimiento Académico")
st.write("Análisis predictivo del rendimiento estudiantil con modelos XGBoost")

# Sidebar para navegação
st.sidebar.title("📊 Navegación")
modo = st.sidebar.selectbox(
    "Seleccione el modo:",
    ["Predicción Individual", "Predicción por Lotes (CSV)"]
)

# Seleção da semana (comum a ambos os modos)
st.sidebar.subheader("📅 Período Escolar")
semanas_disponibles = list(modelos.keys())
semana = st.sidebar.selectbox(
    "Semana del curso:",
    options=semanas_disponibles,
    format_func=lambda x: f"Semana {x}"
)

if modo == "Predicción Individual":
    st.header("👤 Predicción Individual")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Datos del Estudiante")
        
        # Campos de entrada baseados na semana
        input_data = {}
        
        if semana == 4:
            st.info("**Semana 4**: Solo necesita ingresar Quiz1. Las demás notas se asumirán como 0.")
            input_data['Quiz1'] = st.number_input(
                "Quiz 1", 
                min_value=0.0, 
                max_value=5.0, 
                value=0.0,
                help="Calificación del primer quiz (0-5)"
            )
        else:
            st.info(f"**Semana {semana}**: Ingrese todas las calificaciones disponibles hasta esta semana.")
            
            # Campos básicos para semanas 8 y 12
            input_data['Parcial_1'] = st.number_input("Parcial 1", min_value=0.0, max_value=5.0, value=0.0)
            input_data['Talleres'] = st.number_input("Talleres", min_value=0.0, max_value=5.0, value=0.0)
            input_data['Quiz1'] = st.number_input("Quiz 1", min_value=0.0, max_value=5.0, value=0.0)
            input_data['Quiz2'] = st.number_input("Quiz 2", min_value=0.0, max_value=5.0, value=0.0)
            input_data['Quiz3'] = st.number_input("Quiz 3", min_value=0.0, max_value=5.0, value=0.0)
            input_data['Quiz4'] = st.number_input("Quiz 4", min_value=0.0, max_value=5.0, value=0.0)
            
            if semana >= 8:
                input_data['Quiz5'] = st.number_input("Quiz 5", min_value=0.0, max_value=5.0, value=0.0)
        
        # Botão de predicción
        if st.button("🔮 Realizar Predicción", type="primary"):
            predicao, probabilidade, df_processed = predict_single_student(input_data, semana)
            
            if predicao is not None:
                # Guardar resultados na sessão
                st.session_state['ultima_predicao'] = {
                    'resultado': "Aprobado" if predicao == 0 else "Reprobado",
                    'probabilidades': probabilidade,
                    'input_data': input_data,
                    'df_processed': df_processed
                }
    
    with col2:
        st.subheader("📊 Resultado de la Predicción")
        
        if 'ultima_predicao' in st.session_state:
            resultado = st.session_state['ultima_predicao']
            
            # Mostrar resultado principal
            if resultado['resultado'] == "Aprobado":
                st.success(f"✅ **Predicción: {resultado['resultado']}**")
            else:
                st.error(f"❌ **Predicción: {resultado['resultado']}**")
            
            # Mostrar probabilidades
            col_prob1, col_prob2 = st.columns(2)
            with col_prob1:
                st.metric(
                    "Probabilidad Aprobado", 
                    f"{resultado['probabilidades'][0]:.1%}",
                    delta=None
                )
            with col_prob2:
                st.metric(
                    "Probabilidad Reprobado", 
                    f"{resultado['probabilidades'][1]:.1%}",
                    delta=None
                )
            
            # Mostrar dados de entrada
            st.subheader("📋 Datos Ingresados")
            for key, value in resultado['input_data'].items():
                st.text(f"{key}: {value}")
            
            # Información adicional en expander
            with st.expander("🔍 Información Técnica"):
                st.write(f"**Modelo utilizado**: Semana {semana}")
                st.write(f"**Features generadas**: {len(resultado['df_processed'].columns)}")
                st.write("**Interpretación**: 0 = Aprobado, 1 = Reprobado")
        else:
            st.info("👆 Ingrese los datos y presione 'Realizar Predicción' para ver los resultados.")

else:  # Predicción por Lotes
    st.header("📄 Predicción por Lotes (CSV)")
    
    # Instrucciones
    st.subheader("📋 Instrucciones para el archivo CSV")
    
    with st.expander("📖 Cómo estructurar su archivo CSV", expanded=True):
        if semana == 4:
            st.markdown("""
            **Para Semana 4**, su archivo CSV debe contener **solamente**:
            - `Quiz1`: Calificación del primer quiz (0-5)
            
            **Ejemplo de estructura:**
            ```
            Quiz1
            4.5
            3.2
            5.0
            2.8
            ```
            
            Las demás calificaciones (Parcial_1, Talleres, Quiz2-5) se asumirán como 0.
            """)
        else:
            st.markdown(f"""
            **Para Semana {semana}**, su archivo CSV debe contener las siguientes columnas:
            - `Parcial_1`: Calificación del primer parcial (0-5)
            - `Talleres`: Calificación promedio de talleres (0-5)
            - `Quiz1`: Calificación Quiz 1 (0-5)
            - `Quiz2`: Calificación Quiz 2 (0-5)
            - `Quiz3`: Calificación Quiz 3 (0-5)
            - `Quiz4`: Calificación Quiz 4 (0-5)
            """)
            
            if semana >= 8:
                st.markdown("- `Quiz5`: Calificación Quiz 5 (0-5)")
            
            st.markdown("""
            **Ejemplo de estructura:**
            ```
            Parcial_1,Talleres,Quiz1,Quiz2,Quiz3,Quiz4,Quiz5
            4.2,4.5,5.0,4.0,3.5,2.5,3.8
            3.8,4.0,4.5,4.2,4.0,3.0,4.1
            ```
            """)
    
    # Upload de archivo
    uploaded_file = st.file_uploader(
        "📤 Subir archivo CSV",
        type=['csv'],
        help="Archivo CSV con las calificaciones de los estudiantes"
    )
    
    if uploaded_file is not None:
        try:
            # Leer CSV
            df_csv = pd.read_csv(uploaded_file)
            
            st.subheader("👀 Vista previa del archivo")
            st.dataframe(df_csv.head())
            st.write(f"**Total de estudiantes**: {len(df_csv)}")
            
            # Validar columnas
            if semana == 4:
                columnas_requeridas = ['Quiz1']
            else:
                columnas_requeridas = ['Parcial_1', 'Talleres', 'Quiz1', 'Quiz2', 'Quiz3', 'Quiz4']
                if semana >= 8:
                    columnas_requeridas.append('Quiz5')
            
            columnas_faltantes = [col for col in columnas_requeridas if col not in df_csv.columns]
            
            if columnas_faltantes:
                st.error(f"❌ Faltan las siguientes columnas: {', '.join(columnas_faltantes)}")
            else:
                st.success("✅ El archivo tiene la estructura correcta")
                
                # Botón para procesar
                if st.button("🚀 Procesar Predicciones", type="primary"):
                    with st.spinner("Procesando predicciones..."):
                        resultados_df = predict_batch_students(df_csv, semana)
                    
                    if resultados_df is not None:
                        st.success(f"✅ Predicciones completadas para {len(resultados_df)} estudiantes")
                        
                        # Mostrar resultados
                        st.subheader("📊 Resultados de las Predicciones")
                        
                        # Métricas resumen
                        aprobados = len(resultados_df[resultados_df['Prediccion'] == 'Aprobado'])
                        reprobados = len(resultados_df[resultados_df['Prediccion'] == 'Reprobado'])
                        
                        col_met1, col_met2, col_met3 = st.columns(3)
                        with col_met1:
                            st.metric("Total Estudiantes", len(resultados_df))
                        with col_met2:
                            st.metric("Aprobados", aprobados, delta=f"{aprobados/len(resultados_df):.1%}")
                        with col_met3:
                            st.metric("Reprobados", reprobados, delta=f"{reprobados/len(resultados_df):.1%}")
                        
                        # Tabla de resultados
                        st.dataframe(resultados_df)
                        
                        # Botón de descarga
                        csv_output = resultados_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Descargar Resultados (CSV)",
                            data=csv_output,
                            file_name=f"predicciones_semana_{semana}.csv",
                            mime="text/csv"
                        )
                        
        except Exception as e:
            st.error(f"❌ Error al procesar el archivo: {str(e)}")

# Footer
st.markdown("---")
st.markdown("🤖 **Dashboard desarrollado con Streamlit y XGBoost** | Predicción de rendimiento académico")
