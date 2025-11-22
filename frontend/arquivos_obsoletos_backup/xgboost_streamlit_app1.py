import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Análise XGBoost - Predição de Aprovação",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title(" Análise XGBoost - Predição de Aprovação de Estudantes")
st.markdown("---")

# Sidebar para configurações
st.sidebar.header(" Configurações")

# Cache para carregar dados
@st.cache_data
def load_data():
    """Carrega os dados pré-processados"""
    try:
        df = pd.read_csv('dados_pre_processados.csv')
        return df
    except FileNotFoundError:
        st.error(" Arquivo 'dados_pre_processados.csv' não encontrado!")
        return None

# Cache para treinar modelo
@st.cache_data
def train_model(X_data, y_data, week_name, params):
    """Treina o modelo XGBoost com os parâmetros especificados"""
    
    # Dividir os dados
    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )
    
    # Calcular scale_pos_weight
    neg_count = y_train.value_counts()[0]
    pos_count = y_train.value_counts()[1]
    scale_pos_weight_value = neg_count / pos_count
    
    # Configurar modelo
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        seed=42,
        scale_pos_weight=scale_pos_weight_value,
        **params
    )
    
    # Treinar modelo
    xgb_model.fit(X_train, y_train)
    
    # Fazer predições
    y_pred = xgb_model.predict(X_test)
    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    
    # Calcular métricas
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    # Relatório de classificação
    class_report = classification_report(
        y_test, y_pred, 
        target_names=['Aprovado (0)', 'Reprovado (1)'],
        output_dict=True
    )
    
    return {
        'model': xgb_model,
        'metrics': metrics,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'X_train': X_train,
        'X_test': X_test,
        'scale_pos_weight': scale_pos_weight_value
    }

def get_features_by_week(df, week):
    """Retorna as features para a semana especificada"""
    target_variable = 'Aprobo_Binary'
    columns_to_drop_base = ['Grupo', 'Calificación_Oficial', 'Aprobo', 'Cuánto mejora?']
    
    if week == 4:
        base_features = ['Quiz1']
        features = [col for col in df.columns 
                   if any(f in col for f in base_features) 
                   and target_variable not in col 
                   and col not in columns_to_drop_base]
    elif week == 8:
        base_features = ['Quiz1', 'Quiz2', 'Quiz3', 'Quiz4', 'Parcial_1']
        features = [col for col in df.columns 
                   if any(f in col for f in base_features) 
                   and target_variable not in col 
                   and col not in columns_to_drop_base]
    
    return features

def plot_confusion_matrix(cm, week_name):
    """Cria um gráfico da matriz de confusão usando Plotly"""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Aprovado', 'Reprovado'],
        y=['Aprovado', 'Reprovado'],
        colorscale='Blues',
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=f'Matriz de Confusão - {week_name}',
        xaxis_title='Predito',
        yaxis_title='Real',
        width=500,
        height=400
    )
    
    return fig

def plot_feature_importance(model, feature_names, top_n=15):
    """Plota a importância das features"""
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False).head(top_n)
    
    fig = px.bar(
        feature_importance, 
        x='importance', 
        y='feature',
        orientation='h',
        title=f'Top {top_n} Features Mais Importantes',
        labels={'importance': 'Importância', 'feature': 'Feature'}
    )
    fig.update_layout(height=600)
    
    return fig

def plot_metrics_comparison(results_week4, results_week8):
    """Compara métricas entre as duas semanas"""
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
    week4_values = [results_week4['metrics'][m] for m in metrics]
    week8_values = [results_week8['metrics'][m] for m in metrics]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Semana 4',
        x=metrics,
        y=week4_values,
        marker_color='lightblue'
    ))
    
    fig.add_trace(go.Bar(
        name='Semana 8',
        x=metrics,
        y=week8_values,
        marker_color='darkblue'
    ))
    
    fig.update_layout(
        title='Comparação de Métricas: Semana 4 vs Semana 8',
        xaxis_title='Métricas',
        yaxis_title='Valores',
        barmode='group',
        height=500
    )
    
    return fig

# Carregar dados
df = load_data()

if df is not None:
    # Informações sobre o dataset
    st.sidebar.markdown("###  Informações do Dataset")
    st.sidebar.write(f"**Total de amostras:** {len(df)}")
    st.sidebar.write(f"**Total de features:** {len(df.columns) - 1}")
    
    # Distribuição da variável alvo
    target_counts = df['Aprobo_Binary'].value_counts()
    st.sidebar.write(f"**Aprovados (0):** {target_counts[0]}")
    st.sidebar.write(f"**Reprovados (1):** {target_counts[1]}")
    
    # Configurações do modelo
    st.sidebar.markdown("###  Parâmetros do Modelo")
    
    # Opção para usar GridSearch ou parâmetros manuais
    use_gridsearch = st.sidebar.checkbox("Usar GridSearchCV", value=False)
    
    if not use_gridsearch:
        n_estimators = st.sidebar.slider("N Estimators", 50, 500, 100)
        learning_rate = st.sidebar.selectbox("Learning Rate", [0.01, 0.05, 0.1, 0.2], index=2)
        max_depth = st.sidebar.slider("Max Depth", 3, 10, 6)
        subsample = st.sidebar.slider("Subsample", 0.5, 1.0, 0.8)
        colsample_bytree = st.sidebar.slider("Colsample Bytree", 0.5, 1.0, 0.8)
        gamma = st.sidebar.slider("Gamma", 0.0, 0.5, 0.0)
        
        params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'gamma': gamma
        }
    else:
        params = {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0.0
        }
    
    # Seleção da semana para análise
    week_option = st.sidebar.selectbox(
        "Selecione a Semana para Análise:",
        ["Ambas", "Semana 4", "Semana 8"]
    )
    
    # Botão para executar análise
    if st.sidebar.button(" Executar Análise", type="primary"):
        
        # Preparar dados
        target_variable = 'Aprobo_Binary'
        y_data = df[target_variable]
        
        # Análise para Semana 4
        if week_option in ["Ambas", "Semana 4"]:
            st.header(" Análise - Semana 4")
            
            features_week4 = get_features_by_week(df, 4)
            X_week4 = df[features_week4]
            
            st.write(f"**Features utilizadas:** {len(features_week4)}")
            
            with st.spinner("Treinando modelo para Semana 4..."):
                results_week4 = train_model(X_week4, y_data, "Semana 4", params)
            
            # Métricas
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Acurácia", f"{results_week4['metrics']['accuracy']:.4f}")
            with col2:
                st.metric("Precisão", f"{results_week4['metrics']['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{results_week4['metrics']['recall']:.4f}")
            with col4:
                st.metric("F1-Score", f"{results_week4['metrics']['f1_score']:.4f}")
            with col5:
                st.metric("AUC", f"{results_week4['metrics']['auc']:.4f}")
            
            # Gráficos
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cm = plot_confusion_matrix(results_week4['confusion_matrix'], "Semana 4")
                st.plotly_chart(fig_cm, use_container_width=True)
            
            with col2:
                fig_importance = plot_feature_importance(results_week4['model'], features_week4)
                st.plotly_chart(fig_importance, use_container_width=True)
            
            # Relatório de classificação
            st.subheader(" Relatório de Classificação - Semana 4")
            class_report_df = pd.DataFrame(results_week4['classification_report']).transpose()
            st.dataframe(class_report_df.round(4))
        
        # Análise para Semana 8
        if week_option in ["Ambas", "Semana 8"]:
            st.header(" Análise - Semana 8")
            
            features_week8 = get_features_by_week(df, 8)
            X_week8 = df[features_week8]
            
            st.write(f"**Features utilizadas:** {len(features_week8)}")
            
            with st.spinner("Treinando modelo para Semana 8..."):
                results_week8 = train_model(X_week8, y_data, "Semana 8", params)
            
            # Métricas
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Acurácia", f"{results_week8['metrics']['accuracy']:.4f}")
            with col2:
                st.metric("Precisão", f"{results_week8['metrics']['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{results_week8['metrics']['recall']:.4f}")
            with col4:
                st.metric("F1-Score", f"{results_week8['metrics']['f1_score']:.4f}")
            with col5:
                st.metric("AUC", f"{results_week8['metrics']['auc']:.4f}")
            
            # Gráficos
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cm = plot_confusion_matrix(results_week8['confusion_matrix'], "Semana 8")
                st.plotly_chart(fig_cm, use_container_width=True)
            
            with col2:
                fig_importance = plot_feature_importance(results_week8['model'], features_week8)
                st.plotly_chart(fig_importance, use_container_width=True)
            
            # Relatório de classificação
            st.subheader(" Relatório de Classificação - Semana 8")
            class_report_df = pd.DataFrame(results_week8['classification_report']).transpose()
            st.dataframe(class_report_df.round(4))
        
        # Comparação entre semanas
        if week_option == "Ambas":
            st.header(" Comparação entre Semanas")
            
            # Gráfico de comparação de métricas
            fig_comparison = plot_metrics_comparison(results_week4, results_week8)
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            # Tabela de comparação
            comparison_data = {
                'Métrica': ['Acurácia', 'Precisão', 'Recall', 'F1-Score', 'AUC'],
                'Semana 4': [
                    results_week4['metrics']['accuracy'],
                    results_week4['metrics']['precision'],
                    results_week4['metrics']['recall'],
                    results_week4['metrics']['f1_score'],
                    results_week4['metrics']['auc']
                ],
                'Semana 8': [
                    results_week8['metrics']['accuracy'],
                    results_week8['metrics']['precision'],
                    results_week8['metrics']['recall'],
                    results_week8['metrics']['f1_score'],
                    results_week8['metrics']['auc']
                ]
            }
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df['Diferença'] = comparison_df['Semana 8'] - comparison_df['Semana 4']
            comparison_df['Melhoria (%)'] = (comparison_df['Diferença'] / comparison_df['Semana 4']) * 100
            
            st.subheader(" Tabela de Comparação")
            st.dataframe(comparison_df.round(4))
    
    # Seção de informações sobre o modelo
    st.markdown("---")
    st.header(" Sobre o Modelo")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ###  Objetivo
        Este modelo XGBoost foi desenvolvido para predizer a aprovação de estudantes com base em suas notas e desempenho em diferentes atividades acadêmicas.
        
        ###  Variável Alvo
        - **Aprobo_Binary**: 
          - `0` = Aprovado
          - `1` = Reprovado
        """)
    
    with col2:
        st.markdown("""
        ###  Características do Modelo
        - **Algoritmo**: XGBoost (Extreme Gradient Boosting)
        - **Tipo**: Classificação Binária
        - **Balanceamento**: Scale pos weight automático
        - **Validação**: Train/Test Split (80/20)
        
        ###  Semanas de Análise
        - **Semana 4**: Features baseadas em Quiz1
        - **Semana 8**: Features baseadas em Quiz1-4 e Parcial_1
        """)

else:
    st.error(" Não foi possível carregar os dados. Verifique se o arquivo 'dados_pre_processados.csv' está no diretório correto.")
