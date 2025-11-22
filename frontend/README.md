# 🎓 Dashboard de Predição de Rendimento Acadêmico

Dashboard interativo desenvolvido com Streamlit e XGBoost para predição do rendimento acadêmico de estudantes, com modelos específicos para diferentes momentos do semestre.

---

## 📋 Funcionalidades

### 🎯 Três Modos de Operação

1. **Predição Individual**: Insira as notas de um estudante e obtenha predição em tempo real
2. **Predição por Lotes (CSV)**: Processe múltiplos estudantes simultaneamente via arquivo CSV
3. **Métricas do Modelo**: Visualize estatísticas detalhadas de desempenho dos modelos

### 📊 Modelos Disponíveis

#### Modelo Semana 4
- **Entrada**: Apenas Quiz1 (primeira avaliação)
- **Acurácia**: 70.71%
- **AUC-ROC**: 0.7570
- **Uso**: Predições precoces no início do semestre
- **Features**: 1 feature de entrada

#### Modelo Semana 8
- **Entradas**: Todas as avaliações até a metade do semestre
  - Parcial_1, Talleres, Quiz1-5
- **Acurácia**: 96.53%
- **AUC-ROC**: 0.9946
- **Uso**: Predições precisas com mais dados disponíveis
- **Features**: 26 features (7 base + 19 engineered)

---

## 🚀 Como Executar

### Iniciar o Dashboard

```bash
cd frontend
streamlit run app.py --server.port 8502
```

Acesse em: **http://localhost:8502**

### Retreinar Modelos (Opcional)

```bash
# Retreinar modelo da semana 4
python -X utf8 train_semana_4_NOVO.py

# Retreinar modelo da semana 8
python -X utf8 train_semana_8_NOVO.py
```

### Testar Predições (Modo Standalone)

```bash
python -X utf8 testar_predicoes.py
```

---

## 📖 Guia de Uso

### 👤 Predição Individual

#### Semana 4 (Predição Precoce)
1. Selecione "Predicción Individual" no menu lateral
2. Escolha "Semana 4"
3. Insira apenas **Quiz1** (0-5)
4. Clique em "Realizar Predicción"

**Resultado**: Aprovado/Reprovado + probabilidades

#### Semana 8 (Predição Completa)
1. Selecione "Predicción Individual" no menu lateral
2. Escolha "Semana 8"
3. Insira todas as notas:
   - Parcial_1 (0-5)
   - Talleres (0-5)
   - Quiz1, Quiz2, Quiz3, Quiz4, Quiz5 (0-5 cada)
4. Clique em "Realizar Predicción"

**Resultado**: Aprovado/Reprovado + probabilidades + features importantes

---

### 📄 Predição por Lotes (CSV)

#### Formato do Arquivo - Semana 4

```csv
Quiz1
4.5
3.2
5.0
2.8
1.5
```

#### Formato do Arquivo - Semana 8

```csv
Parcial_1,Talleres,Quiz1,Quiz2,Quiz3,Quiz4,Quiz5
4.2,4.5,5.0,4.0,3.5,2.5,3.8
3.8,4.0,4.5,4.2,4.0,3.0,4.1
2.5,3.0,3.5,2.8,3.2,2.0,2.9
```

#### Como Usar:
1. Selecione "Predicción por Lotes (CSV)"
2. Escolha a semana (4 ou 8)
3. Faça upload do arquivo CSV
4. Clique em "Procesar Predicciones"
5. Baixe os resultados com o botão "Descargar Resultados"

**Arquivo de saída** inclui:
- Notas originais
- Predição (Aprobado/Reprobado)
- Probabilidad_Aprobado (%)
- Probabilidad_Reprobado (%)

---

### 📊 Métricas do Modelo

Visualize estatísticas completas dos modelos:

1. Selecione "Métricas del Modelo" no menu lateral
2. Escolha a semana (4 ou 8)

**Informações disponíveis:**
- ✅ Acurácia de treino e teste
- ✅ F1-Score
- ✅ Matriz de confusão
- ✅ Validação cruzada (5-fold)
- ✅ Distribuição das classes
- ✅ Features utilizadas
- ✅ Feature importance (semana 8)

---

## 🎯 Interpretação dos Resultados

### Classificação
- **0 = Aprobado**: Estudante aprovado
- **1 = Reprobado**: Estudante reprovado

### Probabilidades
- **Probabilidad Aprobado**: Confiança de aprovação (0-100%)
- **Probabilidad Reprobado**: Confiança de reprovação (0-100%)

### Faixas de Referência

| Probabilidade | Interpretação |
|---------------|---------------|
| > 95% | Muito alta confiança |
| 80-95% | Alta confiança |
| 60-80% | Confiança moderada |
| < 60% | Incerteza (zona crítica) |

---

## ⚙️ Como o Sistema Funciona

### Feature Engineering Automático

O sistema gera automaticamente features matemáticas derivadas:

#### 1. Transformações Unárias
- Raiz quadrada: `Parcial_1_sqrt`, `Talleres_sqrt`

#### 2. Transformações Binárias
- Soma: `Parcial_1_plus_Talleres`, `Talleres_plus_Quiz5`
- Distância Euclidiana: `Parcial_1_Talleres_euclidean`, `Talleres_Quiz3_euclidean`
- Média Geométrica: `Parcial_1_Talleres_geom_mean`
- Média Harmônica: `Parcial_1_Talleres_harm_mean`

#### 3. Transformações Agregadas
- Soma total: `all_features_sum`
- Média: `all_features_mean`
- Mediana: `all_features_median`

### Features Mais Importantes (Semana 8)

| Ranking | Feature | Importância |
|---------|---------|-------------|
| 1º | Parcial_1_plus_Talleres | 53.05% |
| 2º | Parcial_1_Talleres_geom_mean | 5.54% |
| 3º | Talleres_Quiz5_euclidean | 5.47% |

---

## 🔧 Arquivos do Sistema

### Essenciais (Produção)
```
frontend/
├── app.py                                  # Dashboard principal
├── xgb_model_semana_4_without_smote.pkl   # Modelo semana 4
├── xgb_model_semana_8_without_smote.pkl   # Modelo semana 8
├── colunas_treinadas_semana_4.pkl         # Features modelo 4
├── colunas_treinadas_semana_8.pkl         # Features modelo 8
├── metricas_semana_4.pkl                  # Métricas modelo 4
├── metricas_semana_8.pkl                  # Métricas modelo 8
└── dados_pre_processados.csv              # Dataset de treinamento
```

### Desenvolvimento
```
frontend/
├── train_semana_4_NOVO.py                 # Script retreinamento semana 4
├── train_semana_8_NOVO.py                 # Script retreinamento semana 8
├── testar_predicoes.py                    # Testes standalone
├── teste_semana_4.csv                     # Dados de teste
├── teste_semana_8.csv                     # Dados de teste
└── README.md                              # Esta documentação
```

---

## 📊 Desempenho dos Modelos

### Modelo Semana 4

| Métrica | Valor |
|---------|-------|
| Acurácia (teste) | 70.71% |
| F1-Score | 69.62% |
| AUC-ROC | 0.7570 |
| Validação Cruzada | 73.80% ±3.36% |

**Matriz de Confusão:**
```
              Predito
              Aprov  Reprov
Real Aprov     233     27
     Reprov    125    134
```

### Modelo Semana 8

| Métrica | Valor |
|---------|-------|
| Acurácia (teste) | 96.53% |
| F1-Score | 96.53% |
| AUC-ROC | 0.9946 |
| Validação Cruzada | 97.07% ±4.39% |

**Matriz de Confusão:**
```
              Predito
              Aprov  Reprov
Real Aprov     247     13
     Reprov      5    254
```

---

## 🧪 Exemplos de Predições

### Semana 4 (apenas Quiz1)

| Quiz1 | Predição | Prob. Aprovado | Prob. Reprovado |
|-------|----------|----------------|-----------------|
| 0.0 | Reprovado | 10.4% | 89.6% |
| 1.5 | Reprovado | 46.4% | 53.6% |
| 2.5 | Aprovado | 94.3% | 5.7% |
| 4.0 | Aprovado | 53.2% | 46.8% |
| 5.0 | Aprovado | 72.8% | 27.2% |

### Semana 8 (todas as notas)

| Média | Predição | Prob. Aprovado | Prob. Reprovado |
|-------|----------|----------------|-----------------|
| 1.0 | Reprovado | 0.1% | 99.9% |
| 2.5 | Aprovado | 97.3% | 2.7% |
| 3.0 | Reprovado | 0.6% | 99.4% |
| 4.0 | Aprovado | 97.7% | 2.3% |
| 5.0 | Aprovado | 100.0% | 0.0% |

**Nota**: A média 3.0 sendo reprovada indica que o modelo considera a **consistência** das notas, não apenas a média. Estudantes com notas heterogêneas podem ter maior risco.

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Uso |
|------------|-----|
| **Python 3.12** | Linguagem base |
| **Streamlit** | Framework web interativo |
| **XGBoost** | Algoritmo de machine learning |
| **Pandas** | Manipulação de dados |
| **NumPy** | Operações matemáticas |
| **Scikit-learn** | Métricas e validação |
| **imbalanced-learn** | Balanceamento de dados (SMOTE) |
| **Pickle** | Serialização de modelos |

---

## 📦 Dependências

```txt
streamlit>=1.28.0
pandas>=2.1.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
imbalanced-learn>=0.11.0
```

**Instalar dependências:**
```bash
pip install -r requirements.txt
```

---

## ⚠️ Limitações e Considerações

### Modelo Semana 4 (70% acurácia)
- **Por quê?** Predizer aprovação com apenas 1 quiz é desafiador
- **Uso recomendado**: Identificação precoce de alunos em risco
- **Interpretação**: Probabilidades devem ser vistas como indicadores, não certezas

### Modelo Semana 8 (96% acurácia)
- **Força**: Alta precisão com 7 features de entrada
- **Zona de incerteza**: Alunos com notas entre 3.0-3.7 podem ter predições menos confiáveis
- **Feature principal**: `Parcial_1_plus_Talleres` representa 53% da decisão

### Dados Desbalanceados
- **Original**: 92.8% aprovados, 7.2% reprovados
- **Solução aplicada**: SMOTE para balanceamento sintético
- **Resultado**: Modelos mais equilibrados e precisos

---

## 🔄 Como Retreinar os Modelos

Se você tiver novos dados ou quiser ajustar os modelos:

### 1. Atualizar dados_pre_processados.csv
Certifique-se de que o arquivo contém todas as features necessárias.

### 2. Executar scripts de treinamento

```bash
cd frontend

# Treinar modelo semana 4
python -X utf8 train_semana_4_NOVO.py

# Treinar modelo semana 8
python -X utf8 train_semana_8_NOVO.py
```

### 3. Arquivos gerados
Cada script gera:
- `xgb_model_semana_X_without_smote.pkl` - Modelo treinado
- `colunas_treinadas_semana_X.pkl` - Features utilizadas
- `metricas_semana_X.pkl` - Métricas de desempenho

### 4. Validar
```bash
python -X utf8 testar_predicoes.py
```

---

## 📞 Suporte e Troubleshooting

### Problemas Comuns

#### Dashboard não abre
```bash
# Verificar se Streamlit está instalado
pip install streamlit

# Verificar porta disponível
streamlit run app.py --server.port 8503
```

#### Erro ao carregar modelo
- Verifique se todos os arquivos `.pkl` estão no diretório `frontend/`
- Retraine os modelos se necessário

#### CSV não processa
- Verifique formato do CSV (separador: vírgula)
- Confirme nomes das colunas (case-sensitive)
- Certifique-se de que não há linhas vazias

---

## 📈 Roadmap Futuro (Opcional)

### Melhorias Planejadas:
- [ ] Adicionar modelos para semanas 12 e 16
- [ ] Implementar explicabilidade (SHAP values)
- [ ] Criar API REST para integração
- [ ] Dashboard com gráficos interativos
- [ ] Sistema de monitoramento de drift
- [ ] Retreinamento automático periódico

---

## 📄 Licença

Este projeto é parte de um trabalho acadêmico desenvolvido para análise de rendimento estudantil.

---

## 🎓 Créditos

**Desenvolvido com:** Streamlit, XGBoost e técnicas avançadas de Feature Engineering

**Assistência técnica:** Claude AI (Anthropic)

**Data:** Outubro de 2025

---

## 📚 Recursos Adicionais

### Arquivos de Exemplo
- `teste_semana_4.csv` - Exemplos para semana 4
- `teste_semana_8.csv` - Exemplos para semana 8

### Documentação Técnica
Consulte os scripts de treinamento para detalhes sobre:
- Processo de feature engineering
- Técnicas de balanceamento (SMOTE)
- Hiperparâmetros dos modelos
- Validação cruzada

---

**🚀 Sistema pronto para uso em produção!**

Para iniciar: `streamlit run app.py --server.port 8502`
