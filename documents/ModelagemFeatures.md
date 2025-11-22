# 4.3.1. Justificativa das Features

## Introdução à Seleção de Features

O modelo preditivo desenvolvido para a Universidad EAFIT utiliza um conjunto cuidadosamente selecionado de **27 features** que incluem tanto **variáveis originais** quanto **features matematicamente geradas**. Esta seleção foi baseada em dois critérios fundamentais:

### 1. **Disponibilidade Temporal das Features Originais**
As features originais (`Parcial_1`, `Talleres`, `Quiz1-Quiz5`, `TiempoQ5`) foram selecionadas por representarem dados que estarão **disponíveis no momento da predição** (aproximadamente na semana 8 do curso), permitindo intervenções pedagógicas efetivas antes do final do semestre.

### 2. **Seleção Baseada em Análise de Correlação**
As features matematicamente geradas foram identificadas através de um processo rigoroso de **feature engineering** e análise de correlação realizada no notebook `TesteDeCorrelaçãov2.ipynb`. Este processo envolveu:

- **Geração de 400+ features** através de transformações matemáticas (operações aritméticas, funções trigonométricas, distâncias euclidianas, médias geométricas/harmônicas)
- **Análise de correlação** com a variável target `Aprobó`
- **Seleção das top 25 features** com maior correlação (≥ 0.5)
- **Filtragem final** considerando redundância e interpretabilidade pedagógica

## Justificativa Individual das Features

| **Categoria** | **Feature** | **Justificativa** | **Correlação com Aprobó** |
|---------------|-------------|-------------------|---------------------------|
| **Avaliações Principais** | `Parcial_1` | Primeira avaliação formal do curso. Indicador direto do desempenho inicial do estudante e base para todas as features combinadas. | Moderada (Base) |
| | `Talleres` | Atividades práticas contínuas. Refletem engajamento, dedicação e compreensão aplicada dos conceitos. Complementam as avaliações formais. | Moderada (Base) |
| **Quizzes Sequenciais** | `Quiz1`, `Quiz2`, `Quiz3`, `Quiz4`, `Quiz5` | Avaliações frequentes que capturam a evolução do aprendizado. Permitem detectar padrões de declínio ou melhoria ao longo do tempo. Fundamentais para calcular tendências. | Variável por Quiz |
| **Comportamento Temporal** | `TiempoQ5` | Tempo gasto no Quiz 5. Pode indicar dificuldades de compreensão (muito tempo) ou falta de engajamento (pouco tempo). Métrica comportamental única. | Comportamental |
| **Combinações Lineares** | `Parcial_1_plus_Talleres` | Soma do desempenho acadêmico formal + prático. Captura o desempenho geral do estudante combinando diferentes tipos de avaliação. | **+0.608** |
| | `Parcial_1_plus_Quiz5` | Combinação da avaliação formal inicial com o último quiz disponível. Mostra consistência entre diferentes momentos do curso. | **+0.535** |
| | `Parcial_1_plus_Quiz3` | Combina avaliação formal com quiz do meio do período. Útil para detectar estudantes que mantêm performance estável. | **+0.532** |
| | `Talleres_plus_Quiz5` | Soma de atividades práticas + quiz recente. Indica estudantes ativos e engajados até o momento da predição. | **+0.537** |
| | `Talleres_plus_Quiz3` | Combinação de atividades práticas com quiz intermediário. Complementa a análise de engajamento contínuo. | **+0.548** |
| **Distâncias Euclidianas** | `Parcial_1_Talleres_euclidean` | Distância euclidiana entre Parcial_1 e Talleres. Mede a **consistência** entre avaliação formal e prática. Baixa distância = performance equilibrada. | **+0.608** |
| | `Parcial_1_Quiz5_euclidean` | Distância entre primeira avaliação e último quiz. Detecta **degradação ou melhoria** da performance ao longo do tempo. | **+0.578** |
| | `Parcial_1_Quiz3_euclidean` | Distância entre primeira avaliação e quiz intermediário. Permite identificar problemas de aprendizado no meio do curso. | **+0.532** |
| | `Talleres_Quiz5_euclidean` | Distância entre atividades práticas e último quiz. Mede consistência entre diferentes tipos de atividades de aprendizado. | **+0.566** |
| | `Talleres_Quiz3_euclidean` | Distância entre atividades práticas e quiz intermediário. Identifica desalinhamento entre teoria e prática. | **+0.548** |
| | `Talleres_Quiz4_euclidean` | Distância entre atividades práticas e Quiz 4. Complementa a análise de consistência temporal. | **+0.530** |
| | `Parcial_1_Quiz4_euclidean` | Distância entre primeira avaliação e Quiz 4. Detecta variações de performance antes do período crítico. | **+0.515** |
| **Médias Especializadas** | `Parcial_1_Talleres_geom_mean` | Média geométrica entre Parcial_1 e Talleres. **Penaliza desempenhos muito desbalanceados** - se uma nota for muito baixa, a média geométrica será baixa. | **+0.600** |
| | `Parcial_1_Talleres_harm_mean` | Média harmônica entre Parcial_1 e Talleres. **Ainda mais sensível a valores baixos** que a média geométrica. Identifica estudantes com fraquezas críticas. | **+0.581** |
| **Transformações Matemáticas** | `Talleres_sqrt` | Raiz quadrada de Talleres. **Suaviza diferenças** entre notas altas, enfatizando a distinção entre notas baixas e médias. | **+0.552** |
| | `Parcial_1_sqrt` | Raiz quadrada de Parcial_1. Aplicação da mesma lógica de suavização para a primeira avaliação formal. | **+0.550** |
| **Agregações Globais** | `all_features_median` | Mediana de todas as features numéricas do estudante. **Robusta a outliers** - representa o desempenho típico sem ser afetada por notas extremas. | **+0.606** |
| | `all_features_mean` | Média aritmética de todas as features. Captura o **desempenho geral** do estudante considerando todas as dimensões avaliadas. | **+0.592** |
| | `all_features_sum` | Soma de todas as features. **Magnitude absoluta** do desempenho total - favorece estudantes consistentemente bons em múltiplas dimensões. | **+0.592** |

## Conclusão da Seleção

Este conjunto de **27 features** foi estrategicamente escolhido para:

### **Capturar Múltiplas Dimensões do Desempenho**
- **Avaliações formais** (Parcial_1)
- **Atividades práticas** (Talleres) 
- **Avaliações contínuas** (Quiz1-5)
- **Comportamento temporal** (TiempoQ5)

### **Detectar Padrões Complexos**
- **Consistência** entre diferentes tipos de avaliação (distâncias euclidianas)
- **Degradação temporal** da performance (combinações com quizzes recentes)
- **Robustez do desempenho** (médias especializadas que penalizam inconsistências)

### **Garantir Aplicabilidade Prática**
- Todas as features estarão **disponíveis na semana 8**
- Permitem **intervenção pedagógica precoce**
- Balanceiam **alta correlação** com **interpretabilidade**

### **Evitar Redundância**
Embora algumas features tenham correlações altas entre si (>0.9), cada uma captura **nuances específicas** do comportamento acadêmico que podem ser valiosas para diferentes tipos de estudantes em risco.

