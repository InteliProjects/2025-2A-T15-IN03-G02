# Definição de Métricas e Modelos Candidatos - AprovAI
## Universidad EAFIT - Modelo Preditivo de Risco de Reprovação

### Métricas de Avaliação

#### Métricas Principais

**1. Recall (Sensibilidade) - PRIORIDADE MÁXIMA**
```
Recall = TP / (TP + FN)
```
**Onde:**
- TP = Verdadeiros Positivos (estudantes em risco corretamente identificados)
- FN = Falsos Negativos (estudantes em risco NÃO identificados)

**Explicação Detalhada:**
- **O que mede**: Percentual de estudantes em risco que foram corretamente identificados pelo modelo
- **Por que é crucial**: No contexto educacional, perder um estudante em risco é muito grave. Cada falso negativo representa uma oportunidade perdida de intervenção pedagógica
- **Interpretação prática**: Recall de 85% significa que de cada 100 estudantes que vão reprovar, o modelo identifica 85 deles
- **Meta**: ≥ 85%
- **Impacto no negócio**: Falsos negativos levam ao desperdício de potencial humano e afetam indicadores institucionais

**2. Precisão (Precision)**
```
Precisão = TP / (TP + FP)
```
**Onde:**
- TP = Verdadeiros Positivos (alertas corretos)
- FP = Falsos Positivos (alertas incorretos - estudantes que NÃO estão em risco, mas foram sinalizados)

**Explicação Detalhada:**
- **O que mede**: Percentual de alertas gerados que são realmente corretos
- **Por que é importante**: Professores têm tempo limitado. Muitos falsos positivos geram desconfiança no sistema e sobrecarga desnecessária
- **Interpretação prática**: Precisão de 70% significa que de cada 10 alertas, 7 são reais e 3 são falsos
- **Meta**: ≥ 70%
- **Impacto no negócio**: Falsos positivos consomem tempo dos professores e podem causar ansiedade desnecessária nos estudantes

**3. F1-Score**
```
F1 = 2 × (Precisão × Recall) / (Precisão + Recall)
```

**Explicação Detalhada:**
- **O que mede**: Média harmônica entre precisão e recall, dando peso igual a ambas
- **Por que usar**: Balanceia a necessidade de identificar estudantes em risco (recall) com a eficiência dos alertas (precisão)
- **Interpretação prática**: Um F1-Score alto indica que o modelo é bom tanto em encontrar estudantes em risco quanto em não gerar alarmes falsos
- **Meta**: ≥ 75%
- **Vantagem**: Métrica única para comparar modelos, especialmente útil quando classes estão desbalanceadas

#### Métricas Complementares

**4. Specificity (Especificidade)**
```
Specificity = TN / (TN + FP)
```
**Onde:**
- TN = Verdadeiros Negativos (estudantes que vão aprovar, corretamente identificados como "não em risco")
- FP = Falsos Positivos (estudantes que vão aprovar, incorretamente identificados como "em risco")

**Explicação Detalhada:**
- **O que mede**: Capacidade do modelo de identificar corretamente estudantes que NÃO estão em risco
- **Por que é relevante**: Evita intervenções desnecessárias em estudantes que já estão bem
- **Interpretação prática**: Specificity de 80% significa que de cada 100 estudantes que vão aprovar, 80 são corretamente identificados como "não em risco"
- **Meta**: ≥ 80%
- **Impacto no negócio**: Alta specificity otimiza o uso de recursos pedagógicos e evita ansiedade desnecessária

**5. AUC-ROC (Area Under Curve - Receiver Operating Characteristic)**

**Explicação Detalhada:**

**ROC Curve** é um gráfico que mostra a performance do modelo em todos os thresholds possíveis, plotando a Taxa de Verdadeiros Positivos (Eixo Y) contra a Taxa de Falsos Positivos (Eixo X).

<img src="https://upload.wikimedia.org/wikipedia/commons/1/13/Roc_curve.svg" alt="ROC Curve" width="400"/>

**Fórmulas:**

#### Taxa de Verdadeiros Positivos (TPR):
$$TPR = \frac{TP}{TP + FN}$$

#### Taxa de Falsos Positivos (FPR):
$$FPR = \frac{FP}{FP + TN}$$

Objetivo é maximizar TPR enquanto minimiza FPR.

**AUC-ROC** mede a área sob a curva ROC, variando de 0.5 (modelo aleatório) a 1.0 (modelo perfeito).

<img src="../assets/AUC.png" alt="AUC-ROC" />

#### Cálculo do AUC-ROC:
$$AUC_{ROC} = \int_0^1 TPR(FPR^{-1}(t)) \, dt$$

**Método Computacional (Regra Trapezoidal):**
$$AUC = \sum_{i=1}^{n} \frac{(FPR_i - FPR_{i-1}) \times (TPR_i + TPR_{i-1})}{2}$$

**Onde:**
- **TP** = Verdadeiros Positivos (estudantes em risco corretamente identificados)
- **FP** = Falsos Positivos (estudantes não em risco incorretamente identificados)
- **TN** = Verdadeiros Negativos (estudantes não em risco corretamente identificados)
- **FN** = Falsos Negativos (estudantes em risco não identificados)

- **O que mede**: Capacidade geral do modelo de distinguir entre as duas classes (aprova vs reprova) em todos os possíveis thresholds de decisão
- **Como interpretar**: 
  - AUC = 0.5: Modelo não é melhor que o acaso
  - AUC = 0.7: Modelo razoável
  - AUC = 0.8: Modelo bom
  - AUC = 0.9: Modelo excelente
  - AUC = 1.0: Modelo perfeito
- **Por que usar**: Independe do threshold escolhido e é robusta a classes desbalanceadas
- **Meta**: ≥ 0.80
- **Uso prático**: Comparação objetiva entre diferentes algoritmos de ML

**6. Matriz de Confusão**
```
                    Predito
                 Aprova  Reprova
Real    Aprova    TN      FP
        Reprova   FN      TP
```

**Explicação Detalhada:**
- **TN (True Negatives)**: Estudantes que vão aprovar e foram corretamente identificados
- **FP (False Positives)**: Estudantes que vão aprovar mas foram identificados como em risco (ERRO TIPO I)
- **FN (False Negatives)**: Estudantes que vão reprovar mas não foram identificados (ERRO TIPO II)
- **TP (True Positives)**: Estudantes que vão reprovar e foram corretamente identificados

**Análise de Impacto dos Erros:**
- **Falsos Negativos (FN)**: ERRO CRÍTICO - Estudante reprova sem receber ajuda
- **Falsos Positivos (FP)**: ERRO MODERADO - Desperdício de recursos, mas sem prejuízo ao estudante

**Interpretação no Contexto EAFIT:**
- **Foco principal**: Minimizar FN (não perder estudantes em risco)
- **Foco secundário**: Controlar FP (não sobrecarregar professores)


### Estratégia de Validação

#### Divisão dos Dados
```
- Treinamento: 70% (Semestre 2023-1 completo + parte 2023-2)
- Validação: 15% (parte do 2023-2)
- Teste: 15% (parte do 2023-2)
```

#### Validação Temporal
- **Validação por semestre**: Treinar em 2023-1 e testar em 2023-2
- **Validação progressiva**: Simular predições em diferentes pontos do curso


### Critério de Sucesso Final

**Modelo será considerado bem-sucedido se:**
- Recall ≥ 85% (identifica 85% dos estudantes em risco)
- Precisão ≥ 70% (7 em cada 10 alertas são corretos)
- F1-Score ≥ 75% (balance adequado)
- Especificidade ≥ 80% (minimiza falsos positivos)
- AUC-ROC ≥ 0.80 (boa capacidade de discriminação)

