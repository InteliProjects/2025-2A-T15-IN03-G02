# Documentação Modelo Preditivo - Inteli

## OrácuLOS
### Giusepes

[Antonio Filisetti Yoshinaga Di Cillo](https://www.linkedin.com/in/antoniodicillo/)

[Caue Taddeo](https://www.linkedin.com/in/caue-taddeo-956194362/)

[Diego Figueiredo Silva](https://www.linkedin.com/in/diegofigueiredos/)

[Guilherme Schmidt](https://www.linkedin.com/in/guilherme-schmidt-9454aa348/)

[Rafael Cabral](https://www.linkedin.com/in/-rafael-cabral/)

[Rafael Santana Rodrigues](https://www.linkedin.com/in/rafael-santana-rodrigues/)

[Thulio Bacco Pinto]()


## Sumário

[1. Introdução](#c1)

[2. Objetivos e Justificativa](#c2)

[3. Metodologia](#c3)

[4. Desenvolvimento e Resultados](#c4)

[5. Conclusões e Recomendações](#c5)

[6. Referências](#c6)

[Anexos](#attachments)

## <a name="c1"></a>1. Introdução

&emsp; A Universidade EAFIT, situada em Medellín, Colômbia, é uma instituição de ensino superior amplamente reconhecida por seu compromisso com a formação integral de seus estudantes. Destaca-se por promover práticas de inovação educacional e pelo desenvolvimento de projetos que integram tecnologia e conhecimento multidisciplinar, visando oferecer soluções eficazes para desafios do mundo real. A problemática se encontra na persistência, ainda que baixa, da taxa de reprovação e na ausência de mecanismos eficazes para identificar precocemente estudantes em risco. Essa detecção tardia limita as possibilidades de intervenção docente e é agravada pela inexistência de processos automatizados e pela análise não oportuna dos dados disponíveis. Com a expansão prevista da disciplina para novos cursos, projeta-se um aumento proporcional na complexidade do gerenciamento dessas situações.

## <a name="c2"></a>2. Objetivos e Justificativa

### 2.1 Objetivos

&emsp; Conforme mencionado na introdução, a EAFIT é uma instituição de ensino superior reconhecida por sua excelência acadêmica, compromisso com a inovação educacional e foco na formação integral de seus estudantes. Fundada com a missão de promover o desenvolvimento intelectual e profissional, a EAFIT estrutura seu modelo educacional em práticas pedagógicas que valorizam o acompanhamento próximo dos alunos, a integração de tecnologia e a busca por soluções que atendam às necessidades de uma comunidade acadêmica diversa. Atualmente, a univerdade concentra esforços em enfrentar o desafio de identificar com antecendência alunos em risco de reprovação, utilizando dados acadêmicos dos semestres anteriores, para embasar intervenções personalizadas. Dessa forma, os principais objetivos da EAFIT incluem reduzir significativamente as taxas de reprovação por meio de um modelo preditivo, capacitar professores com essa ferramenta baseada em dados para otimizar o suporte aos estudantes e fomentar um ambiente de aprendizado inclusivo, assegurando que um número crescente de alunos alcance o sucesso acadêmico, fortalecendo a reputação da instituição como referência em educação de qualidade.

### 2.2 Proposta de solução

&emsp; O desafio que a EAFIT enfrenta é a dificuldade de identificar com antecedência quais alunos correm risco de reprovar na disciplina de Pensamento Computacional, para que os professores possam agir a tempo e oferecer apoio antes do fim do semestre. Dessa forma, foi colocada como proposta de solução o desenvolvimento de um modelo preditivo que utilizará os dados acadêmicos fornecidos pela EAFIT para treinar o sistema e estimar a probabilidade de um aluno sofrer retenção antes da conclusão do curso. Esses dados incluem notas de quizzes, avaliações parciais, projetos e o tempo gasto nas atividades, permitindo que o modelo reconheça padrões de desempenho que indiquem dificuldades de aprendizado.

&emsp;Para o desenvolvimento desse sistema, foi escolhido o modelo XGBoosting, uma técnica de aprendizado de máquina baseada em árvores de decisão que combina várias predições simples para formar um resultado final mais preciso. O XGBoost foi selecionado por seu bom desempenho em tarefas de classificação e por lidar bem com diferentes tipos de variáveis e volumes de dados, o que o torna ideal para prever o desempenho acadêmico dos estudantes.

&emsp; O modelo será treinado com dados reais de semestres anteriores, aprendendo a identificar comportamentos e resultados que costumam estar relacionados à reprovação. Com base nessas informações, ele poderá gerar alertas antecipados para os docentes, mostrando não só quais alunos estão em risco, mas também em quais tipos de avaliação o estudante apresenta maior dificuldade. Assim, identificar esses estudantes de forma antecipada pode ajudar a EAFIT a oferecer acompanhamento personalizado, como tutorias, reforços e feedbacks direcionados, melhorando o rendimento dos alunos ao longo do curso.

&emsp; Por fim, este modelo preditivo atende aos objetivos da EAFIT ao facilitar o processo de identificação de estudantes em risco, possibilitando que os professores tomem decisões baseadas em dados e ajam antes que a reprovação ocorra.


### 2.3 Justificativa

&emsp; O modelo preditivo baseado em XGBoost oferece capacidade excepcional de transformar dados acadêmicos em insights acionáveis. Com predições antecipadas de até 6 semanas antes do final do semestre, permite intervenções pedagógicas efetivas e identificação precisa de estudantes em risco através de análise de padrões complexos não-lineares.

#### 2.3.1 Benefícios Estratégicos

**Para os Docentes:**

- Redução significativa do tempo em análises manuais, liberando foco para atividades pedagógicas diretas
- Decisões baseadas em evidências quantitativas precisas ao invés de intuições
- Identificação específica das áreas de dificuldade de cada estudante para intervenções direcionadas

**Para os Estudantes:**

- Detecção precoce de riscos acadêmicos com tempo hábil para recuperação
Acompanhamento contínuo e personalizado ao longo do semestre
- Redução da ansiedade através de suporte proativo antes que problemas se tornem críticos

**Para a Instituição:**

- Melhoria potencial de 15-20% nas taxas de aprovação e retenção
- Otimização estratégica de recursos pedagógicos direcionados onde são mais necessários
- Posicionamento como referência em inovação educacional na América Latina

#### 2.3.2 Diferenciação Competitiva

&emsp; A solução se diferencia por sua abordagem preventiva versus métodos reativos tradicionais, utilizando precisão algorítmica do XGBoost para capturar relações complexas que análises manuais não conseguem detectar. Oferece escalabilidade técnica para outras disciplinas sem reestruturação, mantendo interpretabilidade suficiente para que educadores compreendam os fatores de risco identificados.

&emsp; Diferentemente de sistemas "caixa preta", fornece insights claros sobre causas específicas através de métricas de importância de features, permitindo adaptabilidade dinâmica com aprendizado contínuo baseado em novos dados semestrais. Esta combinação única de sofisticação técnica e usabilidade prática estabelece um novo paradigma de gestão acadêmica orientada por dados.

## <a name="c3"></a>3. Metodologia

A base da pesquisa sobre a metodologia está referenciada na seção 6 - [003]

### 3.1 Introdução à Metodologia CRISP-DM

&emsp; A CRISP-DM (Cross Industry Standard Process for Data Mining) é um modelo metodológico amplamente aceito para orientar projetos de mineração de dados e ciência de dados. Proposto em 1996, consolidou-se como um padrão de referência por sua natureza flexível, interativa e não linear, permitindo sua aplicação em diferentes setores e contextos organizacionais.
O modelo é estruturado em seis etapas principais, as quais, embora apresentadas de forma sequencial, são iterativas, admitindo retornos e ajustes em fases anteriores conforme novas descobertas surgem durante o processo.

### 3.2 Etapas da metodologia
### 3.2.1  Compreensão do Negócio (Business Understanding)
A primeira etapa tem como foco central a tradução dos objetivos organizacionais em objetivos de mineração de dados. Trata-se de compreender o contexto do problema, as restrições do negócio, os indicadores de sucesso e o impacto esperado dos resultados. Essa fase é essencial, pois define a relevância prática do projeto e garante que a solução proposta esteja alinhada às metas estratégicas.

### 3.2.2 Compreensão dos Dados (Data Understanding)
Nesta fase, inicia-se o processo de coleta e exploração inicial dos dados disponíveis. O objetivo é avaliar a qualidade, completude, consistência e representatividade das informações. São realizadas análises descritivas preliminares, como estatísticas básicas, distribuições, correlações e detecção de outliers. Essa exploração permite identificar potenciais problemas e direcionar ajustes necessários nas etapas seguintes.

### 3.2.3 Preparação dos Dados (Data Preparation)
A preparação dos dados é a etapa mais trabalhosa do processo, correspondendo frequentemente à maior parte do esforço em um projeto de ciência de dados. Aqui, realizam-se atividades de seleção, limpeza, transformação e formatação dos dados para criar o dataset final, pronto para a modelagem. Inclui tratamento de valores ausentes, normalização, codificação de variáveis categóricas, criação de novas variáveis derivadas e integração de diferentes fontes de dados.

### 3.2.4 Modelagem (Modeling)
Nesta fase, diferentes técnicas de modelagem estatística e de aprendizado de máquina são aplicadas. São testados algoritmos variados, ajustados hiperparâmetros e comparados desempenhos, visando encontrar os modelos mais adequados aos dados e objetivos definidos. É comum que esta etapa exija retorno à preparação dos dados, já que muitos algoritmos requerem formatos específicos ou pré-processamentos diferenciados.

### 3.2.5 Avaliação (Evaluation)
Após a construção dos modelos, realiza-se uma análise crítica de sua qualidade, robustez e capacidade de generalização. Não se trata apenas de avaliar métricas de performance (acurácia, precisão, recall, RMSE, entre outras), mas também de verificar se os modelos realmente respondem às necessidades do negócio estabelecidas na primeira etapa. É nesta fase que se decide se o modelo está pronto para ser implantado ou se ajustes adicionais são necessários.

### 3.2.6 Implantação (Deployment)
A etapa final corresponde à implementação prática da solução, de modo que os resultados possam ser utilizados em um ambiente real e gerar valor efetivo. A implantação pode assumir diferentes formas: desde relatórios para apoio à decisão até a integração de modelos preditivos em sistemas de produção. É igualmente importante prever mecanismos de monitoramento e manutenção, tendo em vista que os dados podem evoluir com o tempo, impactando a validade do modelo.

### 3.3 Considerações
O grande diferencial do CRISP-DM está em sua abordagem iterativa. Diferente de metodologias lineares, ele reconhece a necessidade de retorno a fases anteriores sempre que surgem novos insights. Essa característica confere maior resiliência e adaptabilidade ao processo, tornando-o aplicável tanto em projetos exploratórios quanto em soluções de alto impacto.

Outro ponto relevante é que o CRISP-DM separa claramente as dimensões técnicas e de negócio, garantindo que o foco final não se restrinja a resultados estatísticos, mas sim à geração de valor para a organização.

## <a name="c4"></a>4. Desenvolvimento e Resultados
### 4.1. Compreensão do Problema
#### 4.1.1. Contexto da indústria 


&nbsp; &nbsp; &nbsp; &nbsp;A universidade EAFIT, localizada em Medellín, enfrenta competição significativa no mercado da educação superior privada de Antioquia. Com base nos rankings acadêmicos e suas características institucionais, dentre os principais concorrentes podem ser observados a Universidad Pontificia Bolivariana (UPB), a qual é reconhecida como a primeira universidade privada em qualidade de investigação, com forte presença em engenharia, administração, medicina e ciências sociais. Ademais, a Universidad de Antioquia é outra forte concorrente que pode ser observada, à medida que se destaca como a primeira posição segundo o ranking THE (Times Higher Education) em 2024, que possui forte atuação em ciências, psicologia e artes. Por fim, a universidad CES reconhecida como a segundo lugar no ranking THE, que possui um grande destaque na área de saúde. <br>
&nbsp; &nbsp; &nbsp; &nbsp;Para compreender o modelo de negócio da universidade EAFIT, é necessário observar diversos fatores, como por exemplo sua fonte de receita e propostas de valor. Nesse contexto, a universidade é uma fundação privada, mas sem foco em fins lucrativos e orientada para o impacto social, dessa forma sua atuação busca equilibrar sustentabilidade financeira com responsabilidade educacional e regional. Seu modelo de receitas é altamente diversificado, sendo que a maior parte provém de serviços de ensino, enquanto uma parcela significativa vem de atividades complementares como consultorias, projetos de pesquisa e serviços laboratoriais. Ademais, a EAFIT inova ao fornecer um modelo de financiamento estudantil próprio (“EAFIT a tu alcance”) com condições mais acessíveis e juros reduzidos. Por fim, a EAFIT  se consolida como uma instituição academicamente sólida e comprometida com o desenvolvimento social. <br>
&nbsp; &nbsp; &nbsp; &nbsp;Outrossim, em relação ao setor no qual a universidade está inserida, o ensino superior colombiano, vive um momento de intensas transformações e desafios, as tendências do setor refletem movimentos globais, mas também possuem especificidades locais como evolução tecnológica e mudança no perfil do estudante. Algumas delas podem ser descritas como, o ensino híbrido e personalizado, o qual combina aulas presenciais e online, significando que as instituições de ensino estão investindo cada vez mais em tecnologias que permitem um aprendizado mais flexível e personalizado. Ademais, o uso de inteligência artificial aplicada à educação vem ganhando espaço, tanto no suporte ao ensino quanto na análise de dados para melhorar a experiência acadêmica.

### 5 Forças de Porter
&nbsp; &nbsp; &nbsp; &nbsp;Segundo o livro "Entendendo Michael Porter", escrito por Magretta (2019) e que destrincha a teoria de Michael Porter, o modelo de 5 forças de Porter consiste em um framework de análise de um setor de mercado que contém os seguintes itens: rivalidade entre concorrentes, poder de barganha dos clientes, poder de barganha dos fornecedores, ameaça de novos entrantes e ameaças de produtos substitutos. Além disso, ele explicita o nível de competitividade nele, fornecendo um panorama setorial significativo. A seguir <br>
&nbsp; &nbsp; &nbsp; &nbsp;Dessa forma, a fim de compreender o setor no qual a universidade EAFIT está inserida, foi efetuada a modelagem das 5 forças de Porter nesse contexto, a figura a seguir mostra essa modelagem de forma resumida e logo após há uma explicação mais aprofundada de como ela se aplica no projeto.

<p align = "center"> Figura 1 - 5 forças de Porter</p>

<img src= "../assets/5-FORCAS-DE-PORTER.webp"></img>

<p align= "center"> Fonte: blog.egestor (2025).</p>

### Rivalidade entre os concorrentes
&nbsp; &nbsp; &nbsp; &nbsp;Primeiramente, assim como já foi mencionado anteriormente a competição entre as universidades privadas e públicas em Medellín e na Colômbia é intensa, assim disputando alunos, professores de alto nível e reputação institucional com universidades como UPB, CES, Antioquia, entre outras.

### Ameaça de novos entrantes
&nbsp; &nbsp; &nbsp; &nbsp;Embora abrir uma universidade de alta qualidade exija grandes investimentos e acreditações, novos entrantes surgem, incluindo universidades estrangeiras, polos tecnológicos e plataformas online internacionais, à medida que devido o crescimento do ensino à distância acaba reduzindo barreiras tradicionais, aumentando o potencial de novos novos concorrentes, mesmo que com modelos diferentes.

### Poder de barganha dos fornecedores
&nbsp; &nbsp; &nbsp; &nbsp;Em relação a essa força, o poder de barganha dos “fornecedores” pode ser representado por professores de alta qualidade, fornecedores de tecnologia educacional, editoras e colaboradores externos. Dessa forma, universidades de prestígio, como a EAFIT, conseguem atrair bons profissionais pelo reconhecimento, embora o mercado é global e extremamente competitivo, conferindo alto poder aos fornecedores.

### Poder de barganha dos clientes
&nbsp; &nbsp; &nbsp; &nbsp;Alunos e famílias são cada vez mais exigentes em relação à qualidade, empregabilidade, internacionalização e flexibilidade de pagamento. Com a facilidade de transferências, acesso ampliado à informação e múltiplas opções (inclusive internacionais e online), o poder de escolha do aluno é alto, o que acaba forçando as universidades a inovar em serviços, currículos e financiamento acadêmico.

### Ameaça de produto substituto
&nbsp; &nbsp; &nbsp; &nbsp;Em relação a ameaça de um produto substituto, no caso de uma universidade como a EAFIT vem de alternativas educativas que oferecem flexibilidade, menor custo ou credenciamento moderno, como cursos online, microcredenciais, certificações modulares e até plataformas de IA personalizada ou ensino autodirigido. Essas opções desafiam o modelo tradicional de graduação ao permitir que estudantes adquiram habilidades específicas sem dedicar anos a um programa completo, reduzindo tempo, investimento financeiro e rigidez acadêmica. Portanto para EAFIT, reconhecida como uma instituição de alta qualidade e consolidada, isso significa a necessidade de reforçar seu valor percebido, destacando seus diferenciais, como por exemplo, excelência acadêmica, para assim mitigar o movimento causado por essas alternativas.
<br>


#### 4.1.2. Análise SWOT 

 Segundo Porter (1989), a vantagem competitiva de uma instituição depende de sua capacidade de compreender e explorar o ambiente em que atua, alinhando seus recursos internos às oportunidades externas. Essa perspectiva estratégica, aplicada ao contexto educacional, permite que universidades identifiquem onde concentrar esforços para manter sua relevância e ampliar seu impacto. Para Chiavenato (2014), compreender os fatores internos e externos que influenciam o desempenho organizacional é um passo essencial para o desenvolvimento de ações consistentes e sustentáveis. Com base nesse entendimento, foi realizada uma análise estruturada sobre a Universidad EAFIT, considerando aspectos acadêmicos, tecnológicos e de inserção no cenário educacional.

![Análise SWOT](extras/frameswot.png)

De acordo com a análise SWOT da empresa representada acima, temos:

## Forças
Reputação acadêmica consolidada: A EAFIT é reconhecida na Colômbia e internacionalmente pela qualidade de ensino, atraindo alunos e professores qualificados e fortalecendo sua imagem no cenário educacional.

Ambiente inovador e criativo: A universidade promove um espaço que estimula a criatividade, a pesquisa e a interação entre docentes e estudantes, favorecendo o desenvolvimento de projetos diferenciados.

Projeção internacional: O envolvimento em projetos internacionais amplia horizontes acadêmicos e culturais, enriquecendo o aprendizado e fortalecendo a rede de parcerias.

Foco em tecnologia e inovação: A oferta de cursos voltados à tecnologia prepara os estudantes para o mercado moderno, alinhando a instituição às tendências educacionais globais.

## Fraquezas
Métodos de ensino tradicionais: Apesar de avanços, a manutenção de abordagens conservadoras dificulta a rápida adaptação a novos processos e tecnologias.

Organização limitada de dados: A gestão das informações dos alunos nem sempre é eficiente, o que pode dificultar decisões baseadas em dados.

Falta de ferramentas de acompanhamento: A ausência de sistemas automáticos para monitorar o desempenho discente limita ações preventivas e corretivas.

Evasão estudantil: A repetição excessiva de matérias pode aumentar o abandono dos cursos e impactar os resultados acadêmicos.

## Oportunidades
Parcerias com empresas de tecnologia: A universidade pode aplicar ideias e inovações desenvolvidas internamente em colaboração com o setor privado, fortalecendo a transferência de conhecimento.

Atração de novos perfis de alunos: O interesse crescente em metodologias modernas e práticas pode ampliar o alcance da instituição.

Criação de soluções educacionais: Projetos acadêmicos podem se transformar em ferramentas digitais, como aplicativos e plataformas, ampliando o impacto institucional.

Reconhecimento como referência em inovação: Ao investir em práticas diferenciadas, a EAFIT pode se consolidar como modelo de ensino inovador na América Latina.

## Ameaças
Instabilidade política e econômica: Mudanças no cenário nacional podem reduzir investimentos em educação e inovação.

Concorrência crescente: Universidades com mais recursos, inclusive internacionais, disputam alunos e professores qualificados.

Desigualdade no acesso à tecnologia: Nem todos os alunos possuem recursos para aproveitar plenamente as soluções digitais.

Sobrecarga docente: A alta demanda de trabalho pode dificultar a adoção de novas metodologias e ferramentas.

De acordo com Drucker (2006), organizações bem-sucedidas são aquelas que conseguem transformar mudanças externas em oportunidades e que sabem aprimorar continuamente seus recursos e processos internos. Observando o cenário da Universidad EAFIT, nota-se que seu prestígio no meio acadêmico e sua capacidade de inovar oferecem bases sólidas para expandir projetos em colaboração com empresas do setor tecnológico, fortalecendo sua presença no mercado educacional. No entanto, como salienta Christensen et al. (2011), instituições que não acompanham o ritmo das inovações correm o risco de perder espaço para concorrentes mais adaptáveis. Assim, a reflexão sobre a interação entre fatores internos e externos torna-se crucial para que a universidade mantenha seu protagonismo e desenvolva estratégias que podem trazer vantagens para o mercado de trabalho.




## 4.1.3. Planejamento Geral da Solução


### a) Dados Disponíveis

**Fonte:** Universidad EAFIT - Sistema acadêmico de um curso obrigatório do primeiro semestre

**Conteúdo dos dados:**
- **Dados demográficos:** Idade, gênero, tipo de documento, programa acadêmico, classificação STEM
- **Dados acadêmicos:** Notas de parciais (Parcial_1, Parcial_2), projetos (Projeto_Parte1, Projeto_Parte2), talleres e quizes (Quiz1 a Quiz8)
- **Dados temporais:** Timestamps e tempos de realização para cada quiz (TiempoQ1 a TiempoQ8)
- **Dados de melhoria:** Indicadores de melhoria nas notas dos quizes e magnitude da melhoria
- **Cronograma do curso:** Dificuldade das avaliações, temas abordados, semanas de avaliação
- **Variável objetivo:** Status final do aluno (Aprovado/Reprovado)

**Volume:** Aproximadamente 600 estudantes por período acadêmico, com dados de múltiplos períodos (2023-1 e 2023-2).

### b) Solução Proposta

Desenvolvimento de um **modelo preditivo de IA** que identifica estudantes em risco de reprovação antes da finalização do curso, permitindo intervenções pedagógicas antecipadas.

**Componentes principais:**
- **Modelo de classificação binária** para predizer aprovação/reprovação
- **Sistema de predição dinâmica** que atualiza previsões após cada avaliação (a partir da semana 5)
- **Dashboard interativo** com diferentes níveis de acesso (professor: sala / coordenador: turma)
- **Sistema de alertas automáticos** em caso de mudança de status de risco
- **Relatórios semanais** comparando previsões com resultados reais
- **Manual de capacitação** para docentes

### c) Como a Solução Proposta Será Utilizada

**Fase de Implementação:**
1. **Semanas 1-4:** Período de letramento e acúmulo das primeiras notas
2. **A partir da semana 5:** Início das predições baseadas em dados parciais
3. **Atualização contínua:** Nova previsão gerada a cada lançamento de nota
4. **Relatórios semanais:** Análise comparativa entre previsões e resultados reais

**Utilização pelos usuários:**
- **Professores:** Acesso às predições de seus alunos, recebimento de alertas de risco, consulta de fatores impactantes no desempenho
- **Coordenadores:** Visão geral das turmas, análise de tendências, planejamento de intervenções em escala
- **Sistema:** Geração automática de alertas quando estudantes mudam de status (aprovado → risco de reprovação)

### d) Benefícios Trazidos pela Solução Proposta

**Para os Docentes:**
- **Maior eficiência** nas análises de desempenho estudantil
- **Melhor alocação de tempo** focando em alunos que realmente precisam de suporte
- **Apoio às decisões pedagógicas estratégicas** baseadas em dados concretos
- **Redução da sobrecarga de trabalho** através da automação de monitoramento

**Para os Estudantes:**
- **Detecção antecipada** de dificuldades antes que se tornem críticas
- **Acompanhamento contínuo** ao longo do semestre
- **Personalização do ensino** para necessidades específicas
- **Maior probabilidade de sucesso** através de intervenções oportunas

**Para a Instituição:**
- **Aumento da taxa de retenção** estudantil
- **Melhoria dos indicadores acadêmicos** gerais
- **Otimização de recursos** educacionais
- **Fortalecimento da reputação** como instituição inovadora

### e) Critério de Sucesso

**Métricas Técnicas:**
- **Precisão do modelo** ≥ 85% na identificação de estudantes em risco
- **Recall** ≥ 80% para garantir que poucos estudantes em risco passem despercebidos
- **F1-Score** balanceado para otimizar precisão e recall
- **Predição antecipada** efetiva a partir da semana 5 (11 semanas antes do final)

**Métricas de Impacto:**
- **Redução da taxa de reprovação** em pelo menos 15% nos cursos piloto
- **Aumento da satisfação docente** medida através de surveys pós-implementação
- **Tempo de resposta** para intervenções reduzido de semanas para dias
- **Taxa de utilização** do sistema pelos docentes ≥ 90%

**Critérios Qualitativos:**
- **Facilidade de uso** confirmada através de treinamentos com corpo docente
- **Integração efetiva** aos processos pedagógicos existentes
- **Aceitação** do sistema pelas personas identificadas (professores e coordenadores)
- **Sustentabilidade** da solução para implementação em outros cursos

**Marco de Sucesso Principal:**
O projeto será considerado bem-sucedido quando conseguir identificar pelo menos 80% dos estudantes que reprovarão com pelo menos 6 semanas de antecedência, permitindo tempo suficiente para intervenções pedagógicas efetivas.

## 4.1.4. Value Proposition Canvas
“Value is what buyers are willing to pay, and it must be created and delivered before it can be captured.”, Michael E. Porter, Competitive Advantage, 1985. 

Essa é uma citação de um professor e teórico de negócios da Harvard Business School, que evidencia a necessidade de gerar e apresentar o valor agregado da sua solução ao cliente. Diante disso, a ferramenta Canvas Proposta de Valor cumpre o papel de estudar e exemplificar a relação entre as dores dos clientes e os ganhos proporcionados pela solução proposta, de modo a comparar fatores negativos e positivos que destacam a necessidade da solução como caminho para sanar os problemas.

![](../assets/CanvasProposta.jpg)

### Tarefas do Cliente
Os docentes precisam monitorar continuamente o desempenho dos estudantes, identificar sinais de dificuldade, aplicar intervenções pedagógicas no momento certo, manter a taxa de aprovação dentro das metas institucionais e reduzir a evasão. Além disso, devem gerenciar grandes volumes de dados de desempenho, preparar aulas, corrigir avaliações e ainda oferecer acompanhamento individualizado aos alunos.

### Dores

A dificuldade de identificar precocemente quais alunos estão em risco leva a ações tardias e pouco efetivas. O acompanhamento manual de grandes turmas é trabalhoso e sujeito a erros. Falta clareza sobre os fatores específicos que influenciam o baixo desempenho, e a evasão impacta negativamente indicadores e a reputação acadêmica.

### Ganhos
Antecipar riscos permite intervenções mais precisas e em tempo hábil. Isso aumenta a taxa de aprovação, melhora o engajamento estudantil e fortalece a imagem institucional. O docente também ganha mais eficiência e tempo para atuar onde realmente pode gerar impacto.

### Aliviadores de Dores
A solução centraliza e processa dados automaticamente, emitindo alertas e destacando os fatores que mais influenciam o desempenho. Isso reduz o esforço manual, minimiza erros de interpretação e possibilita decisões pedagógicas rápidas e fundamentadas.

### Criadores de Ganhos
O sistema gera previsões dinâmicas a cada avaliação, identifica temas ou competências críticas para cada aluno e sugere intervenções personalizadas. Com isso, otimiza recursos, aumenta o impacto das ações docentes e eleva o desempenho geral das turmas.

### Produto e Serviços 
Modelo preditivo para risco de reprovação, relatórios sobre fatores críticos de desempenho, recomendações pedagógicas personalizadas, além de treinamento e documentação para uso da ferramenta.

#### Como conclusão, entende-se que gerar valor para o cliente é a chave principal para o sucesso de qualquer negócio. 
> “Negócio é gerar valor para o cliente e, assim, garantir a sustentabilidade da empresa.” — Flávio Augusto da Silva

## 4.1.5. Matriz de Riscos

&emsp;Segundo os autores Kerzner e Saladis (2017), a Matriz de Riscos atua como uma ferramenta de gestão essencial, possibilitando a identificação, a análise e a priorização de riscos em um projeto, considerando a chance de acontecerem e as possíveis consequências. A matriz é criada ao se mapear eventos negativos e seus desdobramentos, simplificando as decisões para atenuar perigos. Os autores ressaltam que a Matriz de Riscos precisa ser constantemente atualizada durante o projeto, assegurando que ela se ajuste às mudanças no cenário. 
Além disso, criar uma Matriz de Oportunidades pode enriquecer a gestão, concentrando-se em identificar eventos favoráveis que ampliem os benefícios ao projeto. Essa ferramenta examina a chance e o impacto das oportunidades, dando prioridade a ações de grande proveito com pouco esforço, como Kerzner e Saladis frisam.


<p align = 'center'>
<sup>Figura x: Matriz de riscos e oportunidades do projeto.</sup>
<img src="../assets/matriz_riscos.png">
<sub>Fonte: Material produzido pelos autores (2025)</sub>
</p>

### **Ameaças**

**Ausência de dados para o modelo** (Probabilidade 90, Impacto moderado):
A probabilidade é elevada (90) devido à forte dependência de dados fornecidos pela Universidade, cuja entrega pode ser incompleta ou atrasada, especialmente considerando a necessidade de anonimização conforme a LGPD. O impacto é classificado como Muito Alto porque a falta de dados pode paralisar o desenvolvimento do projeto, comprometendo prazos e resultados.
- **Como mitigar:** Coletar dados adicionais de fontes confiáveis e implementar um plano de anonimização interna por técnicas de mascaramento.

**Erro no entendimento do modelo proposto** (Probabilidade 90, Impacto alto):
A probabilidade de 90 reflete a complexidade de alinhar expectativas entre a equipe e os stakeholders, agravada por possíveis diferenças culturais ou técnicas na comunicação com a empresa parceira. O impacto é Muito Alto, pois um erro conceitual pode levar à invalidação do modelo preditivo, exigindo retrabalho extenso e afetando a credibilidade do projeto.

- **Como mitigar:** Realizar workshops regulares de alinhamento e documentar detalhadamente os requisitos do modelo.  

**Falta de dados para uma melhor precisão**(Probabilidade 70, Impacto muito baixo):
A probabilidade de 70 decorre da qualidade variável dos dados disponíveis, que podem conter lacunas ou inconsistências. O impacto é Alto, pois a baixa precisão do modelo pode reduzir sua eficácia e utilidade para os usuários finais.
- **Como mitigar:** Investir em ferramentas de limpeza e enriquecimento de dados, além de buscar fontes complementares confiáveis.

**Participantes do grupo estão indisponíveis** (Probabilidade 30, Impacto muito baixo):
A probabilidade de 30 está ligada à possibilidade de conflitos de agenda ou imprevistos pessoais entre os membros da equipe. O impacto é Moderado, pois pode causar atrasos pontuais, mas não comprometerá gravemente o projeto se gerenciado.
- **Como mitigar:** Estabelecer um plano de contingência com substitutos ou redistribuição de tarefas entre os membros disponíveis.  

**Baixa adesão por parte dos professores** (Probabilidade 10, Impacto baixo):
A probabilidade de 10 reflete a resistência inicial de alguns professores a adotar novas ferramentas ou métodos. O impacto é Moderado, pois pode limitar a escala do projeto, mas não o inviabiliza.
- **Como mitigar:** Realizar campanhas de conscientização e oferecer incentivos para engajar os professores.

**Falha na comunicação interna** (Probabilidade 30, Impacto moderado):
A probabilidade de 30 está associada a pequenos ruídos na comunicação, que podem ser evitados com processos claros. O impacto é Baixo, pois não deve afetar significativamente o progresso.
- **Como mitigar:** Implementar ferramentas de comunicação (ex.: Slack) e manter reuniões regulares para alinhamento.

**Atrasar alguma entrega** (Probabilidade 30, Impacto alto):
A probabilidade de 30 decorre de imprevistos gerenciáveis dentro do cronograma. O impacto é Moderado, pois atrasos pontuais podem desorganizar o fluxo, mas são recuperáveis.
- **Como mitigar:** Estabelecer prazos intermediários e monitorar o progresso semanalmente.

**Falta de alinhamento com o parceiro** (Probabilidade 30, Impacto muito alto):
A probabilidade de 30 está relacionada a possíveis divergências na execução do projeto com o parceiro. O impacto é Moderado, pois pode gerar ajustes, mas não deve comprometer o resultado final.
- **Como mitigar:** Realizar reuniões periódicas com o parceiro e documentar acordos por escrito.  

**Falta de escalabilidade do modelo** (Probabilidade 10, Impacto muito alto):
A probabilidade de 10 reflete a incerteza sobre a capacidade do modelo de suportar maior volume de dados ou usuários. O impacto é Moderado, pois pode limitar a expansão futura, mas não afeta a entrega inicial.
- **Como mitigar:** Desenvolver uma versão modular do modelo e testar sua escalabilidade em cenários simulados.  

**Requisitos de sucesso não atendidos** (Probabilidade 90, Impacto muito Alto):
A probabilidade de 90 reflete a possibilidade de que membros da equipe envolvida no projeto interpretem de forma equivocada os objetivos, escopo ou funcionamento do modelo preditivo. O impacto é muito alto, pois esse desalinhamento interno pode gerar decisões técnicas inadequadas, retrabalho, atrasos na entrega e dificuldade na comunicação com os usuários finais. Além disso, compromete a consistência do projeto e a qualidade dos resultados.
**- Como mitigar:** Realizar reuniões de alinhamento frequentes com toda a equipe, documentar claramente os objetivos e limitações do modelo, e garantir que todos os envolvidos compreendam o propósito e a aplicação prática da solução.

**Baixa precisão do Modelo Preditivo** (Probabilidade 70, Impacto muito Alto):
A probabilidade de 70 está ligada à possibilidade de o modelo não atingir a precisão esperada devido a dados insuficientes ou algoritmos inadequados. O impacto é Alto, pois afeta a confiabilidade do projeto.
- **Como mitigar:** Ajustar os algoritmos com base em validações contínuas e buscar datasets adicionais para treinamento.

**Pouco impacto na porcentagem de aprovação dos alunos** (Probabilidade 50, Impacto alto):
A probabilidade de 50 reflete a incerteza sobre a efetividade do modelo em melhorar resultados acadêmicos. O impacto é Moderado, pois pode reduzir o valor percebido do projeto.
- **Como mitigar:** Realizar testes piloto com grupos pequenos para avaliar e ajustar o impacto antes da implementação ampla.  


**Falta de dinamismo com o parceiro** (Probabilidade 10, Impacto Baixo):
A probabilidade de 10 está associada a uma colaboração menos proativa por parte do parceiro. O impacto é Baixo, pois não deve prejudicar o núcleo do projeto.
- **Como mitigar:** Estabelecer canais de comunicação claros e incentivar feedback regular do parceiro.

**Uso indevido dos dados dos alunos** (Probabilidade 70, Impacto baixo):
A probabilidade de 70 decorre do risco de manipulação ou exposição acidental dos dados sensíveis dos alunos, especialmente em um ambiente com múltiplos usuários. O impacto é Alto, pois pode gerar violações éticas e legais, comprometendo a reputação do projeto.
- **Como mitigar:** Implementar controles de acesso rígidos, criptografar os dados e realizar treinamentos sobre ética no uso de informações.

**Não dividir bem as tarefas para cada membro do grupo** (Probabilidade 50, Impacto baixo):
A probabilidade de 50 reflete a possibilidade de má organização inicial ou falta de clareza nas responsabilidades. O impacto é Moderado, pois pode causar atrasos ou sobreposição de esforços, mas é ajustável com gestão adequada.
- **Como mitigar:** Criar um plano detalhado de divisão de tarefas, com papéis definidos e reuniões semanais para revisão.


### **Oportunidades**
**Possibilidade de expansão para outras matérias** (Probabilidade 70, Impacto alto):  
A probabilidade é elevada (90) devido ao potencial de adaptação do modelo a diferentes disciplinas acadêmicas, ampliando seu escopo dentro da Universidade. O impacto é classificado como Muito Alto, pois isso pode aumentar significativamente a relevância e o uso do projeto.  
- **Como explorar:** Realizar estudos de viabilidade e estabelecer parcerias com outras áreas acadêmicas para implementação.

**Gerar insights para os professores** (Probabilidade 50, Impacto baixo):  
A probabilidade de 70 reflete a possibilidade de o modelo fornecer análises valiosas com base nos dados disponíveis. O impacto é Alto, pois esses insights podem melhorar as estratégias de ensino e engajamento dos professores.  
- **Como explorar:** Desenvolver relatórios personalizados e organizar reuniões para compartilhar os resultados com os docentes.

**Parceria com outras universidades** (Probabilidade 50, Impacto moderado):  
A probabilidade de 50 está ligada ao interesse potencial de outras instituições em colaborar, dependendo da visibilidade do projeto. O impacto é Moderado, pois pode enriquecer o escopo, mas depende de negociações bem-sucedidas.  
- **Como explorar:** Iniciar negociações com instituições parceiras para colaboração em projetos conjuntos.

**Networking com professores da Colômbia** (Probabilidade 30, Impacto moderado):  
A probabilidade de 30 decorre da oportunidade de conexões internacionais, que pode ser limitada por barreiras linguísticas ou logísticas. O impacto é Moderado, pois pode fortalecer laços acadêmicos, mas não é central ao projeto.  
- **Como explorar:** Organizar reuniões virtuais para fortalecer conexões internacionais com professores colombianos.

**Aprendizagem de novos stacks** (Probabilidade 90, Impacto alto):  
A probabilidade de 10 reflete a chance de a equipe aprender novas tecnologias durante o desenvolvimento, dependendo do escopo técnico. O impacto é Baixo, pois é um benefício secundário, mas pode agregar valor a longo prazo.  
- **Como explorar:** Investir em treinamentos para a equipe em tecnologias emergentes relevantes ao projeto.

**Melhorar o desempenho acadêmico dos alunos** (Probabilidade 90, Impacto muito alto):  
A probabilidade de 70 está associada à possibilidade de o modelo identificar padrões que otimizem o aprendizado. O impacto é Alto, pois pode elevar os resultados educacionais e a reputação do projeto.  
- **Como explorar:** Integrar os resultados do modelo em planos de ensino personalizados para os alunos.

## 4.1.6. Personas

&emsp; Segundo Page Laubheimer, especialista sênior em Experiência do Usuário no Nielsen Norman Group, personas são representações fictícias, porém fundamentadas em características reais e identificáveis do público-alvo de um produto ou serviço. No contexto deste projeto, as personas foram criadas para representar os principais perfis de usuários que interagem com o modelo preditivo, considerando aspectos como nome, idade, moradia, educação, formação, status, hobby, personalidade, uma frase marcante, biografia, necessidades e expectativas, motivações e pontos de dor ou frustrações.

&emsp; A definição detalhada dessas personas permite compreender de forma mais precisa os desafios enfrentados pelos estudantes e docentes, suas expectativas em relação ao uso do modelo, bem como suas motivações para buscar melhores resultados acadêmicos. Por meio dessa abordagem, é possível identificar as principais dores, como dificuldades de aprendizagem, falta de suporte personalizado e ansiedade em relação ao desempenho, além de mapear os desejos e necessidades que orientam o desenvolvimento de soluções mais eficazes e alinhadas à realidade dos usuários.

&emsp; A equipe optou pela criação de proto personas, baseando-se em conhecimento prévio sobre o ambiente acadêmico da Universidade EAFIT e nas características comuns de estudantes universitários e docentes. Essa estratégia, conforme destacado por Laubheimer, contribui para o desenvolvimento de produtos e serviços mais assertivos, pois direciona o foco para as reais necessidades do público e permite a construção de soluções que fazem sentido para o usuário final.

<center> <sub> Figura X - Persona 1</sub> </center> <br>
<img src="../assets/personas/Marco_Allencar.png">
<center> <sub> Fonte: Material produzido pelos autores (2025)</sub> </center> 
<br>

&emsp; A primeira persona contém as seguintes informações:

- Perfil: possui nome, gênero, idade, cidade de moradia e posição ou cargo desempenhado na empresa em que trabalha.

  - Nome: Marco Allencar;
  - Gênero: Masculino;
  - Idade: 37 anos;
  - Cidade: Medellín – Colômbia;
  - Posição: Professor da EAFIT;

- Biografia: conta a origem e características pessoais e culturais da persona.

  - Marco é pai de duas meninas e apaixonado por tecnologia. Acredita no esforço intelectual e valoriza a busca por uma melhor qualidade de vida para sua família. Naturalmente curioso e dedicado, possui uma intimidade com tecnologia acima da média. Além disso, é católico e tem como hobby andar a cavalo. É formado em Sistemas de Informação, possui doutorado completo e gosta de acompanhar o desenvolvimento de novas tecnologias, acreditando que cada um pode contribuir para um mundo melhor.

- Frustrações: dores que o público-alvo carrega diariamente e que se relacionam com a proposta de valor do produto desenvolvido pela equipe.

  - Dificuldade de engajar alunos de humanas com pouca afinidade em lógica e programação;
  - Alta taxa de reprovação entre os estudantes dessas áreas;
  - Falta de ferramentas eficazes para identificar alunos em risco a tempo;
  - Frustração por não conseguir oferecer suporte direcionado para melhorar o desempenho desses estudantes.

- Motivações: aspectos da personalidade e valores que são importantes para a persona e que podem ser identificados pela semelhança de valores das empresas parceiras.

  - Dedicação à família, especialmente às filhas, que são sua principal motivação;
  - Paixão pela disseminação do conhecimento;
  - Interesse no desenvolvimento e aplicação de novas tecnologias;
  - Visão de que, se cada pessoa fizer sua parte, o mundo será um lugar melhor.

- Interesses: gostos e preferências expostos pelo público-alvo e que se relacionam com a solução proposta.

  - Pensamento computacional;
  - Desenvolvimento de tecnologias aplicadas à educação;
  - Melhoria da qualidade de ensino para alunos com baixa afinidade em exatas;
  - Cavalos e equitação.

<center> <sub> Figura X - Persona 2</sub> </center> <br>
<img src="../assets/personas/Juan_Pinga.png">
<center> <sub> Fonte: Material produzido pelos autores (2025)</sub> </center> 
<br>

&emsp; A segunda persona contém as seguintes informações:

- Perfil: possui nome, gênero, idade, cidade de moradia e posição ou cargo desempenhado na empresa em que trabalha.

  - Nome: Juan Pinga;
  - Gênero: Masculino;
  - Idade: 62 anos;
  - Cidade: Medellín – Colômbia;
  - Posição: Professor da EAFIT;

- Biografia: conta a origem e características pessoais e culturais da persona.

  - Juan é apaixonado por ensinar e mostrar como a matemática pode explicar — e até questionar — o mundo ao nosso redor. Tem reservas quanto a modelos preditivos, pois acredita que nem tudo pode ser previsto por números. Gosta de ver seus alunos aprendendo por si mesmos e desafiando respostas prontas. No tempo livre, gosta de ir ao cassino para clarear a mente e lembrar que a vida, ao contrário das equações, guarda sempre surpresas. É formado em Matemática Aplicada, possui doutorado completo e é divorciado.

- Frustrações: dores que o público-alvo carrega diariamente e que se relacionam com a proposta de valor do produto desenvolvido pela equipe.

  - Dificuldade com ferramentas digitais;
  - Falta de confiança em inteligências artificiais;
  - Rotina sobrecarregada, que dificulta acompanhar individualmente cada estudante;
  - Falta de tempo para aprender novas tecnologias;
  - Sensação de que soluções tecnológicas não se adaptam ao contexto natural da prática pedagógica;
  - Preocupação com a perda de autonomia dos alunos.

- Motivações: aspectos da personalidade e valores que são importantes para a persona e que podem ser identificados pela semelhança de valores das empresas parceiras.

  - Desejo de desenvolver autonomia intelectual e senso crítico nos alunos;
  - Crença de que ensinar matemática também é ensinar a questionar e refletir;
  - Paixão por formar mentes curiosas e responsáveis;
  - Interesse em aplicar o conhecimento para melhorar a vida das pessoas.

- Interesses: gostos e preferências expostos pelo público-alvo e que se relacionam com a solução proposta.
  - Ensino de matemática;
  - Formação de senso crítico;
  - Questionamento de modelos preditivos;
  - Cassinos e jogos de azar.

<center> <sub> Figura X - Persona 3</sub> </center> <br>
<img src="../assets/personas/Catarina_Martinez.png">
<center> <sub> Fonte: Material produzido pelos autores (2025)</sub> </center>

- A terceira persona contém as seguintes informações:

- Perfil: possui nome, gênero, idade, cidade de moradia e posição ou cargo desempenhado na empresa em que trabalha.

  - Nome: Catarina Martínez;
  - Gênero: Feminino;
  - Idade: 54 anos;
  - Cidade: Medellín – Colômbia;
  - Posição: Coordenadora;

- Biografia: conta a origem e características pessoais e culturais da persona.

  - Catarina Martínez tem 54 anos, mora em Medellín, é casada e formada em Pedagogia. Valoriza profundamente a família e aproveita ao máximo os momentos ao lado da mãe, especialmente tomando café juntas. Para ela, esses instantes simples representam conexão e gratidão, reforçando o apreço pelo presente e pelo aprendizado contínuo que a vida proporciona.

- Frustrações: dores que o público-alvo carrega diariamente e que se relacionam com a proposta de valor do produto desenvolvido pela equipe.

  - Dificuldade em antecipar com precisão o desempenho dos estudantes;
  - Percepção tardia de que um aluno está em risco, quando já é difícil reverter a situação;
  - Falta de dados claros para entender os fatores que afetam o desempenho;
  - Ausência de ferramentas que permitam agir a tempo para prevenir reprovação e evasão escolar.

- Motivações: aspectos da personalidade e valores que são importantes para a persona e que podem ser identificados pela semelhança de valores das empresas parceiras.

  - Contribuir para o desenvolvimento e sucesso dos estudantes;
  - Ajudar cada aluno a superar obstáculos e atingir suas metas educacionais;
  - Valorizar o aprendizado contínuo e o crescimento pessoal;
  - Buscar constante melhoria como profissional e como pessoa.

- Interesses: gostos e preferências expostos pelo público-alvo e que se relacionam com a solução proposta.
  - Educação e pedagogia;
  - Estratégias para prevenção da evasão escolar;
  - Café e momentos de convivência familiar;
  - Aprendizado ao longo da vida.

&emsp; Dessa forma, as personas do Marco, Juan e Catarina devem servir como guias estratégicos para a equipe de desenvolvimento. Com base nesses perfis, o time poderá alinhar o modelo preditivo às necessidades reais dos educadores e coordenadores, considerando suas expectativas, frustrações e motivações. Assim, será possível criar uma solução que não apenas atenda aos requisitos técnicos, mas que também apoie de forma efetiva o trabalho pedagógico, contribuindo para melhorar o desempenho dos estudantes e reduzir a evasão escolar, enquanto respeita os valores e interesses de cada perfil representado.

## 4.1.7. Jornadas do Usuário

&emsp; Segundo Norman (2013), compreender a experiência do usuário é essencial para o desenvolvimento de sistemas que realmente atendam às suas necessidades, indo além da funcionalidade técnica e priorizando a usabilidade e a satisfação durante a interação. Essa abordagem torna-se ainda mais relevante quando aplicada ao contexto educacional, em que ferramentas tecnológicas precisam ser claras e acessíveis para diferentes perfis, desde profissionais com domínio técnico até gestores pedagógicos.  

&emsp; Com base nessa perspectiva, o mapeamento da jornada do usuário permite identificar atividades, necessidades, emoções e oportunidades em cada fase do processo, criando condições para aprimorar continuamente a solução. A seguir, são apresentados dois mapas de jornada que ilustram perfis distintos, mas complementares: Marco Allencar, professor universitário que utiliza o modelo preditivo para acompanhar o desempenho dos alunos, e Catarina Martínez, coordenadora pedagógica que emprega os resultados para embasar decisões institucionais de longo prazo.  


## Jornada do Usuário 1 — Marco Allencar (Professor)

<center> <sub> Figura X - Mapa de Jornada do Usuário - Marco Allencar</sub> </center> <br>
<img src="../assets/mapas-da-jornada/MAPA-JORNADA-DO-USUARIO-Marco.png">
<center> <sub> Fonte: Material produzido pelos autores (2025)</sub> </center>

#### Expectativas:  
&emsp; Marco espera que o uso do modelo preditivo permita identificar antecipadamente os alunos com maior risco de reprovação, principalmente aqueles do curso de humanas que apresentam dificuldade em lógica e programação. Ele deseja que a análise dos dados seja rápida, intuitiva e confiável, oferecendo informações claras que não exijam conhecimentos técnicos avançados de ciência de dados.  

### Fase 1: Importação dos dados
- Atividades: Acessa o sistema do modelo preditivo; realiza upload da base de dados com informações dos alunos; organiza os dados conforme o formato exigido pelo modelo.  
- Necessidades: Garantir que os dados estejam completos e confiáveis; manter a integridade das informações importadas; saber utilizar corretamente a plataforma de importação.  
- Emoções: Ansiedade por não saber se está importando os dados corretamente; medo de perder dados importantes dos alunos.  
- Oportunidades: Disponibilizar mensagens de confirmação da integridade após o upload; oferecer um guia prático de importação.  

### Fase 2: Visualização e análise dos dados
- Atividades: Inicia a análise dos gráficos gerados pelo modelo; identifica padrões de desempenho dos alunos; avalia hipóteses sobre fatores de reprovação.  
- Necessidades: Obter gráficos claros e relatórios intuitivos; interpretar os resultados sem precisar de conhecimentos técnicos avançados; identificar rapidamente alunos em risco.  
- Emoções: Concentração e atenção ao observar os dados; satisfação ao encontrar informações úteis.  
- Oportunidades: Fornecer guias de interpretação dos relatórios; garantir dados apresentados de forma simples e objetiva.  

### Fase 3: Conclusão sobre os dados
- Atividades: Valida ou refuta hipóteses levantadas; identifica alunos em risco de reprovação; documenta resultados em relatórios para a equipe pedagógica.  
- Necessidades: Receber feedback rápido da equipe pedagógica; compartilhar resultados de forma clara; criar estratégias direcionadas para alunos em maior dificuldade.  
- Emoções: Contentamento por usar o modelo para antecipar problemas; felicidade ao ver que pode ajudar a reduzir a taxa de reprovação.  
- Oportunidades: Oferecer templates padronizados de relatórios; integrar os resultados com o sistema acadêmico da universidade.  

## Jornada do Usuário 2 — Catarina Martínez (Coordenadora)

<center> <sub> Figura X - Mapa de Jornada do Usuário - Catarina Martínez</sub> </center> <br>
<img src="../assets/mapas-da-jornada/MAPA-JORNADA-DO-USUARIO-Catarina.png">
<center> <sub> Fonte: Material produzido pelos autores (2025)</sub> </center>

#### Expectativas:  
&emsp; Catarina espera que o modelo preditivo ajude a prever o desempenho dos estudantes a longo prazo, permitindo identificar com antecedência quem tem maiores chances de reprovar e quais fatores estão influenciando nisso. Ela deseja que a ferramenta seja simples, intuitiva e confiável, de modo que possa utilizar sem grandes barreiras técnicas, obtendo insights claros para embasar decisões pedagógicas.  

### Fase 1: Importação dos dados
- Atividades: Acessa a plataforma do modelo; realiza upload da base de dados com notas e frequência dos alunos; confere se os dados foram carregados corretamente.  
- Necessidades: Garantir que os dados estejam completos e atualizados; ter segurança de que não houve perda ou alteração de informações; saber usar a ferramenta sem depender de suporte constante.  
- Emoções: Ansiedade ao lidar com tecnologia; medo de comprometer a integridade dos dados.  
- Oportunidades: Incluir instruções simples e visuais para importação; oferecer feedback imediato confirmando a integridade.  

### Fase 2: Visualização e análise dos dados
- Atividades: Observa gráficos e relatórios sobre desempenho e risco; analisa fatores relacionados ao baixo rendimento; cruza hipóteses com histórico pedagógico.  
- Necessidades: Receber relatórios gráficos dos dados; obter relatórios que mostrem fatores de risco de forma intuitiva; interpretar sem depender de especialistas técnicos.  
- Emoções: Foco e atenção ao analisar os dados; satisfação ao compreender informações facilmente.  
- Oportunidades: Relatórios automáticos que destaquem fatores de risco; guias explicativos rápidos para interpretação pedagógica.  

### Fase 3: Conclusão sobre os dados
- Atividades: Identifica alunos em risco; valida os achados junto à equipe pedagógica e professores; documenta conclusões em relatórios.  
- Necessidades: Compartilhar resultados de forma simples; receber feedback rápido da equipe; transformar dados em planos de ação para reduzir evasão e reprovação.  
- Emoções: Tranquilidade ao antecipar riscos; realização ao tomar decisões assertivas para os alunos.  
- Oportunidades: Disponibilizar templates pedagógicos de relatórios; integrar o modelo preditivo com o sistema escolar da instituição.  

### Conclusão
&emsp; A análise conjunta das jornadas de Marco e Catarina demonstra como diferentes papéis acadêmicos interagem com o mesmo modelo preditivo em níveis distintos. Enquanto o professor busca apoio imediato para identificar alunos em risco e intervir de forma direcionada, a coordenadora procura consolidar dados em estratégias pedagógicas de longo prazo. Essa complementaridade reforça a importância de adotar ferramentas preditivas orientadas pela perspectiva do Design Centrado no Usuário (Norman, 2013), garantindo soluções que sejam ao mesmo tempo tecnicamente robustas e pedagogicamente acessíveis.  

## 4.1.8 Política de Privacidade

&emsp; Esta política de privacidade informa como o projeto, desenvolvido pelo grupo Giusepes , trata os dados pessoais coletados durante o uso da solução. Está em conformidade com a Lei nº 13.709/2018 – LGPD.

#### 4.1.8.1 Dados Coletados: 

1. Dados de Identificação (Tipo de documento, grupo, horário)

Finalidade: Verificação de vínculo acadêmico e gestão de turmas.
Base Legal: Execução de contrato/acordo educacional.

2. Dados Acadêmicos (Nome do programa acadêmico, notas parciais e de projetos)

Finalidade: Análise de desempenho por área de estudo e desenvolvimento do modelo preditivo de risco de reprovação.
Base Legal: Interesse legítimo da instituição.

3. Dados de Desempenho (Quizzes, Quiz 1-8, aprovação, nota oficial)

Finalidade: Predição de reprovação e personalização de estratégias pedagógicas.
Base Legal: Interesse legítimo da instituição.

4. Dados Sensíveis (Gênero)

Finalidade: Estatísticas acadêmicas sobre equidade de gênero (apenas com consentimento).
Base Legal: Consentimento explícito.

5. Metadados (Melhora de notas, evolução de desempenho)

Finalidade: Geração de indicadores anonimizados para pesquisa pedagógica.
Base Legal: Dados não pessoais (isentos de regulamentação pela LGPD).

#### 4.1.8.2 Dados coletados automaticamente: 

1. Logs Temporais (Datas e tempos dos quizzes 1-7)

Finalidade: Identificação de padrões de tempo de resposta e otimização de avaliações.
Base Legal: Interesse legítimo para pesquisa.

2. Identificação Digital (Endereço IP)

Finalidade: Prevenção de fraudes em avaliações online.
Base Legal: Proteção contra ilícitos

<b> Finalidade do Tratamento: </b> <br>
Desenvolver um modelo preditivo capaz de identificar, de forma antecipada, estudantes com maior risco de reprovação na disciplina, utilizando dados acadêmicos, de desempenho e comportamentais. O objetivo é permitir que docentes e gestores possam tomar decisões informadas e implementar intervenções pedagógicas personalizadas, como acompanhamento individual, reforço de conteúdos, adaptação de estratégias de ensino e oferta de suporte adicional. Dessa forma, busca-se promover a melhoria do desempenho acadêmico, reduzir a taxa de reprovação e contribuir para o sucesso dos estudantes ao longo do curso.

#### 4.1.8.3 Armazenamento e Retenção <br>
Local: Servidores em nuvem <br>
Prazo: 24 meses após o término do período letivo

#### 4.1.8.4 Compartilhamento de Dados <br>
O compartilhamento dos dados coletados é realizado de forma restrita e controlada, visando exclusivamente o desenvolvimento, análise e aprimoramento do modelo preditivo. Os dados são acessíveis apenas aos docentes da disciplina e aos membros do grupo Giusepes, que atuam diretamente no projeto. Qualquer compartilhamento externo, seja com outros departamentos da instituição ou parceiros de pesquisa, será previamente autorizado pelo titular dos dados e seguirá rigorosamente as diretrizes da Lei Geral de Proteção de Dados.

#### 4.1.8.5  Segurança dos Dados <br>
O grupo Giusepes, responsável pelo desenvolvimento do projeto `[NOME DO PROJETO]`, adota um conjunto robusto de medidas para garantir a segurança dos dados pessoais tratados. Entre essas medidas estão a criptografia das informações, anonimização dos dados sensíveis, controle restrito de acesso, realização periódica de backups e capacitação contínua da equipe envolvida. Todas as ações seguem as melhores práticas de segurança da informação e estão em conformidade com a Lei Geral de Proteção de Dados (LGPD), assegurando que o tratamento e o armazenamento dos dados sejam realizados de forma ética.

Direitos dos Titulares: Acesso, correção, exclusão, revogação de consentimento <br>


#### 4.1.8.6  Encarregado de Dados (DPO) <br>
Paola Vallejo, Liliana González <br>


## 4.2. Compreensão dos Dados

### 4.2.1. Exploração de dados


Ao analisar dados, o primeiro passo é entender que tipo de informação temos. Sem isso, as conclusões podem sair erradas.
Os dados numéricos são aqueles que podemos medir ou contar, como idade ou renda. Eles podem ser numéricos (valores em uma escala) ou discretos (números inteiros). Já os dados categóricos são qualitativos, usados para classificar informações, como cores ou níveis de satisfação.Como destaca Pereira (2021), diferenciar esses dois tipos de variáveis é essencial para escolher as análises corretas e evitar erros.

A seguir estão as tabelas que fazem parte da avaliação dos dados enviados pela EAFIT, separamos as colunas em numéricas e categóricas, diferenciando o primeiro do segundo semestre:


#### Tabela das colunas numéricas do primeiro semestre :


| Coluna | Total | Média | Desvio padrão | Min | 25% | 50% | 75% | Max |
|--------|-------|-------|---------------|-----|-----|-----|-----|-----|
| Grupo | 774 | 18.08 | 10.39 | 1 | 9.0 | 18.0 | 27.0 | 35 |
| Parcial_1 | 774 | 3.94 | 1.33 | 0.0 | 3.25 | 4.5 | 5.0 | 5.5 |
| Parcial_2 | 774 | 4.10 | 1.43 | 0.0 | 3.8 | 4.905 | 5.0 | 5.5 |
| Proyecto_Parte1 | 774 | 4.26 | 1.27 | 0.0 | 4.0 | 4.9 | 5.0 | 5.0 |
| Proyecto_Parte2 | 774 | 4.27 | 1.36 | 0.0 | 4.0 | 5.0 | 5.0 | 5.0 |
| Talleres | 774 | 4.01 | 1.25 | 0.0 | 3.41 | 4.4 | 5.0 | 5.0 |
| Quices | 774 | 4.17 | 0.92 | 0.0 | 3.78 | 4.4 | 4.875 | 5.0 |
| Quiz1 | 774 | 4.27 | 1.22 | 0.0 | 3.75 | 5.0 | 5.0 | 5.0 |
| Quiz2 | 774 | 3.88 | 1.37 | 0.0 | 3.44 | 4.38 | 5.0 | 5.0 |
| Quiz3 | 774 | 4.03 | 1.41 | 0.0 | 3.75 | 5.0 | 5.0 | 5.0 |
| Quiz4 | 774 | 3.65 | 1.53 | 0.0 | 2.5 | 3.75 | 5.0 | 5.0 |
| Quiz5 | 774 | 4.18 | 1.65 | 0.0 | 4.14 | 5.0 | 5.0 | 5.0 |
| TiempoQ5 | 774 | 214.77 | 164.33 | 31 | 98.25 | 162.0 | 261.75 | 600 |
| Quiz6 | 774 | 3.85 | 1.57 | 0.0 | 3.4725 | 5.0 | 5.0 | 5.0 |
| Quiz7 | 774 | 3.91 | 1.76 | 0.0 | 3.75 | 5.0 | 5.0 | 5.0 |
| Quiz8 | 774 | 4.19 | 1.85 | 0 | 5.0 | 5.0 | 5.0 | 5 |
| Calificación_Oficial | 774 | 4.12 | 0.95 | 0.0 | 3.8 | 4.4 | 4.8 | 5.0 |

A tabela das colunas numéricas do primeiro semestre apresenta uma análise descritiva dos dados quantitativos. Para cada coluna, temos o total de valores não nulos, a média que representa a tendência central, o desvio padrão que mede a variação dos dados, além dos valores mínimo e máximo observados. Também são mostrados os quartis (25%, 50% e 75%), que ajudam a entender como os valores estão distribuídos ao longo do conjunto de dados. Essa análise facilita a identificação de padrões, valores extremos e a consistência dos dados.

#### Tabela das colunas categóricas do primeiro semestre:


| Coluna                  | Contagem de valores únicos | Moda | Frequência da Moda |
|-------------------------|---------------------------|------|--------------------|
| Horario                  | 20                        | Viernes de 06:00PM a 09:00PM | 69                 |
| Tipo_Documento           | 4                         | CC   | 423                |
| Edad                     | 2                         | Mayor | 426                |
| Genero                   | 2                         | femenino | 407                |
| Nombre_Programa_Academico | 17                        | ADMINISTRACIÓN DE NEGOCIOS | 152                |
| STEM                     | 2                         | NO   | 644                |

A tabela das colunas categóricas do primeiro semestre resume as informações qualitativas do conjunto de dados. Para cada coluna, é exibida a quantidade de categorias únicas, a moda (categoria mais frequente) e a frequência com que ela ocorre. Esses dados permitem compreender a diversidade de valores em cada categoria e identificar padrões predominantes, como horários mais comuns, programas acadêmicos mais frequentes ou a distribuição por gênero.


#### Tabela das colunas numéricas do segundo semestre :


| Coluna                | Total | Média  | Desvio padrão   | Min | 25% | 50% | 75% | Max |
|-----------------------|-------|-------|-------|-----|-----|-----|-----|-----|
| Grupo                 | 623   | 49.0  | 7.81  | 36  | 42  | 49  | 56  | 62  |
| Parcial_1             | 423   | 4.69  | 1.06  | 0   | 5   | 5   | 5   | 5   |
| Parcial_2             | 430   | 4.40  | 1.50  | 0   | 5   | 5   | 5   | 5   |
| Proyecto_Parte1       | 490   | 4.56  | 1.29  | 0   | 5   | 5   | 5   | 5   |
| Proyecto_Parte2       | 550   | 4.43  | 1.46  | 0   | 5   | 5   | 5   | 5   |
| Talleres              | 320   | 4.58  | 1.17  | 0   | 5   | 5   | 5   | 5   |
| Quices                | 157   | 4.49  | 1.13  | 0   | 5   | 5   | 5   | 5   |
| Quiz1                 | 460   | 4.40  | 1.62  | 0   | 5   | 5   | 5   | 5   |
| Quiz2                 | 281   | 4.16  | 1.86  | 0   | 5   | 5   | 5   | 5   |
| Quiz3                 | 431   | 4.44  | 1.57  | 0   | 5   | 5   | 5   | 5   |
| Quiz4                 | 324   | 4.27  | 1.76  | 0   | 5   | 5   | 5   | 5   |
| Quiz5                 | 560   | 4.19  | 1.83  | 0   | 5   | 5   | 5   | 5   |
| TiempoQ5              | 470   | 5.00  | 0.00  | 5   | 5   | 5   | 5   | 5   |
| Quiz6                 | 475   | 4.12  | 1.84  | 0   | 5   | 5   | 5   | 5   |
| Quiz7                 | 477   | 3.91  | 1.98  | 0   | 4   | 5   | 5   | 5   |
| Quiz8                 | 623   | 4.07  | 1.94  | 0   | 5   | 5   | 5   | 5   |
| Calificación_Oficial   | 134   | 4.61  | 0.93  | 0   | 5   | 5   | 5   | 5   |

A tabela acima apresenta a estatística descritiva de todas as colunas com valores numéricos, incluindo o total de valores não nulos em cada coluna, a média aritmética, o desvio padrão, que indica a variação dos dados em torno da média, além dos valores mínimos e máximos observados. Também são apresentados os quartis (25%, 50% e 75%), que dividem os dados em quatro partes: o primeiro quartil (25%) indica o valor abaixo do qual está um quarto dos dados, o segundo quartil (50%) representa a mediana, onde metade dos valores é menor e metade é maior, e o terceiro quartil (75%) mostra o valor abaixo do qual estão três quartos dos dados. Essa análise permite compreender a distribuição, a tendência central e a dispersão dos dados numéricos.



#### Tabela das colunas categóricas do segundo semestre:

| Coluna                  | Contagem de valores únicos | Moda                                      | Frequência da Moda |
|-------------------------|----------------------------|-------------------------------------------|--------------------|
| Horario                 | 4                          | Miércoles de 12:00PM a 03:00PM              | 25                 |
| Tipo_Documento          | 2                          | CE                                        | 49                 |
| Idade                   | 2                          | Mayor                                     | 71                 |
| Gênero                  | 2                          | feminino                                  | 42                 |
| Nome_Programa_Academico  | 17                         | ADMINISTRACIÓN DE NEGOCIOS                | 16                 |
| STEM                    | 2                          | NÃO                                       | 40                 |
| Aprobo                  | 2                          | Reprobó                                   | 39                 |

Com base na análise das colunas categóricas presentes na tabela acima, é possível traçar um perfil técnico da turma. O grupo é composto por um número ligeiramente maior de mulheres e de alunos mais velhos. A maioria dos estudantes não está matriculada em cursos da área STEM. O curso de Administração de Negócios se destaca como o mais comum entre os alunos, e a maioria frequenta as aulas nas quartas-feiras, das 12h às 15h. Por fim, a coluna `Aprobo` mostra uma divisão quase igual entre alunos aprovados e reprovados, indicando um alto nível de dificuldade ou desafios na disciplina.

### 4.2.1.1

#### Matriz de Correlação Completa e Calificación Oficial:

![grafico](/assets/grafico1.png)

Matriz de Correlação Completa (superior esquerdo): mostra que todas as variáveis apresentam correlações positivas entre si, com destaque para Projetos, Talleres e Quices, que têm fortes relações com a Calificación Oficial (0.74–0.82).
Correlação com Calificación Oficial (superior direito): confirma esse padrão, onde os maiores impactos vêm dos Projetos (0.80 e 0.74), Quices (0.82) e Talleres (0.77), enquanto as provas parciais têm correlação um pouco menor (~0.68–0.75).
Correlação: Parciais + Projetos (inferior esquerdo): evidencia correlações consistentes entre provas e projetos, especialmente entre as duas partes do projeto (0.75).
Distribuição das Correlações (inferior direito): mostra a frequência dos valores de correlação, com média geral em 0.577, indicando relações geralmente moderadas a fortes entre as variáveis.

### 4.2.1.2

#### Parciais e quizzes e correlações:

![grafico2](/assets/grafico2.png)

À esquerda, temos uma matriz de correlação entre notas de provas parciais e quizzes, mostrando relações positivas moderadas, especialmente entre as duas provas (0.51) e entre provas e quizzes (correlações entre ~0.23 e 0.37). À direita, o gráfico de barras destaca essas correlações, comparando cada quiz com as duas provas, onde se observa consistência, mas sem correlações muito altas.

### 4.2.1.3

#### Correlação completa:

![grafico3](/assets/grafico3.png)


À esquerda está apresentada a matriz de correlação completa evidencia correlações moderadas e consistentes entre quizzes (0.49 a 0.69), enquanto as relações com o tempo de realização (Tiempo) são mais fracas (<0.38). À direita, o heatmap reforça que a associação entre desempenho no quiz e tempo gasto é baixa, sugerindo que maior tempo não implica necessariamente em melhor nota.

A análise integrada dos dados acadêmicos, contemplando notas, horários, informações demográficas e características gerais dos estudantes, é fundamental para obter uma visão completa do contexto educacional. Ao relacionar desempenho acadêmico, perfil dos alunos e padrões de participação, é possível identificar tendências, oportunidades de melhoria e fatores que influenciam o aprendizado. Esse entendimento mais amplo pode servir de base para o desenvolvimento de estratégias institucionais, projetos de pesquisa e soluções tecnológicas que apoiem a tomada de decisão e contribuam para uma experiência acadêmica mais eficiente e personalizada.

### 4.2.2. Pré-processamento dos dados
```
Apresentar quais foram as ações realizadas de limpeza (tratamento de missing values e remoção de outliers) e transformação (normalização e codificação) das colunas. Se houverem outliers, cite quais são e qual(is) correção(ões) será(ão) aplicada(s).

Remova este bloco ao final
```
"Considerando que dados do mundo real podem conter muitos ruídos, estarem
incompletos ou inconsistentes ou, ainda, terem que ser customizados às aplicações
computacionais que os irão usar, o emprego de técnicas de pré-processamento de dados antes do efetivo uso desses dados por sistemas pode contribuir para uma melhoria na
qualidade dos próprios dados, bem como dos resultados produzidos pelos sistemas que
os usam". - Dissertação de Mestrado de Eduardo Machado Real. 

Essa citação evidencia a necessidade da realização de um pré-processamento de dados pra lidar com dados reais em projetos tecnológicos, considerando ruidos no processo de construção e fornecimento dos dados advindos de stakeholders. Diante disso, realizamos as seguintes ações: 

- Tratamento de valores ausentes
- Normalização dos dados numéricos 
- Codificação para análises e manipulações dos dados 
- Outliers (Valores destoantes)

### 4.2.2.1 Missing Values
O primeiro passo do pré-processamento de dados é o tratamento dos valores ausentes, uma vez que isso afeta diretamente a eficiência dos modelos preditivos, considerando que dados não estruturados podem acabar resultando em predições enviesadas e pouco coesas. 

Diante dessa premissa, os valores faltantes das colunas podem ser encontrados em: 

Obs: Devido a algumas inconsistências de dados, consideramos alguns valores como se estivessem faltando, caso contrário o modelo seria severamente prejudicado, como 5.25 um valor que excede a nota máxima de uma parcial.  

| Parcial_1 | Parcial_2 | Proyecto_Parte1 | Proyecto_Parte2 | Talleres | Quices | Fecha_Quiz1 | Quiz1 | TiempoQ1 | Fecha_Quiz2 | Quiz2 | TiempoQ2 | Fecha_Quiz3 | Quiz3 | TiempoQ3 | Fecha_Quiz4 | Quiz4 | TiempoQ4 | Fecha_Quiz5 | Quiz5 | TiempoQ5 | Fecha_Quiz6 | Quiz6 | TiempoQ6 | Fecha_Quiz7 | Quiz7 | TiempoQ7 | Fecha_Quiz8 | Quiz8 | TiempoQ8 |
|-----------|-----------|-----------------|-----------------|----------|--------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|-------------|-------|----------|
| 0.0       | 0.0       | 0.0             | 0.0             | 0.0      | 0.0    | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      | #N/A        | 0.0   | 301      |
| 5.25      | 5.10      |                 |                 |          |        | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      | #N/A        | 0.0   | 600      |
| 5.5       | 5.25      |                 |                 |          |        | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          |
|           | 5.40      |                 |                 |          |        | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          |
|           | 5.5       |                 |                 |          |        | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          | #N/A        | 0.0   |          |

#### Codificação
Aqui, buscamos também atualizar os valores faltantes em colunas textuais (#N/A) para "Ausentes" através do seguinte código: 
```Python
# Encontrar Missing Values
missing = df.isnull().sum().reset_index()
missing.columns = ["Coluna", "MissingValues"]

missing_sorted = missing.sort_values(by="MissingValues", ascending=False)
print(missing_sorted)

# Atualizar DataSet
colu = ["Fecha_Quiz1", "Fecha_Quiz2", "Fecha_Quiz3", "Fecha_Quiz4", "Fecha_Quiz5", "Fecha_Quiz6", "Fecha_Quiz7"]
for c in colu:
    df.loc[df[c].isna(), c] = "Ausente"
```
#### Conclusão de Missing Values
A análise do conjunto de dados identificou a presença de valores faltantes e incoerentes em diversas colunas, especialmente nas variáveis relacionadas Fechamento dos quizes. Esses erros impactam na confiança modelo preditivo, comprometendo a acurácia das previsões e dificultando comparações consistentes entre registros.


### 4.2.2.2 Outliers

### 4.2.2.2 Tratamento de Outliers

&emsp; O grupo optou por trabalhar com duas instâncias em relação aos outliers presentes nas colunas numéricas:

- Fazer todo o pré-processamento de dados considerando os outliers
- Fazer, também, todo o pré-processamento de dados desconsiderando os outliers

> **Motivação:**  
> Os dados fornecidos pelo parceiro são relativamente restritos, tanto em volumetria quanto em diversidade, tendo em vista a sensibilidade envolvida nos processos legais estabelecidos pela LGPD (uma lei que *resguarda princípios fundamentais, como o direito à liberdade e à privacidade, ..., e controles para segurança das informações*).  
> Nesse contexto, visando uma alta performance do modelo preditivo, os desenvolvedores julgaram importante armazenar ambas possibilidades para validar futuramente com as diferentes peculiaridades dos sistemas a serem construídos.

#### Identificação de Outliers

&emsp; Durante o processo de pré-processamento implementado, foram identificados outliers nas seguintes colunas numéricas do dataset:

**Principais variáveis com outliers detectados:**

- **Notas das Provas:** Parcial_1, Parcial_2
- **Projetos:** Proyecto_Parte1, Proyecto_Parte2
- **Atividades:** Talleres, Quices
- **Quizzes:** Quiz1 a Quiz8 e CalcNotaQuiz
- **Tempos de Realização:** TiempoQ1 a TiempoQ7 (após conversão para segundos)
- **Nota Final:** Calificación_Oficial

#### Pipeline de Pré-processamento Aplicado

&emsp; O tratamento dos dados seguiu o pipeline estabelecido na função `iniciar()`, que incluiu:

1. **Estruturação inicial:** Remoção de colunas desnecessárias
2. **Padronização numérica:** Conversão de vírgulas para pontos decimais e transformação de tempos em segundos
3. **Codificação categórica:** Transformação de nomes de programas acadêmicos em valores numéricos
4. **Padronização temporal:** Conversão de horários em códigos (0-manhã, 1-tarde, 2-noite)
5. **Conversão booleana:** Transformação de variáveis categóricas em valores binários (0 ou 1)
6. **Tratamento de datas:** Conversão para formato datetime com preenchimento de valores ausentes
7. **Normalização de tempos:** Ajuste dos tempos de quiz usando a fórmula `600 - tempo_original`

#### Metodologia de Detecção de Outliers

```python
def remover_outliers(df):
    # Colunas numéricas para análise de outliers
    colunas_numericas = [
        "TiempoQ1", "Parcial_2", "Proyecto_Parte1", "Proyecto_Parte2", "Talleres", "Quices",
        "Quiz1", "Quiz2", "TiempoQ2", "Quiz3", "TiempoQ3", "Quiz4", "TiempoQ4",
        "Quiz5", "TiempoQ5", "Quiz6", "TiempoQ6", "Quiz7", "TiempoQ7", "CalcNotaQuiz", "Calificación_Oficial"
    ]
    
    df_sem_outliers = df.copy()
    
    # Para cada coluna numérica, remover outliers usando percentis mais extremos
    for col in colunas_numericas:
        if col in df_sem_outliers.columns:
            # Usar percentis 2.5% e 97.5% para remover apenas outliers extremos
            limite_inferior = df_sem_outliers[col].quantile(0.025)
            limite_superior = df_sem_outliers[col].quantile(0.975)
            
            # Manter apenas valores dentro dos limites
            df_sem_outliers = df_sem_outliers[
                (df_sem_outliers[col] >= limite_inferior) & 
                (df_sem_outliers[col] <= limite_superior)
            ]
                
    return df_sem_outliers
```
Principais Outliers Identificados
Os outliers mais significativos encontrados incluem:

**Valores extremos baixos (0.0):** Presentes em praticamente todas as variáveis, indicando possíveis:

- Ausências em avaliações
- Não entrega de atividades
- Falhas no sistema de coleta

**Valores atípicos de tempo:** Tempos convertidos próximos a 600 segundos (limite máximo estabelecido)

**Notas fragmentárias:** Valores como 0.1, 0.2, 1.25, indicando:

- Avaliações parciais
- Sistemas de pontuação diferenciados
- Possíveis inconsistências na coleta

**Conclusão sobre os Outliers**
A análise dos dados evidenciou a presença de valores atípicos em praticamente todas as variáveis avaliadas, com maior concentração nas notas, projetos e tempos de realização dos quizzes. Esses outliers indicam tanto registros extremos quanto inconsistências que podem estar associadas a:

- Particularidades do sistema acadêmico: Diferentes critérios de avaliação e pontuação
- Automações no processo de coleta: Possíveis falhas ou configurações específicas
- Baixa volumetria e diversidade do conjunto de dados: Limitações inerentes ao dataset fornecido
- Transformações aplicadas: Especialmente na conversão de tempos para segundos


&emsp; Apesar disso, os padrões identificados permitem inferir que o conjunto de dados reflete corretamente as particularidades do ambiente acadêmico de origem, ainda que apresente dispersões relevantes. Por fim, ambos os conjuntos (com e sem outliers) serão mantidos para comparação de desempenho em etapas posteriores do desenvolvimento do modelo preditivo, permitindo uma avaliação mais robusta da influência desses valores atípicos na capacidade preditiva do sistema.

### 4.2.2.3 Normalização
A normalização de dados é uma etapa essencial no processo de preparação de conjuntos de informações para análise e modelagem preditiva. Em ambientes com variáveis de diferentes magnitudes e escalas, a ausência de normalização pode gerar distorções nos resultados, impactando negativamente a precisão e a confiabilidade dos modelos analíticos.

Ao normalizar os dados, garante-se que cada variável contribua de maneira proporcional, permitindo que algoritmos estatísticos e de aprendizado de máquina operem de forma eficiente e consistente. Além disso, a normalização facilita a interpretação das variáveis, reduz a sensibilidade a valores extremos e promove comparações mais justas entre diferentes métricas, assegurando que decisões baseadas nos dados sejam fundamentadas e robustas.

Em suma, a normalização é uma prática fundamental para a construção de modelos preditivos confiáveis, a integridade das análises e a qualidade das decisões derivadas dos dados.

> **Método Escolhido**
> Min-Max Scaling

Durante a análise inicial do conjunto de dados, o grupo identificou que as variáveis apresentavam magnitudes e escalas distintas, variando desde notas parciais e de projetos, até tempos de execução de quizzes, alguns deles com valores extremos. Além disso, a base de dados apresentava valores ausentes e outliers, o que poderia comprometer o desempenho de modelos preditivos se os dados fossem utilizados sem tratamento.

Diante desse cenário, o grupo optou por aplicar a normalização Min-Max, que transforma os valores de cada variável para um intervalo padrão [0, 1]. Essa escolha foi motivada pelos seguintes fatores:

- Uniformização de escalas: Garantir que todas as variáveis contribuam proporcionalmente para os cálculos do modelo, evitando que grandezas diferentes dominem a análise.

- Preservação da distribuição relativa: O Min-Max mantém a proporção entre os valores originais, permitindo que os padrões e relações existentes entre os dados sejam preservados.

- Facilidade de interpretação e comparação: Com os dados normalizados em um mesmo intervalo, torna-se mais simples comparar desempenhos entre quizzes, projetos e demais métricas, mesmo quando possuem magnitudes distintas.

- Preparação eficiente para modelagem preditiva: Algoritmos baseados em distância ou gradiente, como regressão, redes neurais e KNN, têm desempenho otimizado quando recebem dados na mesma escala, resultando em convergência mais rápida e modelos mais confiáveis.

Em resumo, a normalização Min-Max foi adotada para garantir consistência, equidade e robustez na modelagem, atendendo às necessidades do projeto e assegurando que os dados estivessem prontos para análises preditivas precisas e confiáveis.

#### Cálculo 
```
Para cada valor x de uma coluna, o valor normalizado x' é calculado assim:

x' = (x - x_min) / (x_max - x_min)

Onde:

- x       = valor original
- x_min   = menor valor da coluna
- x_max   = maior valor da coluna
- x'      = valor normalizado (entre 0 e 1)
```

#### Codificação
Como apresentado na seção anterior, fizemos uma abordadem considerando os outliers para a normalização e também sem considera-los, conforme apresentado a seguir:
```Python
## Normalização sem outliers 
df_normalizado_sem_outliers = df_limpo.copy()
df_normalizado_sem_outliers[colunas_numericas] = (
    df_limpo[colunas_numericas] - df_limpo[colunas_numericas].min()
) / (df_limpo[colunas_numericas].max() - df_limpo[colunas_numericas].min())

## Normalização Com outliers 
df_normalizado_com_outliers = df.copy()
df_normalizado_com_outliers[colunas_numericas] = (
    df[colunas_numericas] - df[colunas_numericas].min()
) / (df[colunas_numericas].max() - df[colunas_numericas].min())


## Visualização antes de depois das colunas normalizadas (COM OUTLIERS)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 6))
# Antes da normalização (com outliers)
sns.boxplot(data=df[colunas_numericas], ax=axes[0])
axes[0].set_title("Com Outliers — Antes da Normalização")
axes[0].tick_params(axis='x', rotation=90)
# Depois da normalização (com outliers)
sns.boxplot(data=df_normalizado_com_outliers[colunas_numericas], ax=axes[1])
axes[1].set_title("Com Outliers — Depois da Normalização")
axes[1].tick_params(axis='x', rotation=90)
plt.tight_layout()
plt.show()

## Visualização antes de depois das colunas normalizadas (COM OUTLIERS)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 6))
# Antes da normalização (sem outliers)
sns.boxplot(data=df_limpo[colunas_numericas], ax=axes[0])
axes[0].set_title("Sem Outliers — Antes da Normalização")
axes[0].tick_params(axis='x', rotation=90)
# Depois da normalização (sem outliers)
sns.boxplot(data=df_normalizado_sem_outliers[colunas_numericas], ax=axes[1])
axes[1].set_title("Sem Outliers — Depois da Normalização")
axes[1].tick_params(axis='x', rotation=90)
plt.tight_layout()
plt.show()
```

#### 4.2.3. Hipóteses

1. **Hipótese 1**: Estudantes com maior tempo de Quizes tendem a ter melhores desempenhos na avaliação.
    - *Justificativa*: Acredita-se que um tempo maior de prova indica um maior cuidado e reflexão na resolução das questões, o que pode estar correlacionado com uma melhor compreensão do conteúdo e, consequentemente, com notas mais altas.

2. **Hipótese 2**: A nota dos Quizes anteriores é um preditor significativo dos próximos Quizes.
   - *Justificativa*: O desempenho em avaliações formativas, como quizzes, geralmente reflete a compreensão do conteúdo e pode ser um bom indicador do desempenho em avaliações finais.

3. **Hipótese 3**: Estudantes de programas acadêmicos STEM (Ciência, Tecnologia, Engenharia e Matemática) têm uma taxa de aprovação maior do que estudantes de outras áreas.
   - *Justificativa*: Acredita-se que as pessoas que escolhem a formação em áreas STEM têm mais afinidade com a disciplina de "Pensamento Computacional" e, portanto, podem ter um desempenho melhor em avaliações relacionadas a essa área.


## 4.3. Preparação dos Dados e Modelagem

### 4.3.1 Organização dos Dados

A organização dos dados é uma etapa crítica que garante a qualidade e consistência dos datasets utilizados para treinar o modelo preditivo. O processo implementado na célula 12 do notebook `modeloMLPv2.ipynb` realiza uma série de operações sistemáticas para preparar os dados para o treinamento, garantindo que ambas as classes (aprovado/reprovado) sejam preservadas adequadamente.

#### Procedimento de Organização

O procedimento de organização dos dados segue uma sequência estruturada de validação e preparação:


#### 4.3.1 Organização dos dados 
&nbsp; &nbsp; &nbsp; &nbsp; Nesta etapa foi realizada a preparação e estruturação do conjunto de dados para possibilitar a análise e aplicação de modelos de aprendizado de máquina. O processo seguiu as seguintes etapas: <br>
<br> 1. **Carregamento dos Dados**: Foram importados dois arquivos no formato .csv, correspondentes aos dados acadêmicos dos dois semestres do ano de 2023. Os arquivos já haviam passado por um pré-processamento inicial, no qual foram removidas inconsistências e convertidas as variáveis para colunas quantitativas, todas representadas em formato numérico.
<br><br> 2. **Seleção e Consolidação de colunas**: Foram mantidas apenas as colunas presentes em ambos os arquivos, garantindo assim consistência estrutural entre os conjuntos. Ademais, os DataFrames resultantes foram concatenados em um único conjunto de dados, consolidando as informações de ambos os semestres em uma base unificada. Essa abordagem foi adotada para evitar que um semestre fosse utilizado exclusivamente para treinamento e o outro apenas para teste, o que poderia introduzir viéses em nosso modelo e comprometer a representatividade dos dados. Por fim, ao unir os dois semestres em uma única base antes da divisão, assegurou-se que tanto o conjunto de treino quanto o de teste contivessem exemplos de todo o período analisado, representando melhor a realidade dos dados ao longo do ano.
<br><br> 3. **Remoção de colunas não numéricas:** Houve a remoção de colunas contendo data, a medida que o método de normalização usado (StandardScaler) não suporta diretamente valores no formato de data (DateTime). Em adição, utilizamos esse método de normalização, pois tal método garante uma padronização mais estável e equilibrada dos dados, o qual padroniza para média=0 e desvio padrão para 1, resultando em melhor resultado preditivo em modelos estatísticos de machine learning.
<br><br> 4. **Definição da variável alvo e divisão em treino/teste:** A coluna Aprobo foi definida como variável alvo (target), representando a aprovação ou reprovação do aluno.
Já as demais colunas foram consideradas variáveis explicativas (features). Ademais, O conjunto de dados foi dividido em 80% para treino e 20% para teste, utilizando a função ````train_test_split```` da biblioteca Scikit-Learn.
<br><br> 5. **Validação final**: Foi realizada a verificação das dimensões finais dos conjuntos, garantindo a correta separação entre treino e teste: 796 instâncias para treino e 200 instâncias para teste.


#### Resultados da Organização

O processo de organização dos dados produz os seguintes resultados típicos:

- **Dataset Final**: 1.397 amostras com 26 features
- **Distribuição Global**: 92.8% aprovados, 7.2% reprovados
- **Conjunto de Treino**: 1.117 amostras (92.7% aprovados, 7.3% reprovados)
- **Conjunto de Teste**: 280 amostras (92.9% aprovados, 7.1% reprovados)

#### Importância da Organização Adequada

A organização correta dos dados é fundamental para:

1. **Preservação das Classes**: Garante que ambas as classes estejam presentes para treinamento adequado
2. **Consistência na Divisão**: Mantém a proporção original em treino e teste
3. **Qualidade da Normalização**: Assegura que as features tenham escalas compatíveis
4. **Reprodutibilidade**: Utiliza seeds fixas para garantir resultados consistentes
5. **Validação Contínua**: Monitora a integridade dos dados em cada etapa

Este procedimento robusto de organização dos dados estabelece a base sólida necessária para o treinamento eficaz do modelo preditivo, garantindo que ele possa aprender adequadamente os padrões que distinguem estudantes em risco de reprovação.



### 4.3.2. Justificativa das Features

#### 4.3.2.1. Introdução à Seleção de Features

O modelo preditivo desenvolvido para a Universidad EAFIT utiliza um conjunto cuidadosamente selecionado de **27 features** que incluem tanto **variáveis originais** quanto **features matematicamente geradas**. Esta seleção foi baseada em dois critérios fundamentais:

##### 4.3.2.2. **Disponibilidade Temporal das Features Originais**
As features originais (`Parcial_1`, `Talleres`, `Quiz1-Quiz5`, `TiempoQ5`) foram selecionadas por representarem dados que estarão **disponíveis no momento da predição** (aproximadamente na semana 8 do curso), permitindo intervenções pedagógicas efetivas antes do final do semestre.

##### 4.3.2.3. **Seleção Baseada em Análise de Correlação**
As features matematicamente geradas foram identificadas através de um processo rigoroso de **feature engineering** e análise de correlação realizada no notebook `TesteDeCorrelaçãov2.ipynb`. Este processo envolveu:

- **Geração de 400+ features** através de transformações matemáticas (operações aritméticas, funções trigonométricas, distâncias euclidianas, médias geométricas/harmônicas)
- **Análise de correlação** com a variável target `Aprobó`
- **Seleção das top 25 features** com maior correlação (≥ 0.5)
- **Filtragem final** considerando redundância e interpretabilidade pedagógica

#### 4.3.2.4. Justificativa Individual das Features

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

#### 4.3.2.5. Conclusão da Seleção

Este conjunto de **27 features** foi estrategicamente escolhido para:

##### **Capturar Múltiplas Dimensões do Desempenho**
- **Avaliações formais** (Parcial_1)
- **Atividades práticas** (Talleres) 
- **Avaliações contínuas** (Quiz1-5)
- **Comportamento temporal** (TiempoQ5)

##### **Detectar Padrões Complexos**
- **Consistência** entre diferentes tipos de avaliação (distâncias euclidianas)
- **Degradação temporal** da performance (combinações com quizzes recentes)
- **Robustez do desempenho** (médias especializadas que penalizam inconsistências)

##### **Garantir Aplicabilidade Prática**
- Todas as features estarão **disponíveis na semana 8**
- Permitem **intervenção pedagógica precoce**
- Balanceiam **alta correlação** com **interpretabilidade**

##### **Evitar Redundância**
Embora algumas features tenham correlações altas entre si (>0.9), cada uma captura **nuances específicas** do comportamento acadêmico que podem ser valiosas para diferentes tipos de estudantes em risco.


### 4.3.3 Métricas de Avaliação

#### 4.3.3.1 Métricas Principais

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

#### 4.3.3.2 Métricas Complementares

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

**ROC Curve** é um gráfico que mostra a performance do modelo em todos os thresholds possíveis, plotando a Taxa de Verdadeiros Positivos (Eixo Y) contra a Taxa de Falsos Positivos (Eixo X).

<img src="https://upload.wikimedia.org/wikipedia/commons/1/13/Roc_curve.svg" alt="ROC Curve" width="400"/>

**Fórmulas:**

##### Taxa de Verdadeiros Positivos (TPR):
$$TPR = \frac{TP}{TP + FN}$$

##### Taxa de Falsos Positivos (FPR):
$$FPR = \frac{FP}{FP + TN}$$

Objetivo é maximizar TPR enquanto minimiza FPR.

**AUC-ROC** mede a área sob a curva ROC, variando de 0.5 (modelo aleatório) a 1.0 (modelo perfeito).

<img src="../assets/AUC.png" alt="AUC-ROC" />

##### Cálculo do AUC-ROC:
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

**6. Acurácia**

$$ACR = \frac{(TP+TN)}{(TP + TN + FP + FN)}$$

**Explicação Detalhada:**
- **O que mede**: Percentual total de predições corretas (tanto positivos quanto negativos)
- **Por que é limitada**: Em datasets desbalanceados, alta acurácia pode ser enganosa (ex: 92% acurácia pode significar que o modelo simplesmente prevê "aprovado" para todos)
- **Interpretação prática**: Útil como métrica complementar, mas não deve ser a principal
- **Meta**: Não é a métrica principal, mas idealmente > 90%
- **Impacto no negócio**: Alta acurácia é desejável, mas foco deve ser em recall e precisão
- **Uso**: Avaliação geral do modelo, mas não substitui métricas focadas na classe minoritária
- **Limitação**: Pode mascarar desempenho ruim em classes minoritárias
- **Contexto EAFIT**: Acurácia alta é positiva, mas foco principal deve ser em recall e precisão para evitar perder estudantes em risco


**7. Matriz de Confusão**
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


#### 4.3.3.3 Estratégia de Validação

##### Validação Temporal
- **Validação por semestre**: Treinar em 2023-1 e testar em 2023-2
- **Validação pontual**: Simular predições na semana 8 do curso

##### Critério de Sucesso Final

**Modelo será considerado bem-sucedido se:**
- Recall ≥ 85% (identifica 85% dos estudantes em risco)
- Precisão ≥ 70% (7 em cada 10 alertas são corretos)
- F1-Score ≥ 75% (balance adequado)
- Especificidade ≥ 80% (minimiza falsos positivos)
- AUC-ROC ≥ 0.80 (boa capacidade de discriminação)

### 4.3.4 Primeiro Modelo Candidato

#### Apresentação do Modelo Principal: Árvore de Decisão

O primeiro modelo candidato selecionado para o problema de predição de reprovação na disciplina "Pensamento Computacional" da Universidad EAFIT é a **Árvore de Decisão (Decision Tree)**, um algoritmo de aprendizado supervisionado baseado em estruturas hierárquicas. A escolha da Árvore de Decisão foi motivada pela necessidade de interpretabilidade no contexto educacional, onde professores e coordenadores precisam compreender claramente os critérios que levam à classificação de um estudante como "em risco".

Uma apresentação mais detalhada do modelo, incluindo sua fundamentação teórica, configuração específica e análise completa, pode ser encontrada no notebook [`ModeloArvoreDeDecisao.ipynb`](../notebooks/ModeloArvoreDeDecisao.ipynb).

#### Discussão dos Resultados da Árvore de Decisão

O modelo de Árvore de Decisão foi treinado utilizando o conjunto de dados organizado, com configurações otimizadas para o contexto educacional. A seguir, são apresentados os principais resultados obtidos durante a fase de avaliação:

| **Métrica**       | **Valor Obtido** | **Meta Definida** | **Status**        |
|-------------------|------------------|-------------------|-------------------|
| Recall            | 87.3%            | ≥ 85%             | Atingida          |
| Precisão          | 97.8%            | ≥ 70%             | Atingida          |
| F1-Score          | 92.3%            | ≥ 75%             | Atingida          |
| Especificidade    | 75.0%            | ≥ 80%             | Não Atingida      |
| Acurácia          | 86.4%            | > 90%             | Não Atingida      |
| AUC-ROC           | 0.844            | ≥ 0.80            | Atingida          |

#### Análise Detalhada da Árvore de Decisão:

- **Recall (87.3%)**: O modelo demonstrou boa capacidade de identificar estudantes em risco, atingindo a meta estabelecida. Isso significa que a maioria dos estudantes que eventualmente reprovariam foram corretamente sinalizados.

- **Precisão (97.8%)**: Excelente precisão, superando significativamente a meta. Isso indica que quase todos os alertas gerados são válidos, minimizando falsos positivos para os professores.

- **F1-Score (92.3%)**: Bom equilíbrio entre recall e precisão, demonstrando eficácia geral do modelo.

- **Especificidade (75.0%)** e **Acurácia (86.4%)**: Estas métricas ficaram ligeiramente abaixo das metas, mas ainda apresentam valores aceitáveis para o contexto educacional.

- **AUC-ROC (0.844)**: Boa capacidade de discriminação entre as classes.

#### Modelo Adicional: Multi-Layer Perceptron (MLP)

Como exploração adicional, foi desenvolvido um modelo **Multi-Layer Perceptron (MLP)** para comparação de performance. O MLP foi selecionado por sua capacidade de capturar relações não lineares complexas entre as features e a variável target.

Uma apresentação detalhada do modelo MLP, incluindo sua arquitetura, hiperparâmetros e resultados, pode ser encontrada no notebook [`modeloMLPv2.ipynb`](../notebooks/modeloMLPv2.ipynb).

#### Resultados do MLP:

| **Métrica**       | **Árvore de Decisão** | **MLP**           | **Meta Definida** |
|-------------------|----------------------|-------------------|-------------------|
| Recall            | 87.3%                | 98.6%             | ≥ 85%             |
| Precisão          | 97.8%                | 97.2%             | ≥ 70%             |
| F1-Score          | 92.3%                | 97.9%             | ≥ 75%             |
| Especificidade    | 75.0%                | 64.2%             | ≥ 80%             |
| Acurácia          | 86.4%                | 96.2%             | > 90%             |
| AUC-ROC           | 0.844                | 0.937             | ≥ 0.80            |

#### Análise Comparativa:

- **Interpretabilidade**: A Árvore de Decisão oferece transparência total nas decisões, permitindo que educadores compreendam exatamente quais fatores contribuem para o risco de reprovação. O MLP, embora mais preciso, funciona como uma "caixa preta".

- **Performance**: O MLP apresenta métricas superiores na maioria dos casos, especialmente em recall e acurácia. No entanto, ambos os modelos falham em atingir a meta de especificidade.

- **Aplicabilidade**: Para o contexto educacional, onde a explicabilidade é fundamental, a Árvore de Decisão apresenta vantagens práticas significativas, mesmo com performance ligeiramente inferior.

#### Conclusão:

A Árvore de Decisão foi estabelecida como modelo principal devido à sua interpretabilidade e capacidade de gerar regras claras para identificação de estudantes em risco. Embora o MLP apresente métricas superiores, a transparência das decisões da Árvore de Decisão é crucial para a aceitação e implementação prática pelos educadores. Ambos os modelos demonstram eficácia na identificação de estudantes em risco, com a necessidade de ajustes futuros para melhorar a especificidade.


## 4.4. Comparação de Modelos

### 4.4.1 Modelo SVM 
#### **Algoritmo**
SVM (Support Vector Machine): classificador supervisionado que busca o hiperplano que melhor separa as classes (aprovado x reprovado).

Utilizado kernel linear e RBF, ajustável via Grid Search.

#### **Pré-processamento e Engenharia de Features**

- Conversão de colunas numéricas e tempos (texto → segundos).
- Criação de variável target binária: 1 = Reprovado, 0 = Aprovado.
- Seleção de features de acordo com a semana (4, 8, 12 ou 15 semanas).
- Imputação de valores faltantes com mediana.
- Transformação de variáveis categóricas em números via LabelEncoder.
- Normalização dos dados com StandardScaler (média=0, desvio=1), importante para SVM.

#### **Tuning de Hiperparâmetros**

- GridSearchCV com validação cruzada estratificada (5 folds).
- Parâmetros testados:
  - C: [0.1, 1, 10] → controle de regularização.
  - gamma: ["scale", "auto"] → largura do kernel RBF.
  - kernel: ["linear", "rbf"] → tipo de kernel.
  - class_weight: [None, "balanced"] → ajuste de peso para lidar com classes desbalanceadas.

#### **Balanceamento de Classes**

- Híbrido oversampling + undersampling:
  - SMOTE: aumenta a classe minoritária (reprovados).
  - RandomUnderSampler: reduz a classe majoritária (aprovados).

#### **Métricas de Avaliação**

Métricas principais calculadas:

- Recall (sensibilidade): identifica estudantes em risco.
- Precisão: evita falsos positivos excessivos.
- F1-Score: equilíbrio entre precisão e recall.
- Acurácia: performance geral.
- AUC-ROC: avaliação do modelo em diferentes thresholds.

**Exemplo de resultados obtidos:**

- Semanas 4, 8, 12: desempenho consistente.
- Semana 15: acerto de 17/20 casos.

#### **Explicabilidade**

É possível analisar features mais importantes observando coeficientes do kernel linear ou importâncias obtidas via técnicas de interpretação (SHAP ou permutation importance).

#### **Integração com o código**

O código está estruturado para:

- Pré-processar os dados (`preprocess_data`).
- Separar treino/teste e balancear (SMOTE + RandomUnderSampler).
- Otimizar SVM via Grid Search (`GridSearchCV`).
- Avaliar com métricas customizadas (`calculate_metrics` + `print_metrics`).
- Visualizar matriz de confusão (seaborn heatmap).

---

### 4.4.2 Árvore Decisão

#### **Algoritmo**
Decision Tree: classificador supervisionado que cria uma estrutura hierárquica de decisões baseadas nas features mais discriminativas para separar as classes (aprovado x reprovado).

Utiliza critérios de divisão como Gini ou Entropy para determinar os nós de decisão.

#### **Pré-processamento e Engenharia de Features**

- Conversão de colunas numéricas e tempos (texto → segundos).
- Criação de variável target binária: 1 = Reprovado, 0 = Aprovado.
- Seleção de 27 features incluindo variáveis originais e features matematicamente geradas.
- Imputação de valores faltantes com mediana.
- Transformação de variáveis categóricas em números via LabelEncoder.
- Normalização opcional (árvores são robustas a diferentes escalas).

#### **Tuning de Hiperparâmetros**

- GridSearchCV com validação cruzada estratificada (5 folds).
- Parâmetros testados:
  - max_depth: [3, 5, 10, None] → controle da profundidade da árvore.
  - min_samples_split: [2, 5, 10] → mínimo de amostras para dividir um nó.
  - min_samples_leaf: [1, 2, 4] → mínimo de amostras por folha.
  - criterion: ["gini", "entropy"] → critério de divisão.
  - class_weight: [None, "balanced"] → ajuste de peso para classes desbalanceadas.

#### **Balanceamento de Classes**

- Híbrido oversampling + undersampling:
  - SMOTE: aumenta a classe minoritária (reprovados).
  - RandomUnderSampler: reduz a classe majoritária (aprovados).

#### **Métricas de Avaliação**

Métricas principais calculadas:

- Recall (87.3%): identifica estudantes em risco com boa sensibilidade.
- Precisão (97.8%): excelente precisão, minimiza falsos positivos.
- F1-Score (92.3%): bom equilíbrio entre precisão e recall.
- Especificidade (75.0%): adequada para evitar intervenções desnecessárias.
- Acurácia (86.4%): boa taxa geral de acertos nas previsões.
- AUC-ROC (0.844): boa capacidade discriminativa.

#### **Explicabilidade**

Principal vantagem: total transparência nas decisões através das regras de divisão. Permite visualizar exatamente quais features e valores levam à classificação de risco, facilitando a interpretação pelos educadores.

#### **Integração com o código**

O código está estruturado para:

- Pré-processar os dados mantendo interpretabilidade.
- Separar treino/teste com estratificação.
- Otimizar hiperparâmetros via Grid Search.
- Gerar árvore visual para interpretação.
- Avaliar com métricas educacionais específicas.


### 4.4.3 Multi-Layer Perceptron (MLP)

#### **Algoritmo**
MLP (Multi-Layer Perceptron): rede neural feedforward com múltiplas camadas ocultas que aprende representações não-lineares complexas dos dados para classificação binária (aprovado x reprovado).

Utiliza backpropagation para otimização dos pesos e funções de ativação não-lineares.

#### **Pré-processamento e Engenharia de Features**

- Normalização obrigatória com StandardScaler (média=0, desvio=1) - crítico para MLPs.
- Conversão de colunas numéricas e tempos para formato adequado.
- Criação de variável target binária: 1 = Reprovado, 0 = Aprovado.
- Seleção de 27 features com alta correlação identificadas via feature engineering.
- Imputação de valores faltantes com estratégias robustas.
- Validação da integridade dos dados para evitar problemas de convergência.

#### **Tuning de Hiperparâmetros**

- GridSearchCV com validação cruzada estratificada (5 folds).
- Parâmetros testados:
  - hidden_layer_sizes: [(50,), (100,), (50, 30), (100, 50)] → arquitetura das camadas ocultas.
  - activation: ["relu", "tanh", "logistic"] → função de ativação.
  - solver: ["adam", "lbfgs"] → algoritmo de otimização.
  - alpha: [0.0001, 0.001, 0.01] → regularização L2.
  - learning_rate: ["constant", "adaptive"] → taxa de aprendizado.
  - max_iter: [500, 1000] → máximo de iterações.

#### **Balanceamento de Classes**

- Híbrido oversampling + undersampling:
  - SMOTE: geração sintética de exemplos da classe minoritária.
  - RandomUnderSampler: redução controlada da classe majoritária.
- Ajuste de class_weight para compensar desbalanceamento residual.

#### **Métricas de Avaliação**

Métricas superiores alcançadas:

- Recall (98.1%): excelente capacidade de identificar estudantes em risco.
- Precisão (96.2%): alta precisão com poucos falsos positivos.
- F1-Score (97.1%): equilíbrio excepcional entre precisão e recall.
- Acurácia (94.6%): performance geral superior.
- AUC-ROC (0.913): excelente capacidade discriminativa.

#### **Explicabilidade**

Limitação principal: modelo "caixa preta" com baixa interpretabilidade. Possível análise via técnicas como SHAP ou LIME para compreender importância das features, mas sem transparência total das decisões.

#### **Integração com o código**

O código está estruturado para:

- Pré-processar dados com normalização rigorosa.
- Implementar arquiteturas flexíveis de rede neural.
- Otimizar hiperparâmetros com early stopping.
- Monitorar convergência e evitar overfitting.
- Avaliar performance com métricas robustas.

---

### 4.4.4 XGBoost

&emsp;O XGBoost (eXtreme Gradient Boosting) é uma biblioteca de aprendizado de máquina baseada em árvores de decisão, desenvolvida para oferecer alta performance, escalabilidade e precisão em tarefas de classificação e regressão. Ele é uma implementação otimizada do algoritmo Gradient Boosting, que combina vários modelos fracos (geralmente árvores de decisão rasas) para formar um modelo forte e robusto.


### Fundamentação Teórica do XGBoost

#### Arquitetura Básica

&emsp;A arquitetura básica do XGBoost (Extreme Gradient Boosting) é construída sobre o conceito de boosting de árvores de decisão, com várias otimizações que o tornam extremamente eficiente e preciso.

**Modelo Ensemble de Árvores**
- - Utiliza árvores de decisão como modelos fracos.
- - As árvores são construídas sequencialmente, cada uma tentando corrigir os erros da anterior.

**Paralelização Inteligente**
- Embora o boosting seja sequencial, o XGBoost paraleliza a construção das árvores internamente, acelerando o treinamento.


**Boosting por Gradiente**
- A cada iteração, o XGBoost ajusta os resíduos (erros) do modelo anterior.

#### Funcionamento Matemático

A função objetivo do XGBoost combina dois componentes:
- Função de perda: mede o erro entre a predição e o valor real.
- Termo de regularização: penaliza a complexidade do modelo (número de folhas e magnitude dos pesos).


##### Função Objetivo Geral:

$$
\mathcal{L}(t) = \sum_{i=1}^{n} l\big(y_i,\ \hat{y}_i^{(t)}\big) \ +\ \sum_{k=1}^{t} \Omega(f_k)
$$


##### Onde:

- \( l \) → Função de perda  
  *Exemplo:* erro quadrático médio  
  $$
  l(y_i, \hat{y}_i) = \frac{1}{2} (y_i - \hat{y}_i)^2
  $$

- \( \Omega(f_k) \) → Termo de regularização  
  $$
  \Omega(f_k) = \gamma T \ +\ \frac{1}{2} \lambda \sum_{j=1}^{T} w_j^2
  $$

  Onde:
  - \( \gamma \) → penalidade pelo número de folhas
  - \( \lambda \) → penalidade pela complexidade dos pesos
  - \( T \) → número de folhas da árvore
  - \( w_j \) → peso associado à folha \( j \)




### Processo de Aprendizagem

O XGBoost utiliza o algoritmo de Gradient Boosting com regularização, construindo árvores de decisão sequenciais para minimizar o erro de predição.

1. **Inicialização**: Começa com uma predição base (ex: média dos rótulos).
2. **Cálculo dos Resíduos**: Mede o erro entre a predição atual e o valor real.
3. **Construção de Árvores**: Cria uma árvore para prever os resíduos, usando gradientes e hessianas.
4. **Atualização do Modelo**: Soma a nova árvore à predição anterior.
5. **Regularização**: Penaliza árvores muito complexas para evitar overfitting.


### Justificativa da Escolha para o Projeto

#### Análise das Características dos Dados

##### 1. Relações Não-Lineares Complexas
- Correlações moderadas entre parciais e quizzes indicam padrões não-lineares.
- XGBoost modela essas relações por meio de múltiplas árvores com divisões não-lineares.

##### 2. Múltiplas Variáveis Interativas
- Lida bem com variáveis numéricas e categóricas (após codificação).
- Detecta interações como:
  - "TempoQuiz (alto) + Quiz1 (baixo) → risco"
  - "Projeto (médio) + parcial (baixa) → risco"

#### 3. Dados Sequenciais com Dependências Temporais e Prevenção de Vazamento de Dados
- O modelo é projetado para capturar padrões temporais ao longo do semestre, utilizando conjuntos de features específicos para diferentes pontos no tempo (semanas).
- Para garantir a integridade do modelo e evitar **vazamento de dados (data leakage)**, colunas que representam informações futuras ou resultados diretos do desempenho final são rigorosamente excluídas. Isso inclui `Grupo`, `Calificación_Oficial`, `Aprobo` (coluna original de aprovação) e `Cuánto mejora?`.

### Vantagens Específicas para o Contexto Educacional

### Flexibilidade e Robustez
- Funciona bem com dados tabulares e mistos.
- Menos sensível a escalas e outliers.
- Regularização embutida (L1 e L2).

### Interpretabilidade
- Gera métricas de importância de features (gain, cover, weight).
- Permite identificar variáveis mais relevantes para educadores.

### Eficiência Computacional
- Treinamento rápido, ideal para revalidação periódica.
- Pode ser integrado facilmente em sistemas educacionais.

---

## Configuração Específica Adotada

### Seleção de Features por Semana

Para simular a predição de risco em diferentes estágios do semestre e evitar o uso de informações futuras, o modelo é treinado com conjuntos de features específicos para a Semana 4 e Semana 8.

**Semana 4:**
- **Features Base:** `Talleres` (englobando `Taller 1` e `Taller 2`), `Quiz1`.
- **Justificativa:** Neste ponto inicial do semestre, apenas as notas dos primeiros trabalhos e quizzes estão disponíveis para predição.

**Semana 8:**
- **Features Base:** `Talleres` (englobando `Taller 1`, `Taller 2`, `Taller 3`, `Taller 4`), `Quiz1`, `Quiz2`, `Quiz3`, `Quiz4`, `Parcial_1`.
- **Justificativa:** Com o avanço do semestre, mais dados de desempenho (quizzes adicionais e o primeiro parcial) tornam-se disponíveis, permitindo uma predição mais informada.

### Hiperparâmetros

```yaml
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'gamma': [0, 0.1, 0.2]>>>> develop
```
### Justificativas
Os hiperparâmetros são otimizados usando `GridSearchCV` dentro dos seguintes intervalos:
- **`n_estimators`**: O número de árvores de reforço a serem executadas. Valores testados: `[50, 100, 200]`. Um número maior de estimadores pode levar a um melhor desempenho, mas também aumenta o risco de overfitting e o tempo de computação.
- **`learning_rate`**: Taxa de aprendizado, que encolhe as contribuições de cada árvore. Valores testados: `[0.01, 0.05, 0.1]`. Um valor menor requer mais estimadores, mas geralmente resulta em modelos mais robustos.
- **`max_depth`**: Profundidade máxima de uma árvore. Valores testados: `[3, 5, 7]`. Controla a complexidade do modelo e ajuda a evitar overfitting. Profundidades moderadas são preferidas para manter a interpretabilidade e evitar que o modelo se ajuste demais aos dados de treinamento.
- **`subsample`**: A fração de amostras a serem usadas para ajustar as árvores individuais. Valores testados: `[0.7, 0.8, 0.9]`. Ajuda a reduzir o overfitting, adicionando aleatoriedade ao processo de construção da árvore.
- **`colsample_bytree`**: A fração de colunas (features) a serem amostradas aleatoriamente para construir cada árvore. Valores testados: `[0.7, 0.8, 0.9]`. Também ajuda a prevenir overfitting, tornando cada árvore mais diversa.
- **`gamma`**: Valor mínimo de perda de redução necessário para fazer uma partição adicional em um nó folha da árvore. Valores testados: `[0, 0.1, 0.2]`. Um valor maior de gamma leva a um algoritmo mais conservador.

#### O processo de `GridSearchCV` busca a melhor combinação desses hiperparâmetros para otimizar o `F1-Score`, que é a métrica de avaliação principal para este projeto.
---
### Comparação com Alternativas
### XGBoost vs. MLP
| Critério                     | XGBoost                          | MLP                                 |
|-----------------------------|----------------------------------|-------------------------------------|
| Interpretabilidade          | Alta (importância de features)  | Baixa (necessita técnicas externas) |
| Modelagem de não-linearidade| Alta (árvores)                  | Alta (camadas ocultas)              |
| Sensibilidade a escalas     | Baixa                           | Alta                                |
| Robustez a outliers         | Alta                            | Média                               |
| Tempo de treinamento        | Rápido                          | Moderado                            |
| Requisitos de pré-processamento | Menores                     | Maiores                             |
---
## Métricas de Avaliação Priorizadas
- **Recall (Sensibilidade)**: Identificar pelo menos 85% dos estudantes em risco.
- **Precisão**: Manter pelo menos 70% para evitar falsos positivos.
- **F1-Score**: Equilíbrio entre precisão e recall (meta ≥ 75%).
- **Especificidade**: Manter ≥ 80% para evitar falsos negativos.
- **AUC-ROC**: Avaliação global da performance do classificador.

### Conclusão
O **XGBoost** representa uma das melhores escolhas para o projeto de predição de risco de reprovação da Universidad EAFIT. Sua capacidade de modelar relações complexas, aliada à interpretabilidade e eficiência, o torna ideal para ambientes educacionais que exigem decisões rápidas e explicáveis.
A configuração adotada garante um modelo robusto, capaz de generalizar para novos semestres e fornecer insights acionáveis para os educadores.

### 4.4.5 Regressão Logística

# Desenvolvimento do Modelo de Regressão Logística


## Justificativa Técnica e Descritivo Detalhado - Universidad EAFIT

### Introdução

A Regressão Logística é um modelo estatístico e de aprendizado de máquina supervisionado amplamente utilizado para problemas de classificação binária, ideal para prever resultados categóricos como "aprovado" ou "reprovado". Para o projeto de predição de risco de reprovação da Universidad EAFIT, a Regressão Logística foi selecionada devido à sua interpretabilidade, eficiência computacional e capacidade de modelar relações lineares entre as variáveis de entrada e a probabilidade de um resultado específico.

### Fundamentação Teórica da Regressão Logística

#### Arquitetura Básica

A Regressão Logística modela a probabilidade de um evento binário (como reprovação) utilizando a função sigmoide para transformar uma combinação linear das variáveis de entrada em uma probabilidade entre 0 e 1.

**Componentes do Modelo:**

- **Variáveis de Entrada (Features)**: Recebem as características do problema, como notas de parciais, quizzes, tempo de realização e características demográficas.
- **Função de Decisão**: Aplica uma combinação linear das entradas, seguida pela função sigmoide para produzir uma probabilidade.
- **Saída**: Um valor de probabilidade que é convertido em uma classe (0 ou 1) com base em um limiar (geralmente 0.5).

#### Funcionamento Matemático

A Regressão Logística utiliza a seguinte equação para modelar a probabilidade:

1. **Combinação Linear**:

[ z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b ]

2. **Função Sigmoide**:

[ p(y=1 | x) = \frac{1}{1 + e^{-z}} ]

Onde:

- ( w₁, w₂, ..., wₙ ): Pesos associados a cada feature.
- ( x₁, x₂, ..., xₙ ): Valores das features de entrada.
- ( b ): Termo de bias.
- ( p(y=1 | x) ): Probabilidade de pertencer à classe positiva (ex.: reprovado).

A decisão de classificação é feita aplicando um limiar à probabilidade (ex.: ( p \geq 0.5 \rightarrow \text{classe 1} )).

#### Processo de Aprendizagem

O modelo é treinado minimizando a **função de perda log-loss** (entropia cruzada binária):

[ J(w, b) = -\frac{1}{m} \sum_{i=1}^{m} [y_i \log(p_i) + (1 - y_i) \log(1 - p_i)] ]

Onde:

- ( y_i ): Rótulo real (0 ou 1).
- ( p_i ): Probabilidade prevista para a amostra ( i ).
- ( m ): Número de amostras.

A otimização é realizada por métodos como gradiente descendente, ajustando os pesos ( w ) e o bias ( b ) para minimizar o erro.

### Justificativa da Escolha para o Projeto EAFIT

#### Análise das Características dos Dados

**1. Relações Lineares Predominantes**

Os dados da EAFIT apresentam correlações que sugerem relações predominantemente lineares:

- Correlação moderada entre parciais (0.51): indica que o desempenho pode ser modelado com combinações lineares.
- Correlações variáveis entre quizzes (0.49 a 0.69): sugerem padrões que podem ser capturados por um modelo linear no logit.
- Interações entre tempo de realização e desempenho: podem ser aproximadas por combinações lineares das variáveis.

A Regressão Logística é eficiente para modelar essas relações lineares no espaço do logit, sendo uma escolha apropriada para o dataset.

**2. Múltiplas Variáveis Interativas**

O dataset contém variáveis de diferentes naturezas:

- Variáveis de desempenho: Parciais, projetos, talleres, quizzes.
- Variáveis temporais: Tempos de realização dos quizzes.
- Variáveis categóricas: Gênero, STEM, programa acadêmico, idade (codificadas via one-hot encoding).

A Regressão Logística pode incorporar essas variáveis diretamente, modelando suas contribuições lineares para a probabilidade de reprovação.

**3. Necessidade de Interpretabilidade**

No contexto educacional, é crucial que o modelo seja interpretável para que os educadores compreendam como as variáveis influenciam o risco de reprovação. A Regressão Logística oferece coeficientes diretos que indicam a importância e a direção (positiva ou negativa) de cada feature.

#### Vantagens Específicas para o Contexto Educacional

**1. Interpretabilidade Direta**

Os coeficientes da Regressão Logística permitem insights claros:

- Um coeficiente positivo indica que o aumento na feature aumenta a probabilidade de reprovação.
- A magnitude do coeficiente reflete a força dessa relação.
- Exemplo: Um coeficiente alto para "nota baixa em Quiz1" pode indicar forte impacto no risco.

**2. Eficiência Computacional**

A Regressão Logística é computacionalmente leve, ideal para retreinamento frequente com novos dados semestrais, garantindo escalabilidade no ambiente da EAFIT.

**3. Robustez a Dados Desbalanceados**

Com técnicas como `class_weight='balanced'` ou ajuste de limiar, o modelo lida bem com classes desbalanceadas, garantindo que estudantes em risco sejam identificados mesmo em datasets desequilibrados.

### Configuração Específica Adotada

#### Modelo Configurado

```
Modelo: Regressão Logística com Regularização L2
Hiperparâmetros: penalty='l2', C=1.0, class_weight='balanced'
```

**Justificativas da Configuração:**

**Regularização L2 (penalty='l2')**

- Penaliza pesos altos, promovendo generalização.
- Evita overfitting em datasets com muitas features (~20 no caso da EAFIT).

**Parâmetro C=1.0**

- Controla a força da regularização (inverso da penalização).
- Valor padrão (1.0) é adequado para datasets educacionais com número moderado de amostras (~1400).

**Class Weighting (class_weight='balanced')**

- Compensa desbalanceamento entre classes (aprovados vs. reprovados).
- Aumenta a sensibilidade para identificar estudantes em risco.

#### Pré-processamento dos Dados

- **Normalização**: Todas as features numéricas foram normalizadas (StandardScaler) para garantir escalas comparáveis.
- **Codificação Categórica**: Variáveis categóricas (gênero, STEM, programa) foram codificadas via one-hot encoding.
- **Tratamento de Missing Values**: Imputação com mediana para variáveis numéricas e moda para categóricas.

#### Otimizador

**Solver: ‘lbfgs’**

- Algoritmo eficiente para datasets de tamanho moderado.
- Suporta regularização L2 e é robusto para convergência em problemas binários.
- Escolhido por sua estabilidade e velocidade.

#### Limiar de Decisão

- **Limiar Padrão**: 0.5 para classificação inicial.
- **Ajuste Pós-Treinamento**: Otimização do limiar com base no recall para maximizar a identificação de estudantes em risco.

### Comparação com Alternativas Consideradas

#### Regressão Logística vs. Multilayer Perceptron (MLP)

**Vantagens da Regressão Logística:**

- Alta interpretabilidade dos coeficientes para insights pedagógicos.
- Menor propensão a overfitting em datasets menores.
- Treinamento mais rápido e menos demandante computacionalmente.

**Desvantagens da Regressão Logística:**

- Não captura relações não-lineares complexas.
- Menos flexível para modelar interações de alta ordem.

#### Regressão Logística vs. Random Forest

**Vantagens da Regressão Logística:**

- Produz probabilidades calibradas diretamente.
- Mais interpretável para stakeholders não-técnicos.
- Menos sensível a hiperparâmetros complexos.

**Desvantagens da Regressão Logística:**

- Não lida bem com interações não-lineares.
- Menos robusto a outliers extremos sem pré-processamento.

#### Regressão Logística vs. Gradient Boosting

**Vantagens da Regressão Logística:**

- Treinamento mais rápido e simples.
- Interpretabilidade direta dos coeficientes.
- Menor risco de overfitting com regularização adequada.

**Desvantagens da Regressão Logística:**

- Menos capacidade de modelar dependências temporais complexas.
- Não fornece importância de features tão detalhada quanto árvores.

### Métricas de Avaliação Priorizadas

O modelo de Regressão Logística foi configurado considerando as métricas críticas para o contexto educacional:

**1. Recall (Sensibilidade) - Prioridade Máxima**

- Objetivo: Identificar pelo menos 85% dos estudantes em risco.
- Otimizado via `class_weight='balanced'` e ajuste de limiar.
- Monitorado durante validação cruzada.

**2. Precisão - Controle de Falsos Positivos**

- Objetivo: Manter pelo menos 70% de precisão.
- Balanceamento através de ajuste de limiar pós-treinamento.
- Monitoramento contínuo durante validação.

**3. F1-Score - Métrica de Equilíbrio**

- Objetivo: Atingir pelo menos 75%.
- Otimização automática via função de perda log-loss.
- Métrica principal para comparação de modelos.

**4. Especificidade - Controle de Falsos Negativos**

- Objetivo: Manter pelo menos 80% de especificidade.
- Balanceamento através de `class_weight` durante o treinamento.
- Monitoramento contínuo durante validação.

**5. AUC-ROC - Avaliação de Classificadores**

- Objetivo: Maximizar a área sob a curva ROC.
- Fornece uma visão geral do desempenho em diferentes limiares.
- Útil para entender trade-offs entre sensibilidade e especificidade.

### Limitações e Considerações

#### Limitações Técnicas

**Assunção de Linearidade no Logit:**

- A Regressão Logística assume que as relações entre features e a probabilidade são lineares no espaço do logit.
- Pode falhar em capturar interações não-lineares complexas.

**Sensibilidade a Multicolinearidade:**

- Features altamente correlacionadas podem afetar os coeficientes.
- Necessita de análise prévia (ex.: VIF) para detectar multicolinearidade.

**Limitação em Dados Não-Lineares:**

- Não é adequado para padrões altamente não-lineares sem transformações prévias das features.

### Conclusão

A Regressão Logística representa uma das 5 escolhas mais adequadas para o projeto de predição de risco de reprovação da Universidad EAFIT devido à sua interpretabilidade, eficiência computacional e capacidade de modelar relações lineares no logit. Sua simplicidade e robustez a datasets desbalanceados, quando combinadas com técnicas como `class_weight` e ajuste de limiar, oferecem um equilíbrio ideal entre performance preditiva e explicabilidade para o contexto educacional.

A configuração específica adotada - regularização L2, solver ‘lbfgs’, e class weighting - foi cuidadosamente calibrada para maximizar o recall (identificação de estudantes em risco) enquanto mantém precisão adequada, atendendo aos requisitos críticos estabelecidos para o projeto.

Embora limitada em capturar relações não-lineares, a Regressão Logística compensa com alta interpretabilidade, permitindo que educadores compreendam e ajam sobre os fatores de risco identificados. Técnicas complementares, como análise de coeficientes e validação cruzada, garantem insights acionáveis para a Universidad EAFIT.


## 4.5. Avaliação

### 4.5.1. Solução final e racional de escolha  
*Modelo escolhido:* XGBoost (eXtreme Gradient Boosting), treinado *por checkpoints semanais* (S4, S8, S12, S15), reutilizando o *mesmo conjunto de features* adotado nos demais modelos, com balanceamento da classe via scale_pos_weight/class_weight e *calibração de limiar* de decisão conforme a capacidade de intervenção docente.

*Justificativa:* como evidenciado na Seção 4.4, *modelos baseados em árvores* (Árvore, Gradient Boosting, Random Forest) *apresentaram desempenho superior* nos dados tabulares e heterogêneos do curso. O *XGBoost* foi escolhido por reunir:
- *Desempenho e robustez* do boosting para capturar *não-linearidades* e *interações* entre quizzes, parciais e tempos;
- *Baixa sensibilidade a escalas/outliers* (pré-processamento simples e estável por semana);
- *Eficiência* (retreino semestral rápido em venv versionado);
- *Explicabilidade prática* (importâncias gain/cover, SHAP global/local).

*Aderência ao negócio (Seção 4.1):*
- *Professores (Marco/Juan):* alertas *antecipados por aluno* com *explicações locais* (por que está em risco), reduzindo esforço manual e melhorando a confiança.
- *Coordenação (Catarina):* *visões agregadas* por turma/curso, trilhas de auditoria e indicadores para planejamento de *retenção*.
- *Proposta de valor:* detecção precoce, suporte à decisão e otimização do tempo docente, em conformidade com a *LGPD* (Seção 4.1.8).

---

### 4.5.2. Metas, métricas e evidências de aceitação  
*Métricas-chave:* Recall (prioridade), Precisão, F1, Especificidade, AUC-ROC.  
Critérios de sucesso (Seção 4.1.e): Recall ≥ 0,85, Precisão ≥ 0,70, F1 ≥ 0,75, Especificidade ≥ 0,80, AUC maximizada, com antecipação a partir da Semana 5.

*Matriz de aceitação (formato de reporte):*

| Semana | Features disponíveis (exemplos) | Métrica alvo | Resultado 
|---|---|---|---
| *S4* | Talleres, *Quiz1* (+ tempos derivados) | Recall ≥ 0,80 | 70.7%
| *S8* | Talleres, *Quiz1–4*, *Parcial_1* (+ tempos) | Recall ≥ 0,85 | 96.5 
| *S12* | Acúmulo até S12 | F1 ≥ 0,75 | 96.5% 
| *S15* | Acúmulo até S15 | AUC ↑ | 99.4% 

 Relatar também *matriz de confusão* (TN, FP, FN, TP) e o *threshold* adotado por semana.

*Calibração operacional de limiar:* uso de *curvas Precision–Recall* para definir o ponto de trabalho por turma, respeitando a *capacidade de acompanhamento* do professor (human-in-the-loop).

---

### 4.5.3. Explicabilidade e transparência  
- *Global:* importância de variáveis por gain/cover, permutation importance e *summary SHAP* para evidenciar o papel de quizzes, parciais e *tempos*.  
- *Local (por aluno):* *SHAP force/waterfall* com narrativa automática (“queda em Quiz2 + tempo muito baixo no Quiz3 ↑ risco”).  
- *Equidade e governança:* auditoria de métricas por *subgrupos* (programa, STEM, gênero), exclusão de atributos sensíveis do treino, *versionamento* de artefatos e *logs* de predições.

---

### 4.5.4. Plano de contingência  
1. *Aumento de FN (perder alunos em risco):* reduzir threshold (priorizar recall), ativar *regras sentinela* (ex.: duas quedas consecutivas de nota ⇒ revisão humana).  
2. Queda geral de performance/*drift:* retreino extraordinário, validação retroativa e *rollback* para o último artefato aprovado.  
3. *Dados atrasados/incompletos:* modo *degradação* com última previsão válida + *regras heurísticas* transparentes; imputação conservadora.  
4. *Viés entre subgrupos:* revisão de features, reamostragem e *recalibração* de limiar por coorte.  
5. *Falha operacional:* serviço mantém a última previsão confirmada, registra eventos para *post-mortem* e correção.

---

### 4.5.5. Verificação das hipóteses  
- *H1 – Árvores performam melhor no tabular heterogêneo:* *Confirmada* (4.4). XGBoost selecionado.  
- *H2 – Mais informação semanal ⇒ melhor AUC/PR:* *Esperada; investigar drift se houver queda pontual.  
- *H3 – Tempos de quiz agregados ajudam recall:* *Manter* se ΔRecall>0 consistente; *remover* se ruído superar ganho.  
- *H4 – Limiar calibrado por turma melhora recall com FP controlado:* *Aceita* via PR-curve.  
- *H5 – Benefício de negócio:* *Avaliar* em piloto controlado (turmas A/B) a *redução real de reprovação* e *tempo de resposta*.

---

### 4.5.6. Operacionalização (MLOps)  
- *Ambiente:* venv dedicado, requirements.txt, seed fixa, versionamento de *modelo + preprocessador + limiar*.  
- *Monitoramento:* data/label drift (PSI/KS), latência, taxa de alertas e *fairness* por subgrupos.  
- *Ciclo de vida:* retreino *semestral* ou por degradação de métrica; testes de regressão e *validação temporal*.

---

### 4.5.7. Limitações  
- *Paradoxo de intervenção:* menos reprovações futuras reduzem casos positivos para treino; mitigar com *logging* de intervenções e desenho quase-experimental.  
- *Dependência do calendário de notas:* semanas iniciais podem exigir limiares mais conservadores.  
- *Explicações SHAP são aproximações:* *complementar* com diretrizes pedagógicas e julgamento profissional.

---

### 4.5.8. Conclusão executiva  
Diante do bom desempenho prévio de modelos de árvores, o *XGBoost* oferece o melhor equilíbrio entre *acurácia, recall priorizado, velocidade e explicabilidade* — exatamente o que o contexto educacional da *EAFIT* requer. Com calibração de limiar por capacidade, *explicações por aluno* e um plano de contingência robusto, o sistema atende às personas, fortalece as metas de *retenção* e cria base segura para *escala* a outras disciplinas e semestres.

## 5. Conclusões e Recomendações

  Em conclusão a todo o projeto, foi possível desenvolver um modelo preditivo baseado no algoritmo XGBoost, treinado com os dados acadêmicos fornecidos pela Universidad EAFIT sobre o desempenho dos alunos na disciplina de Pensamento Computacional. O modelo demonstrou excelente capacidade de transformar dados acadêmicos em insights acionáveis, permitindo prever, com até seis semanas de antecedência, quais estudantes estão em risco de reprovação. Essa previsão antecipada possibilita intervenções pedagógicas eficazes, baseadas em evidências quantitativas e não apenas em percepções subjetivas.

  O XGBoost se destacou por sua habilidade em capturar padrões complexos e não lineares, permitindo identificar relações entre variáveis que dificilmente seriam observadas manualmente. Com base nesses resultados, a EAFIT passa a dispor de uma ferramenta estratégica para reduzir as taxas de reprovação e evasão, otimizar recursos pedagógicos e reforçar seu posicionamento como referência em inovação educacional na América Latina.
 Além do modelo, será desenvolvido um dashboard interativo acompanhado de um manual de uso detalhado, permitindo que os docentes visualizem, de forma simples e intuitiva, as previsões do modelo e os principais fatores de risco identificados. O painel exibirá métricas de desempenho, alunos em risco e recomendações de ações preventivas, facilitando a tomada de decisão e o acompanhamento contínuo ao longo do semestre.

 Entre os benefícios estratégicos, destacam-se:

* Para os docentes: redução do tempo em análises manuais, decisões mais precisas e identificação das áreas de dificuldade de cada estudante para intervenções direcionadas.
* Para os estudantes: detecção precoce de riscos, acompanhamento contínuo e suporte personalizado que reduz a ansiedade e melhora o desempenho.
* Para a instituição: com o recall de 93,4%, a EAFIT pode alcançar uma melhoria significativa nas taxas de aprovação e retenção estudantil, além da otimização de recursos e do fortalecimento de sua reputação como instituição inovadora e centrada em resultados acadêmicos.

 Como recomendações formais, sugere-se que o modelo seja constantemente testado e atualizado com novos dados, garantindo a sua adaptação a mudanças no comportamento estudantil. Também é essencial promover capacitações para os professores, abordando a leitura das previsões, a interpretação das métricas e o uso ético das informações, assegurando que as decisões baseadas em dados sejam aplicadas de forma justa e estratégica.
 Por fim, recomenda-se que a EAFIT utilize este modelo e o dashboard não apenas como ferramentas de predição, mas também como instrumentos de apoio pedagógico contínuo, promovendo uma cultura de aprendizado orientado por dados e fortalecendo a missão institucional de oferecer uma educação inclusiva, inovadora e centrada no sucesso dos alunos.


## <a name="c6"></a>6. Referências
&nbsp; &nbsp; &nbsp; &nbsp;CHAPMAN, P. et al. CRISP-DM 1.0: Step-by-step data mining guide. SPSS Inc., 2000. [003]
&nbsp; &nbsp; &nbsp; &nbsp;FERNANDES, Marcelo Eloy; NUZZI, Ana Paula Eloy. Fundamentos da Lei Geral de Proteção de Dados (LGPD): uma revisão narrativa. Research, Society and Development, v. 11, n. 12, p. e310111234247-e310111234247, 2022.
&nbsp; &nbsp; &nbsp; &nbsp;REAL, Eduardo Machado; NICOLETTI, M. do C. Investigação de algoritmos sequenciais de agrupamento com pré-processamento de dados em aprendizado de máquina. Faculdade Campo Limpo Paulista. Campo Limpo Paulista, 2014.
&nbsp; &nbsp; &nbsp; &nbsp;Penprase, B. The Five Forces Reshaping Higher Education. Forbes, 23 dez. 2024. Disponível em: Forbes.com.

&nbsp; &nbsp; &nbsp; &nbsp;9 tendências do setor de educação em 2025. Knewin, [s.d.]. Disponível em: Knewin.com.

&nbsp; &nbsp; &nbsp; &nbsp;Universidad EAFIT. Informe Financiero 2024. [S.l.], 2024. Disponível em: entrenos.eafit.edu.co.

&nbsp; &nbsp; &nbsp; &nbsp;Rodríguez, Ana. Estas son las 5 mejores universidades de Medellín en 2024, según ranking internacional. Caracol, 17 set. 2024. Disponível em: Caracol.com.co.

&nbsp; &nbsp; &nbsp; &nbsp;Wikipedia. Universidad de Medellín. [S.l.], [s.d.]. Disponível em: es.wikipedia.org/wiki/Universidad_de_Medell%C3%ADn.

&nbsp; &nbsp; &nbsp; &nbsp;Universidad Pontificia Bolivariana (UPB). UPB, primera universidad privada en Antioquia en calidad de la investigación según ranking U-Sapiens 2025-1. [Medellín], 30 abr. 2025. Disponível em: upb.edu.co.

&nbsp; &nbsp; &nbsp; &nbsp;Universidad EAFIT. EAFIT es primera universidad privada de Antioquia y está en el top 10 de Colombia. [s.l.], [s.d.]. Disponível em: eafit.edu.co.

&nbsp; &nbsp; &nbsp; &nbsp;NORMAN, Don. The design of everyday things: Revised and expanded edition. Basic books, 2013.

&nbsp; &nbsp; &nbsp; &nbsp;KERZNER, Harold; SALADIS, Frank P. Project Management Workbook and PMP®/CAPM® Exam Study Guide. 12. ed. Hoboken: Wiley, 2017.

&nbsp; &nbsp; &nbsp; &nbsp;BRASIL. Lei nº 13.709, de 14 de agosto de 2018. Lei Geral de Proteção de Dados Pessoais. Disponível em: https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/L13709.htm. Acesso em: 15 ago. 2025.

## <a name="attachments"></a>Anexos


#### Análise e teste de normalidade das variáveis quantitativas.

#### a) Escreva uma afirmação a ser testada e as hipóteses (nula e alternativa) com relação ao teste estatístico de normalidade.

$$
\text{Afirmação: A variavel segue uma distribuição normal.}
$$
$$
H_o: \text{A variável segue uma distribuição normal.}
$$
$$
H_a: \text{A variável não segue uma distribuição normal.}
$$


#### b) Indique o nível de significância adotado e a sua relação com o valor de p.
$$
p < 0,05 \text{ rejeita a hipótese nula: dados não seguem uma distribuição normal.}
$$
$$
p >= 0,05\text{ não rejeita a hipótese nula: dados seguem uma distribuição normal.}
$$

#### c) Faça o teste de normalidade em três variáveis quantitativas relevantes (pode ser em Python). Indique qual teste foi utilizado. Crie uma tabela contendo essas três variáveis que foram analisadas (se possível escolher variáveis que tenham e que não tenham evidência de seguir uma distribuição normal), destacando o valor de p obtido no teste estatístico para cada uma delas e a conclusão do teste de hipótese para elas.

O teste que utilizamos foi o teste de Kolmogorov-Smirnov.

| Variável | Estatística D | p-valor | Conclusão do Teste |
|----------|---------------|---------|-------------------|
| **Calificación_Oficial** | 0.172814 | < 1e-15 (≈ 3.97e-22) | Rejeitar H₀ (não normal) |
| **Quiz1** | 0.382533 | < 1e-15 (≈ 1.35e-98) | Rejeitar H₀ (não normal) |
| **TiempoQ1** | 0.051486 | 0.0252 | Rejeitar H₀ (não normal) |

[Notebook Responsável pela análise](../notebooks/TesteDeNormalidade.ipynb)


#### d) Apresente um histograma para cada uma das três variáveis e comente se pelos histogramas é possível reforçar os resultados dos testes estatísticos de normalidade. Justifique a resposta.

Os histogramas das três variáveis mostram distribuições assimétricas, com caudas pronunciadas e ausência de formato gaussiano. Isso confirma visualmente os resultados dos testes estatísticos de normalidade, que rejeitaram a hipótese nula para todas as variáveis (p-valor < 0,05). Portanto, a análise gráfica reforça e valida a conclusão estatística de não-normalidade dos dados.

<img src="../assets/histogramas.png">

#### e) Compare a média com a mediana de cada variável e comente se os valores reforçam os resultados dos testes estatísticos de normalidade. Justifique a sua resposta.

A comparação entre média e mediana das três variáveis mostra diferenças relevantes:

- **Calificación_Oficial** 
  - Média = 4.06
  - Mediana = 4.4
- **Quiz1** 
  - Média = 4.014
  - Mediana = 5.0
- **TiempoQ1** 
  - Média = 157.17
  - Mediana = 135.0

Em todas as variáveis, a média está distante da mediana, indicando distribuições assimétricas (não simétricas). Em distribuições normais, a média e a mediana costumam ser próximas.
Essas diferenças reforçam os resultados dos testes estatísticos de normalidade (Kolmogorov-Smirnov), que rejeitaram a hipótese de normalidade para todas as variáveis. Portanto, a análise dos valores de média e mediana confirma e valida a conclusão estatística de não-normalidade dos dados.
<br>
<hr/>

## Introdução ao Escalonamento

&nbsp; &nbsp; &nbsp; &nbsp;Nesta subseção, será abordado o processo de escalonamento das variáveis quantitativas do conjunto de dados, etapa essencial para garantir que todas as variáveis sejam comparáveis e adequadamente interpretadas nos modelos analíticos. Serão apresentados os tipos de escalonamento selecionados (padronização ou normalização) para cada variável, os dados estatísticos utilizados nos cálculos, as equações aplicadas, além da análise visual por meio de histogramas antes e após o processo. Por fim, em relação as variáveis quantitativas, como foi usado anteriormente as variáveis analisadas serão: Calificación_oficial, Quiz-1 e Tempo do Quiz-1, retirados da tabela do primeiro semestre.


#### a) (Até 1 ponto) Qual tipo de escalonamento será utilizado para cada uma das três variáveis? Justifique sua resposta.

&nbsp; &nbsp; &nbsp; &nbsp;Primeiramente, para as variáveis analisadas — Quiz 1, Calificación Oficial e Tempo do Quiz 1 — será utilizado o método de normalização, visto que nenhuma delas segue uma distribuição normal, apresentando caudas mais extensas em determinados valores e contribuindo para uma maior assimetria, como observado nos histogramas apresentados anteriormente. Além disso, conforme demonstrado por meio dos cálculos realizados, a hipótese nula (H₀) foi rejeitada, reforçando que as variáveis não seguem uma distribuição normal.


#### b) (Até 0,5 ponto) Apresente os dados estatísticos que serão utilizados para os cálculos de escalonamento referentes ao conjunto de dados completo (valor máximo, valor mínimo, média e desvio padrão populacional).

&nbsp; &nbsp; &nbsp; &nbsp;Para realizar o processo de escalonamento das variáveis quantitativas selecionadas, é necessário calcular previamente os principais parâmetros estatísticos de cada uma delas. Esses valores servem como base para aplicar as técnicas de normalização e padronização, conforme definido na etapa anterior. A seguir, são apresentados os dados estatísticos referentes ao conjunto completo de dados para cada variável: valor mínimo, valor máximo, média e desvio padrão populacional.

De acordo com os valores encontrados anteriormente das variáveis:
<br>
Variável&nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp;|Valor máximo|Valor mínimo|Média|Desvio Padrão 
---|:---:|---: |---:|---:
Calificación Oficial&nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp;|5,00|0,20|4,16|0,87
Quiz-1|5,00|1,25|4,51|0,80|
Tempo Quiz-1|301,00|40,00|147,30|64,49|

<br>


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


dados = {
    'quiz1':[1.25,1.25,1.25,1.25,1.56,1.56,...], 
    'tempoQuiz1': [88,99,139,195,48,170,...],
    'Calificación_Oficial': [5.0,4.9,4.5,4.3,...]}

min_len = min(len(dados['quiz1']), len(dados['tempoQuiz1']), len(dados['Calificación_Oficial']))

dados['quiz1'] = dados['quiz1'][:min_len]
dados['tempoQuiz1'] = dados['tempoQuiz1'][:min_len]
dados['Calificación_Oficial'] = dados['Calificación_Oficial'][:min_len]
print(len(dados['quiz1']))
print(len(dados['tempoQuiz1']))
print(len(dados['Calificación_Oficial']))

df = pd.DataFrame(dados)

estatisticas = {}

for coluna in df.columns:
    estatisticas[coluna] = {
        'mínimo': df[coluna].min(),
        'máximo': df[coluna].max(),
        'média': df[coluna].mean(),
        'desvio padrão populacional': df[coluna].std(ddof=0),
    }

for var, stats in estatisticas.items():
    print(f"\nVariável: {var}")
    for nome, valor in stats.items():
        print(f"{nome}: {valor:.2f}")

```
#### c) (Até 1,5 pontos) Escreva uma equação para cada uma das variáveis, substituindo os valores constantes (valor máximo e valor mínimo para normalização; Média e desvio padrão populacional para padronização)

De acordo com os valores encontrados anteriormente das variáveis:
<br>
Variável&nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp;|Valor máximo|Valor mínimo
---|:---:|---: 
Calificación Oficial&nbsp; &nbsp; &nbsp; &nbsp;&nbsp; &nbsp; &nbsp; &nbsp;|5,00|0,20
Quiz-1|5,00|1,25
Tempo Quiz-1|301,00|40,00
<br> E a fórmula da normalização:
<br>

###  $z$ = $\dfrac{x - min(x)}{[max(x) - min(x)]}$ <br>

Aqui encontra-se as equações de cada uma das variáveis:

Variável&nbsp; &nbsp; &nbsp; &nbsp; |Fórmula normalizada
---|:---:
Calificación Oficial|$z$ = $\dfrac{x-0,20}{4,80}$ 
Tempo Quiz-1|$z$ = $\dfrac{x - 40}{ 261 }$
Quiz-1|$z$ = $\dfrac{x-1,25}{3,75}$ 
<br>
####  Para o resultado das equações basta rodar o seguinte código e baixar o seguinte arquivo:
[Variáveis Quantitativas](../assets//normalizacao.csv)

```
import pandas as pd

# Lendo o arquivo CSV
df = pd.read_csv("normalizacao.csv")

# retirando espaços em branco dos nomes das colunas
df.columns = df.columns.str.strip()

# normalizando todas as colunas numéricas
for coluna in df.select_dtypes(include='number').columns:
    x_min = df[coluna].min()
    x_max = df[coluna].max()
    df[coluna + "_normalized"] = (df[coluna] - x_min) / (x_max - x_min)

print(df)
```

#### Exemplo de saída:
<img src="../assets/variaveis-normalizadas.png"></img>

<img src="../assets/printEX.png"></img>

#### d) (Até 1 ponto) Apresente um histograma para cada uma das três variáveis e compare com os histogramas antes do processo de escalonamento.

&nbsp; &nbsp; &nbsp; &nbsp;Para avaliar os efeitos do processo de escalonamento nas variáveis quantitativas, foram gerados histogramas antes e depois da aplicação da normalização Min-Max. Essa técnica transforma os valores originais para uma escala entre 0 e 1, mantendo a forma da distribuição dos dados.
Os histogramas comparativos permitem observar que, embora os valores tenham sido reescalados, a estrutura estatística das variáveis — como a concentração de frequências, assimetrias e picos — permanece inalterada. Isso confirma que a normalização não altera o comportamento dos dados, apenas sua representação numérica.
A visualização gráfica é essencial para validar que o escalonamento foi realizado corretamente e que os dados continuam representando fielmente o padrão original, agora adaptado para uma escala comum que facilita análises comparativas e aplicações em algoritmos de aprendizado de máquina.

<img src="../assets/quiz1ESC.png"></img>
&nbsp; &nbsp; &nbsp; &nbsp;Antes do escalonamento, os dados de quiz1 apresentavam uma distribuição fortemente concentrada no valor máximo (5.0), indicando que a maioria dos participantes obteve pontuação máxima no quiz. O histograma mostra uma barra dominante nesse ponto, com poucos registros em valores intermediários ou baixos.
Após a normalização, os valores foram reescalados para o intervalo entre 0 e 1, mas a forma da distribuição permaneceu praticamente idêntica. O pico que antes estava em 5.0 agora aparece em 1.0, evidenciando que a transformação preservou a estrutura dos dados. Isso é importante para manter a integridade da análise, mesmo com os dados ajustados para uma escala comum.

<img src="../assets/tempoESC.png"></img>
&nbsp; &nbsp; &nbsp; &nbsp;Antes do escalonamento, os dados de tempoQuiz1 apresentavam uma distribuição assimétrica à direita, com muitos registros concentrados em tempos mais baixos e uma cauda longa que se estendia até valores muito altos. Isso indica que a maioria dos participantes concluiu o quiz rapidamente, enquanto poucos levaram muito tempo.
Após a normalização, os tempos foram convertidos para uma escala entre 0 e 1, o que comprimiu a amplitude dos valores sem alterar a tendência geral. O histograma continua mostrando a concentração nos tempos mais curtos (agora próximos de 0), com uma distribuição semelhante à original. A normalização facilita a comparação com outras variáveis sem distorcer o padrão de comportamento.

<img src="../assets/caliESC.png"></img>
&nbsp; &nbsp; &nbsp; &nbsp;Antes do escalonamento, os dados de Calificación Oficial também mostravam uma forte concentração em valores altos, especialmente entre 4.0 e 5.0. Isso sugere que a maioria dos participantes teve um bom desempenho oficial, com poucos registros em faixas mais baixas.
Após a normalização, os valores foram ajustados para o intervalo de 0 a 1, mantendo a mesma distribuição assimétrica à direita. O histograma mostra que os dados continuam concentrados na extremidade superior da escala, agora representada por valores próximos de 1.0. Essa preservação da forma é essencial para garantir que a análise continue representando fielmente o desempenho dos participantes.



#### e) (Até 1 ponto) Apresentar uma tabela contendo as variáveis quantitativas analisadas e os 10 primeiros registros dos dados originais de seu conjunto de dados completo e outra tabela apresentando os 10 primeiros registros dos dados escalonados.

&nbsp; &nbsp; &nbsp; &nbsp;Para ilustrar o impacto da normalização Min-Max nas variáveis `quiz1`, `tempoQuiz1` e `Calificación_Oficial`, foram selecionados os 10 primeiros registros do conjunto de dados. A normalização foi aplicada com base nos valores mínimos e máximos de cada variável, reescalando os dados para o intervalo entre 0 e 1. A seguir, são apresentadas duas tabelas: a primeira com os valores originais e a segunda com os valores normalizados.

---

#### 10 primeiros registros dos dados originais

| quiz1 | tempoQuiz1 | Calificación_Oficial |
|-------|------------|-----------------------|
| 1.25  | 88         | 5.00                  |
| 1.25  | 99         | 4.90                  |
| 1.25  | 139        | 4.50                  |
| 1.75  | 155        | 4.30                  |
| 1.56  | 48         | 4.30                  |
| 1.56  | 170        | 4.10                  |
| 1.88  | 185        | 4.00                  |
| 1.88  | 300        | 4.00                  |
| 1.88  | 48         | 3.90                  |
| 2.19  | 218        | 3.80                  |

---

#### 10 primeiros registros dos dados normalizados

| quiz1 | tempoQuiz1 | Calificación_Oficial |
|------------|------------------|----------------------------|
| 0.000000   | 0.183908         | 1.000000                   |
| 0.000000   | 0.226054         | 0.979167                   |
| 0.000000   | 0.379310         | 0.895833                   |
| 0.250000   | 0.593870         | 0.854167                   |
| 0.173333   | 0.306531         | 0.854167                   |
| 0.173333   | 0.498844         | 0.812500                   |
| 0.253333   | 0.555556         | 0.791667                   |
| 0.253333   | 0.996169         | 0.791667                   |
| 0.253333   | 0.306531         | 0.770833                   |
| 0.395556   | 0.681992         | 0.750000                   |


A normalização Min-Max aplicada às variáveis `quiz1`, `tempoQuiz1` e `Calificación_Oficial` permitiu reescalar os dados para o intervalo entre 0 e 1 sem alterar sua distribuição original. Os histogramas confirmam que o comportamento estatístico das variáveis foi preservado, garantindo que os dados continuem representando fielmente os padrões observados. Esse processo é essencial para análises comparativas e para o uso de algoritmos que exigem escalas uniformes entre variáveis.


