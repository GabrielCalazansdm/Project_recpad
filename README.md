# Project_recpad — Predição de evasão com um modelo híbrido

Comparação de classificadores para predição de **evasão/risco** em 10 bases de dados,
com destaque para o **EvolveDTree**, um modelo híbrido (K-means + algoritmo genético +
árvore de decisão). Os resultados são organizados para aplicação do teste de
hipótese de **Friedman–Nemenyi**.

## Requisitos da disciplina

- Projeto com até três integrantes.
- 10 bases de dados.
- Modelos para comparação, sendo pelo menos um híbrido.
- Teste de hipótese (Friedman–Nemenyi ou ANOVA–Tukey).
- Sem relatório: apenas uma apresentação do modelo, com figura da arquitetura do
  sistema híbrido (sem ferramentas de geração de imagem).

## Estrutura

```
main.py              # baixa e padroniza as 10 bases em datasets_evasao/
run_experiments.py   # validação cruzada de todos os modelos -> results/
stats_tests.py       # Friedman + Nemenyi e diagramas de CD -> results/stats/
knn_elbow.py         # curvas do método do cotovelo do KNN -> results_tuned/elbow/
feature_importance.py # PCA + importância supervisionada das colunas -> results/importance/
utils.py             # salvamento dos CSVs e utilitários
bases/               # um módulo por base: NAME, load() (baixa) e preproc() (transforma)
  encoding.py        # auxiliares das funções *_inline (binário 0/1, ordinal, one-hot)
models/
  __init__.py        # registro dos modelos e hiperparâmetros
  evolve_dtree.py    # modelo híbrido EvolveDTree
  tuning.py          # ajuste de hiperparâmetros (KNN pelo cotovelo + busca aleatória)
  preprocessing.py   # pré-processamento comum (imputação, z-score, one-hot)
```

## Instalação

Python 3.9+.

```powershell
pip install -r requirements.txt
```

As bases do Kaggle são baixadas com `kagglehub`. Algumas podem exigir login: configure
suas credenciais do Kaggle (`kaggle.json` ou as variáveis `KAGGLE_USERNAME` e
`KAGGLE_KEY`) antes de rodar.

## Uso

### 1. Gerar as bases

```powershell
python main.py
```

Para gerar só algumas bases, passe os números:

```powershell
python main.py 1 3 10
```

Cada base é salva em `datasets_evasao/<nome>.csv` com uma coluna binária `target`
(1 = evasão/risco).

### 2. Rodar os experimentos

```powershell
python run_experiments.py
```

Opções:

| Opção | Descrição |
|---|---|
| `--models EvolveDTree KNN` | roda só os modelos indicados |
| `--datasets 01 03` | roda só as bases cujo nome começa com esses prefixos |
| `--folds 10` | número de partições da validação cruzada (padrão 10) |
| `--seed 42` | semente aleatória |
| `--n-jobs -1` | avalia a população do GA em paralelo |
| `--quick` | GA reduzido, para testes rápidos |
| `--tuned` | ajusta os hiperparâmetros dentro de cada partição (ver abaixo) e salva em `results_tuned/` |
| `--n-iter 20` | combinações da busca aleatória de LogReg, MLP e DNN |
| `--evolve-iter 6` | combinações da busca do EvolveDTree |
| `--feature-selection` | redução de dimensionalidade: `none` (padrão), `pca`, `mi` ou `mi+pca` (ver abaixo) |
| `--pca-variance 0.95` | fração da variância mantida pelo PCA |
| `--mi-percentile 50` | % das colunas mantidas pela seleção por informação mútua |
| `--results-dir` | pasta de saída (padrão `results[_tuned][_<seleção>]/`) |

Teste rápido:

```powershell
python run_experiments.py --quick --folds 3
```

A execução é **retomável**: partições já registradas em `results/folds.csv` são puladas
se o script for interrompido e rodado de novo.

### Saídas (`results/`)

- `folds.csv`: uma linha por base × modelo × partição, com as métricas e o tempo de treino.
- `summary.csv`: média e desvio padrão por base × modelo.
- `matrix_<métrica>.csv`: bases nas linhas e modelos nas colunas. É a entrada do teste
  de Friedman–Nemenyi.
- `models/<base>/<modelo>_fold<NN>.joblib`: cada modelo treinado, salvo logo após o
  treino. O arquivo guarda o pipeline completo (pré-processamento + modelo), então
  aceita os dados brutos da base:

  ```python
  import joblib
  pipe = joblib.load("results/models/01_uci_higher_ed_dropout/EvolveDTree_fold00.joblib")
  pipe.predict(X)            # X: DataFrame com as colunas da base, sem 'target'
  pipe[-1].support_          # EvolveDTree: atributos selecionados pelo GA
  ```

  Para carregar o EvolveDTree, rode o código a partir da raiz do projeto, porque o
  pacote `models` precisa ser importável.

Métricas: F1, AUC-PR, ROC-AUC, acurácia balanceada e acurácia. As AUCs usam a
probabilidade da classe positiva; na SVM, que é treinada sem `probability=True` para
evitar a calibração interna (cara em bases grandes), usam a pontuação de
`decision_function`. Por isso, a SVM salva em `results/models/` não tem `predict_proba`.

## Bases de dados

| # | Base | Fonte | Definição de `target` = 1 |
|---|---|---|---|
| 01 | Predict Students' Dropout and Academic Success | UCI (ID 697) | `Target == "Dropout"` |
| 02 | OULAD (agregada por aluno) | Kaggle | `final_result == "Withdrawn"` |
| 03 | Student Performance — Matemática | UCI 320 / OpenML 42352 | nota final `G3 < 10` |
| 04 | Student Performance — Português | UCI 320 / OpenML 42351 | nota final `G3 < 10` |
| 05 | Higher Education Students Performance Evaluation | UCI (ID 856) | nota ≤ 1 |
| 06 | xAPI-Edu-Data | Kaggle | `Class == "L"` (baixo desempenho) |
| 07 | Students' Adaptability Level in Online Education | Kaggle | `Adaptivity Level == "Low"` |
| 08 | Student Dropout Prediction Dataset | Kaggle | coluna de evasão detectada automaticamente |
| 09 | StudentDropoutDataset — Universitat Politècnica de València (ano de 2018) | Zenodo 17239943 | `abandono_hash == "A"` (evasão) |
| 10 | Student Performance on an Entrance Examination (Assam, Índia) | UCI (ID 582) | `Performance == "Average"` (faixa mais baixa no exame) |

As bases 09 e 10 substituíram duas bases de churn de clientes (Telco, OpenML 42178, e
bancária, OpenML 43390), para o conjunto ficar só com dados educacionais. A base 10, como as
bases 03, 04 e 06, tem como alvo o risco de baixo desempenho, não a evasão.

A base 09 é baixada do Zenodo (`dataset_2018_hash.zip`, 11,9 MB, conferido pelo MD5) e
guardada em `~/.cache/project_recpad/upv/`. Os dados brutos têm uma linha por disciplina
cursada, e o `preproc` agrega tudo em uma linha por aluno (20.233 alunos, 7,1% de evasão).

Cada módulo em `bases/` traz, logo no início, o link para a descrição oficial da base e
um bloco "Dataset information / Dataset columns" com a origem, o tamanho, a citação e o
significado de cada coluna e de cada código. Além disso, separa o download do tratamento:

- `load()` baixa a base bruta e devolve `preproc(bruta)`;
- `preproc(bruta)` concentra todas as transformações da base: cria o alvo binário
  `target`, remove identificadores e colunas que vazariam a resposta (como `G1`/`G2`/`G3`)
  e converte tipos. Não faz download, então pode ser aplicada a uma cópia local da base.
  Na OULAD, recebe um dicionário com as quatro tabelas brutas (`TABLES`).

```python
from bases import b01_uci_dropout
df = b01_uci_dropout.preproc(pd.read_csv("minha_copia.csv"))
```

O pré-processamento comum aos modelos (imputação, z-score, one-hot) não fica aqui: ele
está em `models/preprocessing.py` e é ajustado dentro de cada partição.

## Modelos

Os hiperparâmetros são fixos (sem busca) e iguais em todas as bases, para que a
comparação estatística seja feita nas mesmas condições. Todos usam o mesmo
pré-processamento, ajustado só no treino de cada partição (sem vazamento):

- numéricas: imputação pela mediana + padronização (z-score);
- categóricas: imputação pela moda + one-hot.

| Modelo | Configuração |
|---|---|
| **EvolveDTree** (híbrido) | K-means + GA + árvore de decisão (detalhes abaixo) |
| MLP | 1 camada oculta de 100 neurônios, ReLU |
| DNN | camadas (256, 128, 64), Adam, L2 = 1e-3, batch 128, parada antecipada |
| KNN | k = 5 |
| LogReg | regressão logística |
| SVM | kernel RBF, `C = 1`, `gamma = "scale"` |

### EvolveDTree

Baseado em Santos et al., *"EvolveDTree: Analyzing Student Dropout in Universities"*,
IWSSIP 2020. O modelo combina três componentes:

1. **K-means (não supervisionado)**: agrupa os alunos do treino em clusters. Os rótulos
   cluster × classe estratificam as partições internas, para que cada uma represente
   todos os perfis de aluno.
2. **Algoritmo genético (evolutivo)**: cada indivíduo é uma máscara binária de atributos
   mais dois genes de hiperparâmetros da árvore (`max_depth` e `min_samples_leaf`).
   O fitness é o F1 médio nas partições internas, com uma pequena penalidade pelo número
   de atributos. Seleção por torneio, cruzamento uniforme, mutação por bit, elitismo e
   parada por paciência.
3. **Árvore de decisão (supervisionado)**: classificador final, treinado com os
   atributos e hiperparâmetros do melhor indivíduo.

```
 treino ──► K-means ──► estratos cluster × classe ──► partições internas
                                                          │
                     ┌────────────────────────────────────┘
                     ▼
        GA: população de [máscara de atributos | max_depth | min_samples_leaf]
            fitness = F1 médio da árvore nas partições − penalidade
                     │
                     ▼  melhor indivíduo
        Árvore de decisão final (atributos + hiperparâmetros escolhidos)
```

Diferenças em relação ao artigo, para uma comparação justa:

- O K-means atua só dentro do treino; a avaliação externa usa a mesma validação cruzada
  estratificada dos outros modelos (o artigo usa 9 clusters para treino e 1 para teste).
- O fitness padrão é F1 em vez de acurácia, mais adequado a bases desbalanceadas
  (configurável em `fitness_metric`).
- O GA é implementado em NumPy, sem depender do DEAP.

Principais parâmetros (padrão): `n_clusters=10`, `population_size=30`,
`n_generations=25`, `crossover_rate=0.8`, `tournament_size=3`, `elitism=2`,
`inner_folds=3`, `feature_penalty=0.01`, `patience=8`.

Após o `fit`, o modelo expõe `support_` (atributos selecionados), `best_params_`,
`best_fitness_`, `history_` (fitness por geração), `tree_` e `kmeans_`.

## Redução de dimensionalidade (PCA e informação mútua)

Com `--feature-selection`, um passo de redução entra no pipeline entre o
pré-processamento e o modelo. Ele é ajustado só no treino de cada fold, como o
restante do pipeline, então não há vazamento.

| Opção | O que faz |
|---|---|
| `none` | usa todas as colunas (padrão) |
| `pca` | PCA com os componentes que explicam `--pca-variance` da variância (95%) |
| `mi` | mantém as `--mi-percentile` % colunas (50%) com maior informação mútua com o alvo |
| `mi+pca` | seleção por informação mútua e, depois, PCA sobre as colunas mantidas |

```powershell
python run_experiments.py --feature-selection mi+pca --n-jobs -1
python stats_tests.py --results-dir "results_mi+pca"
```

As saídas vão para `results_<seleção>/` (ou `results_tuned_<seleção>/` com `--tuned`), e o
`folds.csv` ganha a coluna `n_features_before_reduction`. A coluna `n_features_total`
passa a mostrar quantas colunas chegaram ao modelo.

- **A informação mútua escolhe colunas reais**, então o GA do EvolveDTree continua
  selecionando atributos interpretáveis. Ela avalia uma coluna por vez, então não remove
  colunas redundantes entre si.
- **O PCA combina as colunas.** Ele concentra a informação redundante, mas o modelo passa a
  receber componentes, e a seleção do GA deixa de corresponder a colunas da base.
- No modo `--tuned`, a redução usa os valores fixos de `--pca-variance` e
  `--mi-percentile`. Só os hiperparâmetros dos modelos entram na busca.

## Ajuste de hiperparâmetros

Por padrão os modelos usam hiperparâmetros fixos. Com `--tuned`, eles são escolhidos
**dentro do treino de cada partição externa**, por validação cruzada interna
(validação cruzada aninhada). Assim, os dados de teste nunca participam da escolha,
e os folds externos são os mesmos da execução sem ajuste.

```powershell
python run_experiments.py --tuned --n-jobs -1
python stats_tests.py --results-dir results_tuned
```

| Modelo | Como é ajustado | Espaço de busca |
|---|---|---|
| KNN | **método do cotovelo** na curva erro (1 − acurácia balanceada) × k para cada distância, com CV interna de 5 partições; fica a distância com menor erro no cotovelo | k ímpar de 1 a 51; distância euclidiana, Manhattan, Chebyshev ou cosseno |
| LogReg | busca aleatória, 20 combinações, F1, CV interna de 3 partições | `C` ∈ [1e-3, 1e2] (log), L1/L2, `class_weight` None/balanced |
| MLP | idem | camada oculta 50/100/200, ReLU/tanh, `alpha` ∈ [1e-5, 1e-1], taxa de aprendizado ∈ [1e-4, 1e-2] |
| SVM | idem | kernel RBF, `C` ∈ [1e-2, 1e2] (log), `gamma` ∈ [1e-4, 1] (log), `class_weight` None/balanced |
| DNN | idem | 4 arquiteturas de 3 a 4 camadas, `alpha` ∈ [1e-5, 1e-2], taxa ∈ [1e-4, 3e-3], batch 64/128/256 |
| EvolveDTree | busca aleatória, 6 combinações (cada uma roda um GA) | `n_clusters` 5/10/15/20, `feature_penalty` 0–0,05, `crossover_rate` 0,6/0,8/0,9, `class_weight` None/balanced |

O GA do EvolveDTree já escolhe `max_depth` e `min_samples_leaf` da árvore, então a
busca ajusta os parâmetros do próprio híbrido. Os hiperparâmetros escolhidos em cada
partição ficam na coluna `best_params` de `results_tuned/folds.csv`.

### Método do cotovelo (KNN)

Para cada k, o erro é estimado por validação cruzada. O k escolhido é o ponto da curva
mais distante da reta que liga o primeiro ao último ponto (Kneedle): a partir dali,
aumentar k quase não reduz o erro. Se a curva não cai, ou seja, se o erro só aumenta
com k, não há cotovelo e o método usa o k de menor erro.

O erro é 1 − acurácia balanceada (a média do acerto em cada classe), para que os erros na
classe de evasão, que é a minoritária, pesem tanto quanto os da outra classe. Com
1 − acurácia, o cotovelo tendia a escolher k maiores, que favorecem a classe majoritária.
O critério antigo continua disponível em `ElbowKNN(criterion="accuracy")`.

A curva é calculada para quatro distâncias: euclidiana, Manhattan, Chebyshev e cosseno.
Cada uma tem o seu cotovelo, e o KNN final usa a distância com o menor erro no próprio
cotovelo. Para não repetir o cálculo para cada k, os vizinhos de cada partição interna são
buscados uma vez, com o maior k, e os valores menores reaproveitam essa busca. O
resultado é idêntico ao do `KNeighborsClassifier`.

Para gerar as figuras das curvas para a apresentação:

```powershell
python knn_elbow.py
```

Saídas em `results_tuned/elbow/`: `elbow_<base>.png`, `elbow_all.png` (todas as bases
em uma grade) e `elbow_k.csv`. As figuras usam a base inteira e servem só para ilustrar
o método. Na avaliação, o cotovelo é recalculado no treino de cada partição.

## Importância das colunas

[feature_importance.py](feature_importance.py) analisa quais colunas de cada base
importam, combinando quatro visões:

| Visão | O que mede |
|---|---|
| PCA | componentes para 90%/95% da variância e peso de cada coluna neles (redundância; não olha o alvo) |
| Informação mútua | relação de cada coluna, sozinha, com o alvo |
| Permutação (floresta aleatória) | queda de AUC-PR em 25% dos dados separados ao embaralhar a coluna |
| Seleção pelo GA | fração dos folds em que o GA do EvolveDTree manteve a coluna (modelos de `results/models/`) |

As colunas do one-hot do pipeline são somadas de volta à coluna original, e o ranking de
consenso é a média dos ranks das três visões supervisionadas.

```powershell
python feature_importance.py
python feature_importance.py --fresh 01   # base 01 refeita pelo preproc atual
```

Saídas em `results/importance/`: `<base>/importance.csv`, `<base>/pca_variance.png`,
`<base>/top_features.png` e `summary.csv`. A análise usa a base inteira e serve para
entender os dados. Para remover colunas nos experimentos, a seleção precisa acontecer
dentro de cada partição (como faz o GA), senão a avaliação fica otimista.

## Teste de hipótese

O teste fica em um script separado, [stats_tests.py](stats_tests.py), que lê os
arquivos `results/matrix_<métrica>.csv` gerados por `run_experiments.py`:

```powershell
python stats_tests.py
```

Opções: `--metrics f1 auc_pr` (padrão: todas), `--alpha 0.05`, `--results-dir results`
e `--no-plot`.

Procedimento (Demšar, 2006):

1. Em cada base, os modelos são ranqueados pela métrica (1 = melhor; empates recebem o
   rank médio).
2. **Friedman** testa H0: todos os modelos têm o mesmo rank médio. O script mostra o
   qui-quadrado e a correção de Iman–Davenport (F).
3. Se H0 é rejeitada, o pós-teste de **Nemenyi** compara todos os pares. Dois modelos
   diferem significativamente quando a diferença dos ranks médios passa da diferença
   crítica `CD = q_α · sqrt(k(k+1) / 6N)`.

Saídas em `results/stats/`:

- `friedman_summary.csv`: estatísticas, p-valores, CD e melhor modelo de cada métrica.
- `ranks_<métrica>.csv`: rank de cada modelo em cada base, com o rank médio na última linha.
- `nemenyi_pvalues_<métrica>.csv`: p-valores do Nemenyi entre os pares de modelos.
- `cd_<métrica>.png`: diagrama de diferença crítica. As barras ligam os modelos sem
  diferença significativa, e a figura pode ir direto para a apresentação.
