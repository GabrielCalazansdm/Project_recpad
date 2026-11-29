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
utils.py             # salvamento dos CSVs e utilitários
bases/               # um módulo por base (NAME + load() -> DataFrame com 'target')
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
| `--results-dir` | pasta de saída (padrão `results/` ou `results_tuned/`) |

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
| 09 | Telco Customer Churn | OpenML 42178 | `Churn == "Yes"` |
| 10 | Bank Customer Churn | OpenML 43390 | `Exited == 1` |

As bases 09 e 10 são de churn de clientes, um problema análogo à evasão, e servem para
avaliar os modelos fora do domínio educacional.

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
| KNN | **método do cotovelo** na curva erro (1 − acurácia) × k, com CV interna de 5 partições | k ímpar de 1 a 51 |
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

Para gerar as figuras das curvas para a apresentação:

```powershell
python knn_elbow.py
```

Saídas em `results_tuned/elbow/`: `elbow_<base>.png`, `elbow_all.png` (todas as bases
em uma grade) e `elbow_k.csv`. As figuras usam a base inteira e servem só para ilustrar
o método. Na avaliação, o cotovelo é recalculado no treino de cada partição.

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
