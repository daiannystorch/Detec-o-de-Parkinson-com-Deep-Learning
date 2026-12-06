
[readme_do_projeto.md](https://github.com/user-attachments/files/35949607/readme_do_projeto.md)
<div align="center">

# 🧠 Detecção de Parkinson com Deep MLP

**Classificação de Parkinson a partir de biomarcadores de voz usando Redes Neurais Profundas, com experimentos de profundidade rastreados no MLflow.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1kYyo7gBRb9Jox-XMw1WCEZrdx6psrrfX)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Visão geral](#-visão-geral) •
[Dataset](#-dataset) •
[Metodologia](#-metodologia) •
[Como executar](#-como-executar) •
[MLflow](#-rastreamento-com-mlflow) •
[Resultados](#-resultados) •
[Estrutura](#-estrutura-do-repositório)

</div>

---

## 📌 Visão geral

Este projeto implementa um sistema de **detecção de Parkinson** com uma **Deep MLP** em **PyTorch**, treinada sobre o dataset *Parkinson's* do repositório UCI. O objetivo central é **investigar como a profundidade da rede (número de camadas ocultas) afeta o desempenho**, mantendo cada experimento totalmente reprodutível e comparável por meio do **MLflow**.

**Destaques**

- 🔬 **Experimentos de profundidade:** de 1 a N camadas ocultas, configuráveis por linha de comando.
- 🧪 **Validação rigorosa:** validação cruzada **agrupada por paciente** para evitar vazamento de dados.
- 📊 **Rastreabilidade total:** parâmetros, métricas por fold, curvas de loss, gráficos comparativos, pesos (`.pt`), scaler e modelo final registrados no MLflow.
- ⚖️ **Tratamento de desbalanceamento:** `pos_weight` na função de perda e seleção do melhor modelo orientada ao **F1-Score médio** (equilibrando Precisão e Recall para reduzir falsos negativos).
- ☁️ **Pronto para Colab:** roda em CPU em poucos minutos (o dataset tem apenas 195 amostras) com exportação automatizada dos artefatos.

---

## 📂 Dataset

[**Parkinson's Dataset (UCI Machine Learning Repository)**](https://archive.ics.uci.edu/dataset/174/parkinsons) — gravações de voz de 32 pessoas, sendo a maioria com Parkinson.

| Característica | Valor |
|---|---|
| Amostras (gravações) | 195 |
| Pessoas | 32 ($\approx 6$ gravações por pessoa) |
| Atributos | 22 medidas acústicas |
| Alvo | `status` — `1` = Parkinson, `0` = saudável |
| Distribuição | $\approx 75.4\%$ Parkinson / $24.6\%$ saudável |

<details>
<summary><b>📋 Atributos acústicos utilizados (clique para expandir)</b></summary>

| Grupo | Atributos |
|---|---|
| Frequência fundamental | `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)` |
| Jitter (variação de frequência) | `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` |
| Shimmer (variação de amplitude) | `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA` |
| Ruído / tonalidade | `NHR`, `HNR` |
| Medidas não lineares | `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE` |

</details>

> **Citação:** Little, M. A. et al. *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection.* BioMedical Engineering OnLine, 2007.

---

## 🧭 Metodologia

```mermaid
flowchart LR
    A[Dataset UCI] --> B[Agrupar por paciente]
    B --> C[StratifiedGroupKFold<br/>5 folds]
    C --> D[StandardScaler<br/>ajustado só no treino]
    D --> E[Deep MLP<br/>N camadas ocultas]
    E --> F[Early stopping<br/>validação interna]
    F --> G[Métricas no fold de teste]
    G --> H[(MLflow)]
    H --> I[Comparação entre<br/>profundidades via F1]
    I --> J[Refit do melhor<br/>modelo + registro]
```

### Arquitetura

Cada camada oculta é composta por:

$$
\text{Linear}(\text{width}) \to \text{BatchNorm1d} \to \text{ReLU} \to \text{Dropout}
$$

seguida de uma camada de saída com 1 neurônio (logit) e `BCEWithLogitsLoss`. A única variável alterada entre os experimentos é `n_hidden`; largura, dropout, otimizador e demais hiperparâmetros permanecem fixos.

### Decisões de projeto

| Decisão | Motivo |
|---|---|
| CV agrupada por paciente (`StratifiedGroupKFold`) | Cada pessoa tem ~6 gravações. Misturá-las entre treino e teste infla as métricas por vazamento. |
| Scaler ajustado só no treino | Evita vazamento de estatísticas do conjunto de teste. |
| `pos_weight` na loss | Compensa o desbalanceamento (~75% positivos). |
| Seleção pelo `cv_f1_mean` | Em triagem médica, falsos negativos são críticos; o F1 equilibra Precisão e Recall melhor que acurácia ou ROC-AUC isolados. |
| Early stopping (validação interna agrupada) | Reduz overfitting, relevante em um dataset pequeno. |
| Otimizador `AdamW` + `weight_decay` | Regularização adicional nos pesos da rede. |

---

## 🚀 Como executar

### ☁️ Google Colab (Recomendado)

1. Clique no botão **Open In Colab** no topo deste README.
2. *(Opcional)* Para sincronizar os artefatos automaticamente com o GitHub, adicione um segredo chamado `GITHUB_TOKEN` na aba **Secrets** (ícone de chave na barra lateral esquerda do Colab).
3. No menu superior, clique em **Ambiente de execução → Reiniciar sessão e executar tudo**.

### 💻 Execução Local

```bash
git clone https://github.com/daiannystorch/Detec-o-de-Parkinson-com-Deep-Learning.git
cd Detec-o-de-Parkinson-com-Deep-Learning
pip install -q -U packaging mlflow ucimlrepo "pyarrow>=21.0.0" torch scikit-learn pandas numpy matplotlib joblib
```

### ⚙️ Parâmetros da linha de comando

| Argumento | Padrão | Descrição |
|---|---|---|
| `--depths` | `1 2 3 4 5 6` | Profundidades a testar |
| `--width` | `64` | Neurônios por camada oculta |
| `--dropout` | `0.3` | Taxa de dropout |
| `--lr` | `1e-3` | Taxa de aprendizado |
| `--weight-decay` | `1e-3` | Regularização L2 do AdamW |
| `--batch-size` | `16` | Tamanho do batch |
| `--epochs` | `300` | Máximo de épocas |
| `--patience` | `30` | Paciência do early stopping |
| `--folds` | `5` | Nº de folds da validação cruzada |
| `--seed` | `42` | Semente de reprodutibilidade |
| `--data-path` | — | CSV local (opcional) |
| `--experiment-name` | `parkinson-deep-mlp` | Nome do experimento no MLflow |

---

## 📈 Rastreamento com MLflow

Todos os experimentos são organizados em *runs* aninhados (um *run* pai por profundidade e *runs* filhos por fold) em um banco local `mlflow.db`. O *run* final (`comparison_and_final_model`) salva o modelo PyTorch, os pesos puros (`best_model_weights.pt`), o `scaler.joblib`, a tabela resumo e o gráfico comparativo.

Para visualizar a interface do MLflow localmente:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# acesse http://localhost:5000
```

No Google Colab, a interface é carregada diretamente em um IFrame e também disponibilizada via link de proxy reverso na porta `5000`.

---

## 🏆 Resultados

Resumo dos experimentos avaliando diferentes profundidades (média $\pm$ desvio na validação cruzada agrupada de 5 folds):

| Camadas ocultas | Parâmetros | ROC-AUC | F1 | Recall | Acc. balanceada |
|---|---|---|---|---|---|
| 1 | 1.665 | 0.874 ± 0.112 | 0.770 | 0.682 | 0.723 |
| 2 | 5.953 | **0.883 ± 0.129** | 0.718 | 0.626 | 0.704 |
| **3** | **10.241** | **0.874 ± 0.109** | **0.795** | **0.838** | **0.704** |
| 4 | 14.529 | 0.827 ± 0.143 | 0.660 | 0.617 | 0.685 |
| 5 | 18.817 | 0.845 ± 0.137 | 0.760 | 0.687 | 0.729 |
| 6 | 23.105 | 0.840 ± 0.142 | 0.778 | 0.730 | **0.735** |

**Melhor configuração:** **3 camadas ocultas** (melhor F1-Score e Recall, com menor variância de ROC-AUC).

### Análise

Observou-se que o modelo atinge seu melhor compromisso entre Precisão e Recall com **3 camadas ocultas** (`F1 = 0.795`, `Recall = 0.838`). Redes muito rasas (1 camada) não extraem padrões suficientes, enquanto redes mais profundas (4 a 6 camadas) sofrem com maior instabilidade e variância na generalização devido à pouca quantidade de dados disponíveis (195 amostras), o que facilita o *overfitting*.

---

## 🗂 Estrutura do repositório

```text
.
├── artefatos/
│   ├── best_model_weights.pt       # Pesos (state_dict) do melhor modelo PyTorch
│   ├── comparacao_profundidade.png # Gráfico comparativo de desempenho x profundidade
│   ├── model/                      # Modelo empacotado no formato MLflow PyTorch
│   ├── resumo_experimentos.csv     # Métricas consolidadas da validação cruzada
│   └── scaler.joblib               # StandardScaler ajustado para inferência
├── Detecção_de_Parkinson_com_Deep_Learning.ipynb # Notebook executável (Colab/Jupyter)
└── README.md
```

---

## ⚠️ Limitações

- Dataset pequeno (195 gravações, 32 pessoas): as métricas apresentam variância elevada entre folds.
- Este projeto tem fins educacionais e de pesquisa. **Não é uma ferramenta de diagnóstico médico.**

---

## 📄 Licença

Distribuído sob a licença MIT. O dataset pertence ao UCI Machine Learning Repository.

---

<div align="center">
Feito com 🧠 + ☕ por <b>Daianny Storch</b>
</div>
