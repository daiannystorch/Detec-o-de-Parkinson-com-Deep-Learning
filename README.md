<div align="center">

# 🧠 Detecção de Parkinson com Deep MLP

**Classificação de Parkinson a partir de biomarcadores de voz usando Redes Neurais Profundas, com experimentos de profundidade rastreados no MLflow.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SEU_USUARIO/SEU_REPO/blob/main/notebooks/parkinson_mlp.ipynb)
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
- 📊 **Rastreabilidade total:** parâmetros, métricas por fold, curvas de loss, gráficos comparativos e modelo final registrados no MLflow.
- ⚖️ **Tratamento de desbalanceamento:** `pos_weight` na função de perda e métricas robustas (ROC-AUC, F1, recall, acurácia balanceada).
- ☁️ **Pronto para Colab:** roda em CPU em poucos minutos (o dataset tem apenas 195 amostras).

---

## 📂 Dataset

[**Parkinson's Dataset (UCI Machine Learning Repository)**](https://archive.ics.uci.edu/dataset/174/parkinsons) — gravações de voz de 31 pessoas, sendo 23 com Parkinson.

| Característica | Valor |
|---|---|
| Amostras (gravações) | 195 |
| Pessoas | 31 (≈ 6 gravações por pessoa) |
| Atributos | 22 medidas acústicas |
| Alvo | `status` — `1` = Parkinson, `0` = saudável |
| Distribuição | ≈ 75% Parkinson / 25% saudável |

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
    H --> I[Comparação entre<br/>profundidades]
    I --> J[Refit do melhor<br/>modelo + registro]
```

### Arquitetura

Cada camada oculta é composta por:

```
Linear(width) → BatchNorm1d → ReLU → Dropout
```

seguida de uma camada de saída com 1 neurônio (logit) e `BCEWithLogitsLoss`. A **única variável alterada entre os experimentos é `n_hidden`**; largura, dropout, otimizador e demais hiperparâmetros permanecem fixos.

### Decisões de projeto

| Decisão | Motivo |
|---|---|
| **CV agrupada por paciente** (`StratifiedGroupKFold`) | Cada pessoa tem ~6 gravações. Misturá-las entre treino e teste infla as métricas por vazamento. |
| **Scaler ajustado só no treino** | Evita vazamento de estatísticas do teste. |
| **`pos_weight` na loss** | Compensa o desbalanceamento (~75% positivos). |
| **Early stopping** (validação interna agrupada) | Reduz overfitting, relevante em um dataset pequeno. |
| **Otimizador AdamW** + weight decay | Regularização adicional. |
| **Múltiplas métricas** | Acurácia isolada engana em dados desbalanceados. |

---

## 🚀 Como executar

### ☁️ Google Colab

```python
!git clone [https://github.com/daiannystorch/Detec-o-de-Parkinson-com-Deep-Learning.git]
%cd Detec-o-de-Parkinson-com-Deep-Learning
!pip install -q -r requirements.txt
!python parkinson_mlp.py --depths 1 2 3 4 5 6
```

### 💻 Localmente

```bash
git clone [https://github.com/daiannystorch/Detec-o-de-Parkinson-com-Deep-Learning.git]
cd Detec-o-de-Parkinson-com-Deep-Learning
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python parkinson_mlp.py
```

### ⚙️ Parâmetros da linha de comando

| Argumento | Padrão | Descrição |
|---|---|---|
| `--depths` | `1 2 3 4 5 6` | Profundidades (nº de camadas ocultas) a testar |
| `--width` | `64` | Neurônios por camada oculta |
| `--dropout` | `0.3` | Taxa de dropout |
| `--lr` | `1e-3` | Taxa de aprendizado |
| `--weight-decay` | `1e-3` | Regularização L2 do AdamW |
| `--batch-size` | `16` | Tamanho do batch |
| `--epochs` | `300` | Máximo de épocas |
| `--patience` | `30` | Paciência do early stopping |
| `--folds` | `5` | Nº de folds da validação cruzada |
| `--seed` | `42` | Semente de reprodutibilidade |
| `--data-path` | — | CSV local (opcional, evita download) |
| `--experiment-name` | `parkinson-deep-mlp` | Nome do experimento no MLflow |
| `--tracking-uri` | `sqlite:///mlflow.db` | Backend de tracking do MLflow |

**Exemplo:** comparar redes mais profundas e largas

```bash
python parkinson_mlp.py --depths 1 2 4 8 --width 128 --dropout 0.2 --experiment-name parkinson-largo
```

---

## 📈 Rastreamento com MLflow

Todos os experimentos são organizados em runs aninhados:

```
parkinson-deep-mlp
├── depth_1
│   ├── depth_1_fold_0 … depth_1_fold_4
├── depth_2
│   └── …
├── …
└── comparison_and_final_model
```

| Run | O que é registrado |
|---|---|
| `depth_N` (pai) | Hiperparâmetros, nº de parâmetros, média e desvio de cada métrica (`cv_*_mean` / `cv_*_std`), curvas de loss, métricas por fold |
| `depth_N_fold_K` (filho) | Métricas de teste do fold, melhor época, loss de treino e validação por época |
| `comparison_and_final_model` | Tabela e gráfico comparando profundidades, melhor profundidade, scaler e modelo final (`mlflow.pytorch`) |

### Abrindo a interface

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# acesse http://localhost:5000
```

<details>
<summary><b>☁️ Abrindo a UI do MLflow dentro do Colab (ngrok)</b></summary>

```python
from pyngrok import ngrok
import subprocess

ngrok.set_auth_token("SEU_TOKEN_NGROK")  # gratuito em ngrok.com
subprocess.Popen(["mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", "--port", "5000"])
print(ngrok.connect(5000))
```

</details>

> 💡 Na UI, selecione os runs `depth_*` e clique em **Compare** para ver as profundidades lado a lado.

---

## 🏆 Resultados

> Preencha a tabela com a saída do script (média ± desvio na validação cruzada agrupada).

| Camadas ocultas | Parâmetros | ROC-AUC | F1 | Recall | Acc. balanceada |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | — | — | — | — | — |
| 2 | — | — | — | — | — |
| 3 | — | — | — | — | — |
| 4 | — | — | — | — | — |
| 5 | — | — | — | — | — |
| 6 | — | — | — | — | — |

**Melhor configuração:** `—` camada(s) oculta(s)

<!-- Após rodar, exporte o gráfico do MLflow (artefato comparacao_profundidade.png) para docs/ e descomente: -->
<!-- ![Comparação de profundidade](docs/comparacao_profundidade.png) -->

### Análise

*Resuma aqui as conclusões: a partir de qual profundidade o desempenho estabiliza ou piora, relação entre nº de parâmetros e overfitting, e o impacto do tamanho reduzido do dataset.*

---

## 🗂 Estrutura do repositório

```
.
├── parkinson_mlp.py        # pipeline completo: dados, modelo, experimentos, MLflow
├── requirements.txt
├── README.md
├── notebooks/              # notebook para o Colab
├── docs/                   # imagens e gráficos exportados
└── .gitignore              # mlflow.db, mlruns/, mlartifacts/, __pycache__/
```

---

## ⚠️ Limitações

- **Dataset pequeno** (195 gravações, 31 pessoas): as métricas têm alta variância entre folds.
- A seleção do melhor modelo e o relato da métrica usam a **mesma validação cruzada**, o que torna a estimativa levemente otimista. Para uma avaliação final limpa, reserve um conjunto de teste por pessoa.
- Este projeto tem **fins educacionais e de pesquisa**. **Não é uma ferramenta de diagnóstico médico.**



## 📄 Licença

Distribuído sob a licença MIT. Veja [`LICENSE`](LICENSE). O dataset pertence ao UCI Machine Learning Repository e segue os termos da sua fonte.

---

<div align="center">

Feito com 🧠 + ☕ por Daianny em [https://github.com/daiannystorch/Detec-o-de-Parkinson-com-Deep-Learning]

</div>
