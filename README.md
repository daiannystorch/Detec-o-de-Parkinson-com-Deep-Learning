<div align="center">

# 🧠 Detecção de Parkinson com Deep MLP

**Classificação de Parkinson a partir de biomarcadores de voz usando Redes Neurais Profundas, com experimentos de profundidade rastreados no MLflow.**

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
- 📊 **Rastreabilidade total:** parâmetros, métricas por fold, curvas de loss, gráficos comparativos e modelo final registrados no MLflow.
- ⚖️ **Tratamento de desbalanceamento:** `pos_weight` na função de perda e métricas robustas (ROC-AUC, F1, recall, acurácia balanceada).
- ☁️ **Pronto para Colab:** roda em CPU em poucos minutos (o dataset tem apenas 195 amostras).

---

## 📂 Dataset

[**Parkinson's Dataset (UCI Machine Learning Repository)**](https://archive.ics.uci.edu/dataset/174/parkinsons) — gravações de voz de 32 pessoas, sendo a maioria com Parkinson.

| Característica | Valor |
|---|---|
| Amostras (gravações) | 195 |
| Pessoas | 32 (≈ 6 gravações por pessoa) |
| Atributos | 22 medidas acústicas |
| Alvo | `status` — `1` = Parkinson, `0` = saudável |
| Distribuição | ≈ 75.4% Parkinson / 24.6% saudável |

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
Arquitetura
Cada camada oculta é composta por:

Linear(width) → BatchNorm1d → ReLU → Dropout
seguida de uma camada de saída com 1 neurônio (logit) e BCEWithLogitsLoss. A única variável alterada entre os experimentos é n_hidden; largura, dropout, otimizador e demais hiperparâmetros permanecem fixos.

Decisões de projeto
Decisão	Motivo
CV agrupada por paciente (StratifiedGroupKFold)	Cada pessoa tem ~6 gravações. Misturá-las entre treino e teste infla as métricas por vazamento.
Scaler ajustado só no treino	Evita vazamento de estatísticas do teste.
pos_weight na loss	Compensa o desbalanceamento (~75% positivos).
Early stopping (validação interna agrupada)	Reduz overfitting, relevante em um dataset pequeno.
Otimizador AdamW + weight decay	Regularização adicional.
Múltiplas métricas	Acurácia isolada engana em dados desbalanceados.
🚀 Como executar
☁️ Google Colab ou Local
git clone https://github.com/daiannystorch/Detec-o-de-Parkinson-com-Deep-Learning.git
cd Detec-o-de-Parkinson-com-Deep-Learning
pip install -q -r requirements.txt
python parkinson_mlp.py --depths 1 2 3 4 5 6
⚙️ Parâmetros da linha de comando
Argumento	Padrão	Descrição
--depths	1 2 3 4 5 6	Profundidades a testar
--width	64	Neurônios por camada oculta
--dropout	0.3	Taxa de dropout
--lr	1e-3	Taxa de aprendizado
--weight-decay	1e-3	Regularização L2 do AdamW
--batch-size	16	Tamanho do batch
--epochs	300	Máximo de épocas
--patience	30	Paciência do early stopping
--folds	5	Nº de folds da validação cruzada
--seed	42	Semente de reprodutibilidade
--data-path	—	CSV local (opcional)
--experiment-name	parkinson-deep-mlp	Nome do experimento no MLflow
📈 Rastreamento com MLflow
Todos os experimentos são organizados em runs aninhados. Para visualizar a interface do MLflow:

mlflow ui --backend-store-uri sqlite:///mlflow.db
# acesse http://localhost:5000
🏆 Resultados
Resumo dos experimentos avaliando diferentes profundidades (média ± desvio na validação cruzada agrupada de 5 folds):

Camadas ocultas	Parâmetros	ROC-AUC	F1	Recall	Acc. balanceada
1	1665	0.874 ± 0.112	0.770	0.682	0.723
2	5953	0.883 ± 0.129	0.718	0.626	0.704
3	10241	0.874 ± 0.109	0.795	0.838	0.704
4	14529	0.827 ± 0.143	0.660	0.617	0.685
5	18817	0.845 ± 0.137	0.760	0.687	0.729
6	23105	0.840 ± 0.142	0.778	0.730	0.735
Melhor configuração: 3 camadas ocultas (Melhor F1-Score e Recall).

Análise
Observou-se que o modelo atinge seu melhor compromisso entre Precisão e Recall com 3 camadas ocultas. Redes muito rasas (1 camada) não extraem padrões suficientes, enquanto redes mais profundas (4 a 6 camadas) sofrem com a instabilidade e variância na generalização, possivelmente devido à pouca quantidade de dados disponíveis (195 amostras), o que facilita o overfitting.

🗂 Estrutura do repositório
.
├── artefatos/              # pesos do melhor modelo, scaler, gráficos e tabelas
├── README.md
└── Detecção_de_Parkinson_com_Deep_Learning.ipynb # Notebook executável
⚠️ Limitações
Dataset pequeno (195 gravações, 32 pessoas): as métricas têm alta variância entre folds.
Este projeto tem fins educacionais e de pesquisa. Não é uma ferramenta de diagnóstico médico.
📄 Licença
Distribuído sob a licença MIT. O dataset pertence ao UCI Machine Learning Repository.

Feito com 🧠 + ☕ por Daianny Storch | [redacted link]
