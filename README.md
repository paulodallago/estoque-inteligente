# Sistema Multiagente para Priorização de Reposição de Estoque e Alocação de Orçamento

Projeto em Python desenvolvido para resolver o problema de **priorização de reposição de estoque e alocação de orçamento de compras** em supermercado/varejo, integrando Análise Exploratória de Dados (EDA), Classificação Zero-Shot (Hugging Face), integração com API externa (API-Futebol), Otimização por Algoritmo Genético (NumPy) e orquestração multiagente (CrewAI + modelo local `Qwen/Qwen2.5-1.5B-Instruct`).

---

## 1. Estrutura de Diretórios

```text
ProjetoIA/
├── data/
│   ├── Grocery_Inventory_and_Sales_Dataset.csv   # Base principal (Kaggle)
│   └── ocorrencias_loja.csv                      # 18 relatos operacionais em português
├── outputs/
│   ├── charts/
│   │   ├── giro_e_vendas_por_categoria.png
│   │   ├── produtos_abaixo_reorder_por_categoria.png
│   │   ├── dispersao_estoque_vs_giro.png
│   │   └── convergencia_ag.png
│   ├── produtos_candidatos.csv                   # Itens filtrados para atenção/reposição
│   ├── ocorrencias_classificadas.csv             # Relatos com classe e confiança da IA
│   ├── nlp_scores.csv                            # Fatores de ajuste NLP por produto/categoria
│   ├── football_boost.json                       # Resultado da consulta à API-Futebol
│   ├── cesta_otimizada.csv                       # Cesta final selecionada pelo AG
│   └── plano_reposicao_final.md                  # Relatório executivo consolidado
├── src/
│   ├── __init__.py
│   ├── eda.py                                    # Limpeza, métricas e gráficos de EDA
│   ├── nlp_classifier.py                         # Zero-shot Hugging Face (mDeBERTa-v3)
│   ├── football_api.py                           # Integração API-Futebol (Grêmio/Inter)
│   ├── genetic_optimizer.py                      # Algoritmo Genético em NumPy puro
│   └── crew_pipeline.py                          # Equipe de 4 agentes CrewAI
├── main.py                                       # Ponto de entrada configurado pelo ambiente
├── requirements.txt
├── .env.example
├── proposta.md
└── README.md
```

---

## 2. Arquitetura do Pipeline

1. **EDA e Candidatos (`src/eda.py`):**
   - Padroniza `Catagory` para `Category` (removendo registros sem categoria), converte `Unit_Price` para `float`, converte datas e calcula `Reorder_Cost = Reorder_Quantity * Unit_Price`, `Stock_Deficit` e `Days_To_Expiration` (em relação a `REFERENCE_DATE`, padrão `2025-02-24`).
   - Gera os 3 gráficos em `outputs/charts/` e exporta `outputs/produtos_candidatos.csv` filtrando itens não descontinuados com `Stock_Quantity <= Reorder_Level` (298 candidatos de 990 registros).

2. **Classificação de Relatos Operacionais (`src/nlp_classifier.py`):**
   - Utiliza `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` via `transformers` (CPU ou GPU automática, priorizando cache local quando disponível).
   - Classifica cada relato de `data/ocorrencias_loja.csv` em `Ruptura / Alta Demanda`, `Problema de Qualidade / Fornecedor` ou `Baixa Saída / Excesso`, gerando `Fator_NLP` por produto e por categoria em `outputs/nlp_scores.csv`.

3. **Integração Esportiva (`src/football_api.py`):**
   - Consulta a API-Futebol usando `API_BASE_URL` (padrão `https://api.api-futebol.com.br/v1`) e `API_FUTEBOL_TOKEN` (Bearer) para localizar os IDs de **Grêmio** e **Internacional** e verificar próximas partidas dentro da janela configurada.
   - Em datas próximas a jogos, aplica fator de priorização (`1.45x`) sobre produtos contendo `beer`/`cerveja`; como `Grocery_Inventory_and_Sales_Dataset.csv` não possui itens de cerveja, aplica o boost sobre a categoria `Beverages`. Quando `API_FUTEBOL_TOKEN` não está definido, mantém o fator neutro (`1.0`) e registra o status explicitamente.

4. **Algoritmo Genético (`src/genetic_optimizer.py`):**
   - Cromossomo binário `[0, 1]` em NumPy puro representando a decisão de compra de cada produto candidato.
   - Maximiza a prioridade composta (`Criticidade_Base * Fator_NLP * Fator_Futebol * Penalidade_Validade`), aplicando penalidade severa quando ultrapassa `ORCAMENTO_MAX` (padrão `15000.00`) ou `CAPACIDADE_MAX_UNIDADES` (padrão `1500`).
   - Operadores: seleção por torneio, cruzamento de um ponto, mutação bit-flip e elitismo.
   - Salva `outputs/charts/convergencia_ag.png` e compara a cesta ótima contra um baseline guloso ingênuo.

5. **Sistema Multiagente CrewAI (`src/crew_pipeline.py`):**
   - **Analista de Estoque e Calendário Esportivo:** executa `eda_tool` e `football_api_tool`.
   - **Especialista em Relatos Operacionais (IA):** executa `nlp_classifier_tool`.
   - **Otimizador de Compras (AG):** executa `genetic_optimizer_tool`.
   - **Gerente de Suprimentos:** consolida os resultados reais das etapas anteriores em `outputs/plano_reposicao_final.md`.

---

## 3. Instalação e Configuração

Crie e ative o ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure as variáveis de ambiente copiando `.env.example` para `.env`:

```env
API_FUTEBOL_TOKEN=seu_token_api_futebol_aqui
API_BASE_URL=https://api.api-futebol.com.br/v1
ORCAMENTO_MAX=15000.00
CAPACIDADE_MAX_UNIDADES=1500
JANELA_JOGOS=5
REFERENCE_DATE=2025-02-24
REPORT_OUTPUT_PATH=outputs/plano_reposicao_final.md
LOCAL_HF_LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
```

---

## 4. Execução

O pipeline sempre executa com CrewAI. Ajuste os valores em `.env` e execute:

```powershell
python main.py
```

---

## 5. Exemplo de Resultado de Referência

No dataset de referência (`990` registros, `298` candidatos ativos/em espera abaixo do `Reorder_Level`, demanda total de `$ 89,802.69` / `15.865` unidades), usando `ORCAMENTO_MAX = 15000.00` e `CAPACIDADE_MAX_UNIDADES = 1500`:

- **Classificação NLP (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` em CPU):** `18` relatos analisados (`9` Ruptura / Alta Demanda, `8` Baixa Saída / Excesso, `1` Problema de Qualidade / Fornecedor).
- **Algoritmo Genético:** selecionou **58 itens**, custo total de **$ 10,352.14**, **1.472 unidades**, prioridade composta total de **125.4192** (dentro de todas as restrições).
- **Baseline Guloso:** selecionou **36 itens**, custo total de **$ 7,083.70**, **1.500 unidades**, prioridade composta total de **70.5698**.
- **Ganho do AG sobre o baseline guloso:** **+77.72%**.

O relatório completo gerado pode ser consultado em `outputs/plano_reposicao_final.md`.

---

## 6. Limitações e Pontos de Atenção

- **Ausência de cerveja no dataset:** O CSV público do Kaggle contém apenas cafés e chás na categoria `Beverages`; por isso o boost de jogos de Grêmio e Internacional recai sobre `Beverages` como proxy quando não há itens com `beer`/`cerveja`.
- **Datas históricas do dataset:** Todas as datas de `Grocery_Inventory_and_Sales_Dataset.csv` estão entre `2024-02-25` e `2025-02-24`. O projeto utiliza `REFERENCE_DATE=2025-02-24` por padrão para preservar o sinal relativo de validade.
- **LLM local e API externa:** O CrewAI utiliza o modelo indicado em `LOCAL_HF_LLM_MODEL` (padrão `Qwen/Qwen2.5-1.5B-Instruct`) via `transformers`, sem necessidade de token Hugging Face; na primeira execução, os pesos são baixados. A consulta ao calendário real de jogos exige `API_FUTEBOL_TOKEN`; sem esse token, o módulo mantém o fator esportivo neutro (`1.0`).
- **Classificação zero-shot:** Modelos NLI genéricos podem confundir relatos específicos de logística/qualidade com baixa saída dependendo da formulação da frase, devendo atuar como sinal complementar e não regra absoluta.
