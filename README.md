# ClaimShield Analytics — Sinistralidade Auto/Frotas, Combined Ratio SUSEP & Detecção de Fraude SIU

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Vectorized-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Seaborn & Matplotlib](https://img.shields.io/badge/Seaborn-300%20DPI%20Charts-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20SIU%20Matrix-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](./tests/test_insurtech_claims_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/claimshield-insurtech-claims-projeto/actions/workflows/ci.yml/badge.svg)](https://github.com/wendellbarbosacosta-cmyk/claimshield-insurtech-claims-projeto/actions/workflows/ci.yml)
[![PEP 8](https://img.shields.io/badge/Code%20Style-PEP%208-success?style=for-the-badge)](https://peps.python.org/pep-0008/)

> **Segmento de Mercado:** InsurTech & Seguros Automotivos / Frotas Comerciais  
> **Stack Tecnológica:** Python 3.11+ (`Pandas`, `NumPy`, `Seaborn`, `Plotly`, `Pytest`) • 100% Vetorizado & Conformidade **PEP 8**  
> **Público-Alvo:** Diretoria Atuarial (Chief Actuary), Diretoria de Sinistros (Head of Claims), Unidade de Investigações Especiais (SIU) e CFO

---

## 1. Contexto do Problema de Negócio

No mercado brasileiro de seguros automotivos e frotas comerciais, a compressão de tarifas causada por comparadores digitais somada à inflação de peças de reposição e à sofisticação de fraudes organizadas colocou o **Índice Combinado (Combined Ratio SUSEP)** acima da linha crítica de **100%**. Quando o Combined Ratio supera 100%, a seguradora perde dinheiro na operação técnica de subscrição e passa a depender exclusivamente de resultado financeiro (Selic) para não fechar no vermelho.

A **ClaimShield**, uma carteira consolidada de **66.297 apólices ativas** distribuídas em **500 clusters regionais (`CLM-8001` a `CLM-8500`)** com **R$ 261,28 milhões** em Prêmio Ganho Anual, fechou o exercício com **Combined Ratio de 100,2%** (**Loss Ratio de 73,5%** + **Despesa Comercial/Admin de 26,7%**) e **Resultado Técnico de Subscrição negativo (-R$ 428,5 mil)**.

Este projeto estrutura um pipeline completo de dados atuariais para diagnosticar exatamente onde a margem técnica é destruída e quantificar o retorno financeiro de um **Plano de Blindagem Atuarial em 3 Alavancas**.

---

## 2. Regras de Negócio & Limiares Atuariais (SUSEP / SIU)

| Regra / Indicador | Fórmula / Critério | Faixa Saudável | Faixa de Atenção | Alerta Crítico |
| :--- | :--- | :---: | :---: | :---: |
| **Loss Ratio (Sinistralidade)** | `Sinistros Ocorridos / Prêmio Ganho` | `< 60,0%` | `60,0% – 75,0%` | `> 75,0%` |
| **Combined Ratio SUSEP** | `Loss Ratio (%) + Despesa Comercial & Admin (%)` | `< 92,0%` | `92,0% – 99,9%` | `>= 100,0%` (Prejuízo Técnico) |
| **Score de Fraude SIU** | Propensão composta (0–100) | `< 35` (Baixo Risco) | `35 – 65` (Suspeita Moderada) | `> 65` (Alerta SIU) |
| **Dreno Atuarial Evitável** | `Vazamento por Fraude SIU + Custo Excedente de Oficinas` | `< 6%` dos sinistros | `6% – 14%` dos sinistros | `> 14%` dos sinistros |

---

## 3. KPIs Principais Analisados (Baseline Atual — 500 Clusters)

| Indicador Executivo | Valor Atual (Baseline) | Diagnóstico Atuarial |
| :--- | :---: | :--- |
| **Prêmio Ganho Anual** | **R$ 261,28 milhões** | 66.297 apólices ativas em 5 regiões brasileiras |
| **Sinistros Ocorridos Anuais** | **R$ 192,07 milhões** | Pressão severa em Motocicletas e Frotas Comerciais |
| **Loss Ratio Médio (Sinistralidade)** | **73,5%** | 242 clusters (48,4%) em Sinistralidade Crítica (> 75%) |
| **Combined Ratio SUSEP** | **100,2%** | Operação técnica deficitária (-R$ 428,5 mil/ano) |
| **Dreno Atuarial Evitável Total** | **R$ 30,13 milhões/ano** | R$ 19,08M Fraude SIU + R$ 11,05M Oficinas fora da rede |
| **Clusters em Alerta SIU (> 65)** | **130 clusters (26,0%)** | Alta concentração em Rio de Janeiro e Grande SP |
| **Cobertura Telemetria UBI** | **34,5% das apólices** | Gap de 65,5% sem monitoramento comportamental |
| **SLA Médio de Regulação** | **13,7 dias** | Gargalo elevado em sinistros não-referenciados |

---

## 4. Storytelling Executivo & Principais Insights Visuais

### Pergunta Crítica 1: Quais carteiras e praças estouram o Combined Ratio (> 100%) e qual o efeito da Telemetria UBI?
- **Motocicletas & Delivery Urbano** apresenta o cenário mais extremo da carteira: **Loss Ratio de 96,0%** e **Combined Ratio de 123,3%**, destruindo R$ 0,23 a cada R$ 1,00 de prêmio ganho.
- **Frota Comercial & Utilitários** concentra o maior volume absoluto de dreno evitável (**R$ 9,09 milhões/ano**) com **Combined Ratio de 104,5%** (`Loss Ratio 77,8%`).
- Geograficamente, **Rio de Janeiro Metropolitano (Combined Ratio 110,8% | Loss Ratio 83,8%)** e **Grande São Paulo (Combined Ratio 107,0% | Maior dreno absoluto: R$ 10,47M/ano)** explicam **62,0%** de todo o vazamento atuarial do portfólio.
- **Efeito Telemetria UBI:** Clusters equipados com Telemetria UBI (OBD-II / App comportamental) operam com **Loss Ratio médio de 57,9% (Combined Ratio 84,1%)**, contra **83,6% de Loss Ratio (Combined Ratio 110,6%)** nos clusters sem telemetria — uma diferença estrutural de **-25,7 p.p.** de sinistralidade.

### Pergunta Crítica 2: Quanto do dreno anual vem de Fraude SIU e da inflação de Oficinas fora da Rede Referenciada?
- O **Dreno Atuarial Evitável soma R$ 30,13 milhões/ano** (equivalente a **15,7%** de todos os sinistros ocorridos):
  - **R$ 19,08 milhões/ano (63,3%)** correspondem a **Vazamento por Fraude & Sinistros Inflados**, fortemente concentrados nos **130 clusters em Alerta SIU (Score > 65)**.
  - **R$ 11,05 milhões/ano (36,7%)** derivam de **Custo Excedente de Oficinas** fora da rede referenciada (cobertura média atual de apenas **62,5%**), com sobrepreço em peças, horas-homem de funilaria não auditadas e extensão do SLA médio para **13,7 dias**.

### Pergunta Crítica 3: Qual o ROI, Payback e impacto no Combined Ratio do Plano de Blindagem Atuarial Completa?
Simulando a ativação coordenada das 3 alavancas sobre os **457 clusters elegíveis**:
1. **Motor Antifraude SIU + Triagem Automatizada** (R$ 9.500/cluster): recupera **R$ 9,56 milhões/ano** em vazamento de fraude.
2. **Expansão de Telemetria UBI & Precificação Comportamental** (R$ 16.500/cluster): reduz sinistros em **R$ 9,98 milhões/ano** nas carteiras críticas e frotas.
3. **Padronização de Rede Referenciada Auditada & Regulação Expressa** (R$ 8.500/cluster): captura **R$ 6,59 milhões/ano** em eficiência de reparo e derruba o SLA médio de **13,7 para 9,3 dias** (**-4,4 dias**).

- **Economia Total Projetada:** **R$ 26,13 milhões/ano**
- **Investimento Ano 1 (CAPEX + OPEX):** **R$ 12,15 milhões**
- **Ganho Líquido no Ano 1:** **+R$ 13,98 milhões**
- **Impacto Técnico:** **Loss Ratio cai de 73,5% para 63,5% (-10,0 p.p.)** e **Combined Ratio SUSEP recua de 100,2% para 90,2%**, virando o Resultado Técnico de Subscrição de **-R$ 0,43 milhão** para **+R$ 25,70 milhões/ano**.
- **Payback & Retorno:** **5,6 meses** | **ROI Ano 1 de 2,15x**.

---

## 5. Relatórios Visuais & Como Executar Localmente

### Ranking de Combined Ratio SUSEP por Carteira
![Combined Ratio SUSEP por Carteira](./relatorios_insurtech_claims/01_combined_ratio_por_carteira.png)

### Impacto da Telemetria UBI e Alerta SIU na Sinistralidade (Loss Ratio)
![Telemetria UBI vs Loss Ratio](./relatorios_insurtech_claims/02_telemetria_ubi_vs_loss_ratio.png)

> 📊 **Painel Interativo SIU:** Abra [`03_matriz_fraude_siu_interativa.html`](./relatorios_insurtech_claims/03_matriz_fraude_siu_interativa.html) no navegador para explorar o gráfico de dispersão Plotly Dark (*Score de Fraude SIU × Combined Ratio SUSEP*, dimensionado pelo *Dreno Atuarial Anual em R$*).

### Passo a Passo para Execução Local

```bash
# 1. Clonar o repositório dedicado
git clone https://github.com/wendellbarbosacosta-cmyk/claimshield-insurtech-claims-projeto.git
cd claimshield-insurtech-claims-projeto

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Executar a suíte completa de testes unitários (10 testes atuariais)
pytest -v

# 4. Executar o pipeline analítico (gera gráficos Seaborn 300 DPI e matriz Plotly HTML)
python pipeline_insurtech_claims_analytics.py
```

Artefatos gerados em `relatorios_insurtech_claims/`:
- `01_combined_ratio_por_carteira.png` — Ranking de Combined Ratio SUSEP ponderado por prêmio ganho por carteira (300 DPI).
- `02_telemetria_ubi_vs_loss_ratio.png` — Distribuição comparativa de Sinistralidade com vs. sem Telemetria UBI por tier de fraude SIU (300 DPI).
- `03_matriz_fraude_siu_interativa.html` — Matriz interativa Plotly Dark (Score SIU × Combined Ratio × Dreno Atuarial R$).

---

## 6. Próximos Passos (Fase 2 — Evolução do Produto de Dados)

1. **Visão Computacional para Perícia Automática de Sinistros:** Treinar modelos de detecção de avarias em fotos enviadas pelo segurado no app para estimar orçamento em segundos, detectar reutilização de imagens (fraude recorrente) e liberar pequenos reparos em SLA < 24h.
2. **Graph Machine Learning (Redes de Fraude SIU):** Construir grafos ligando CPF/CNPJ, placas, oficinas recorrentes, guinchos, testemunhas e despachantes para identificar quadrilhas organizadas de colisão simulada antes da liquidação do sinistro.
3. **Precificação Dinâmica GLM/GBM & Telemetria em Tempo Real:** Substituir tabelas estáticas de renovação por modelos atuariais Generalized Linear Models / Gradient Boosting alimentados por eventos de frenagem brusca, horário de circulação e zonas de risco de roubo/furto via streaming.
4. **Orquestração Automática de Rede Referenciada (API de Peças):** Integrar o sistema de regulação diretamente a marketplaces de peças OEM/certificadas e agenda de oficinas credenciadas com auditoria automática de desvio de orçamento (> 8% acima da tabela).

---

## Autor

**Wendell Barbosa**  
Senior Data Analyst & Analytics Engineer  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)

---

## Auditoria e Certificação Técnica (16/12/2026)

- **Vetorização & Arquitetura:** Substituição integral de loops em Python (`iterrows` e geração linha a linha) por operações vetorizadas NumPy/Pandas (`np.select`, `np.where`, máscaras booleanas seguras com `.astype(bool)`), configuração imutável via `@dataclass(frozen=True)` e backend headless `matplotlib.use("Agg")` com proteção UTF-8 em `stdout`.
- **Consistência Atuarial SUSEP:** Alinhamento do cálculo de despesas administrativas no ranking por carteira para média **ponderada pelo prêmio ganho anual** (consistente com os KPIs executivos e regra contábil SUSEP).
- **Qualidade & CI/CD:** Suíte de **10 testes unitários** validados com **Pytest** e pipeline de Integração Contínua automatizado via **GitHub Actions** em repositório dedicado.
