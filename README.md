# Predição de Potencial Olímpico: Análise Biométrica e Arquitetura Híbrida (ML + LLM)

Projeto desenvolvido para a disciplina de **Ciência de Dados e Sistemas Inteligentes** (IFSP — Campus Caraguatatuba). O sistema analisa 120 anos de história dos Jogos Olímpicos modernos para investigar a correlação entre atributos biométricos (idade, altura, peso e sexo) e a conquista de medalhas por modalidade, combinando classificadores de **Machine Learning** com **Modelos de Linguagem (LLMs) guiados por Skills** para interpretação técnica e geração de relatório científico.

## Integrantes
* **Angelo Gabriel Machado Gonçalves de Souza** — Prontuário: `CG3035123`
* **Thiago Cruz Carvalho** — Prontuário: `CG3035719`

---

## Estrutura do Projeto

```text
predicao-medalhas-olimpicas-ml/
├── data/
│   ├── raw/                  # Dataset bruto do Kaggle (athlete_events.csv)
│   └── processed/            # Base tratada gerada pela Etapa 1 (olympics_clean.csv)
├── results/
│   ├── figures/              # Gráficos exportados em 300 DPI para o artigo
│   ├── resumo_eda.txt        # Estatísticas da análise exploratória
│   ├── resumo_modelos.txt    # Métricas (Treino vs. Teste), matrizes e limiares
│   ├── simulacoes.json       # Saída estruturada do ML para consumo da LLM
│   ├── parecer_llm_atletas.txt   # Análise interpretativa gerada via Skill Scout
│   └── artigo_sbc_conteudo.tex   # Seções do artigo geradas em LaTeX (padrão SBC)
├── skills/
│   ├── scout_olimpico.md     # Skill de interpretação biométrica (ML -> JSON -> LLM)
│   └── artigo_sbc_latex.md   # Skill de redação acadêmica em LaTeX SBC
├── src/
│   ├── 01_eda.py             # Limpeza, imputação por mediana e gráficos exploratórios
│   ├── 02_modelagem.py       # Pipeline Scikit-Learn, avaliação e exportação JSON
│   └── 03_gerar_relatorio.py # Integração com API NVIDIA Nemotron + execução das Skills
├── .env.sample               # Modelo de variáveis de ambiente
├── requirements.txt          # Dependências Python do projeto
└── README.md
```

---

## Comandos apos clone

```
python -m venv venv
venv\Scripts\activate
```

```
python3 -m venv venv
source venv/bin/activate
```

``` 
pip install -r requirements.txt
```

## Abaixe o dataset e configure o arquivo dotenv

Acesse o dataset 120 years of Olympic history: athletes and results no Kaggle.

```
data/raw/athlete_events.csv
```

NVIDIA_API_KEY=sua_chave_nvapi_aqui
MODELO_AULA=nvidia/nemotron-3.5-lightning-30b-a3b


## Executar o pipeline me ordem

### Etapa 1: Limpeza dos dados, tratamento de nulos e Análise Exploratória (EDA)
python src/01_eda.py

### Etapa 2: Treinamento dos modelos (Regressão Logística, Árvore e SVM), métricas e JSON
python src/02_modelagem.py

### Etapa 3: Interpretação dos resultados via LLM (Skills) e geração do artigo LaTeX
python src/03_gerar_relatorio.py