import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY", "").strip(),
)

modelo = os.environ.get("MODELO_AULA", "nvidia/nemotron-3.5-lightning-30b-a3b")

def chamar_llm(skill_system, prompt_usuario, temp=0.25):
    completion = client.chat.completions.create(
        model=modelo,
        messages=[
            {"role": "system", "content": skill_system},
            {"role": "user", "content": prompt_usuario},
        ],
        temperature=temp,
        max_tokens=4096,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )
    return completion.choices[0].message.content

# Carrega Skills e Dados
with open("skills/scout_olimpico.md", "r", encoding="utf-8") as f:
    skill_scout = f.read()

with open("skills/artigo_sbc_latex.md", "r", encoding="utf-8") as f:
    skill_latex = f.read()

with open("results/resumo_eda.txt", "r", encoding="utf-8") as f:
    resumo_eda = f.read()

with open("results/resumo_modelos.txt", "r", encoding="utf-8") as f:
    resumo_modelos = f.read()

with open("results/simulacoes.json", "r", encoding="utf-8") as f:
    simulacoes_json = f.read()

# ETAPA A: Arquitetura ML -> JSON -> LLM (Aula 1)
print("1/2 Executando Skill de Scout Olímpico sobre results/simulacoes.json...")
parecer_atletas = chamar_llm(
    skill_scout,
    f"Analise os seguintes resultados gerados pelo classificador de Machine Learning:\n\n{simulacoes_json}",
    temp=0.3
)

with open("results/parecer_llm_atletas.txt", "w", encoding="utf-8") as f:
    f.write(parecer_atletas)
print("Parecer técnico salvo em: results/parecer_llm_atletas.txt\n")

# ETAPA B: Geração do Artigo Científico em LaTeX (Aula 3)
contexto_dados = f"{resumo_eda}\n\n{resumo_modelos}\n\n=== PARECER INTERPRETATIVO GERADO PELA LLM (ML -> JSON -> LLM) ===\n{parecer_atletas}"

secoes = {
    "01_resumo_e_introducao": """
Gere o ambiente \\begin{resumo}...\\end{resumo} (150-200 palavras), \\begin{abstract}...\\end{abstract} e a seção \\section{Introdução} (mínimo 4 parágrafos densos), contextualizando a evolução biométrica nos Jogos Olímpicos, o desafio do desbalanceamento de classes na predição de medalhas, a arquitetura híbrida combinando Machine Learning preditivo e Modelos de Linguagem (LLM) para interpretabilidade e os objetivos do estudo.
""",
    "02_metodologia": """
Gere a seção \\section{Metodologia e Arquitetura do Sistema} (mínimo 5 parágrafos detalhados). Explique a limpeza dos 271.116 registros para 270.521, a imputação por mediana agrupada (Sport, Sex), o One-Hot Encoding das modalidades (justificando por que um modelo global foi escolhido em vez de 56 modelos isolados), o StandardScaler, o split estratificado 80/20, os três algoritmos (Regressão Logística com class_weight='balanced' e ajuste de limiar, Árvore de Decisão com max_depth=12 e SVM Linear) e a camada de interpretabilidade via LLM consumindo a saída JSON do classificador. Inclua os ambientes \\begin{figure}[ht] para figures/01_distribuicao_target.png, figures/02_altura_modalidades.png e figures/03_evolucao_biometria.png.
""",
    "03_resultados": """
Gere a seção \\section{Resultados e Discussão} (mínimo 6 parágrafos profundos). Converta TODOS os dados numéricos do contexto em tabelas LaTeX formais (Tabela 1: Comparação Treino vs. Teste dos Modelos; Tabela 2: Matrizes de Confusão; Tabela 3: Variação de Limiar; Tabela 4: Simulação de Fichas A a F; Tabela 5: Top 10 Importância de Atributos). Inclua os ambientes \\begin{figure}[ht] para figures/04_comparacao_modelos.png, figures/05_matrizes_confusao.png e figures/06_importancia_variaveis.png. Discuta criticamente o trade-off Precisão vs. Recall, a diferença entre F1 de treino e teste (overfitting), a não linearidade entre esportes e como a camada LLM traduziu as probabilidades em recomendações práticas.
""",
    "04_conclusao": """
Gere a seção \\section{Conclusão e Trabalhos Futuros} (mínimo 4 parágrafos), sintetizando os achados, apontando limitações metodológicas (ausência de variáveis técnicas, investimento nacional, esportes coletivos e o cuidado necessário com vazamento de dados na imputação pré-split) e propondo melhorias futuras (ensembles como Random Forest/XGBoost e validação cruzada).
"""
}

conteudo_final_tex = "% === CÓDIGO LATEX GERADO VIA SKILL SBC ===\n\n"

print("2/2 Executando Skill de Artigo Científico LaTeX...")
for nome_secao, instrucao in secoes.items():
    print(f" -> Gerando {nome_secao}...")
    prompt = f"Dados experimentais reais:\n{contexto_dados}\n\nTarefa:\n{instrucao}"
    texto_tex = chamar_llm(skill_latex, prompt, temp=0.2)
    conteudo_final_tex += f"\n% --- {nome_secao.upper()} ---\n" + texto_tex + "\n"

caminho_tex = "results/artigo_sbc_conteudo.tex"
with open(caminho_tex, "w", encoding="utf-8") as f:
    f.write(conteudo_final_tex)

print(f"\nConcluído! Arquivo LaTeX salvo em: {caminho_tex}")