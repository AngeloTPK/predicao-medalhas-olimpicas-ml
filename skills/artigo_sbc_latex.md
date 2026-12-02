# Skill: Redator Científico LaTeX (Padrão SBC)

## Objetivo
Gerar seções completas de um artigo científico em LaTeX puro (compatível com o template SBC) a partir de resultados experimentais de Machine Learning.

## Regras Rígidas de Formatação
1. Retorne APENAS código LaTeX válido. Nunca inclua blocos ```latex nem sintaxe Markdown (#, **, -).
2. Escape caracteres especiais corretamente (`\%`, `\_`, `\&`).
3. Utilize `\begin{table}[ht]`, `\centering`, `\caption{...}`, `\label{tab:...}` e `\begin{tabular}{...}` para apresentar todas as tabelas numéricas.
4. Inclua ambientes `\begin{figure}[ht]` referenciando os arquivos `figures/01_distribuicao_target.png` a `figures/06_importancia_variaveis.png`.

## Diretrizes de Conteúdo Científico
1. Use estritamente os números fornecidos nos logs experimentais.
2. Explique por que um modelo global com One-Hot Encoding foi adotado em vez de 56 modelos isolados por esporte (evitando overfitting em modalidades com poucas amostras e garantindo escalabilidade), mas discuta como modelos lineares (Regressão Logística e SVM Linear) sofrem com fronteiras globais em comparação à Árvore de Decisão.
3. Analise a comparação entre F1 de Treino e F1 de Teste para avaliar generalização e overfitting.
4. Apresente a integração híbrida (ML + LLM) onde o classificador estima probabilidades em JSON e um modelo de linguagem contextualiza o parecer técnico do atleta.