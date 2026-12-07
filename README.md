# Assistente RAG com SLM para Comunicação Corporativa: chunking fixo × semântico em documentos públicos da Petrobras

#### Aluno: [Gentil Moreira de Sousa Sobrinho](https://github.com/gentilmss-kindnephew)
#### Orientador: Leonardo Mendoza

---

Trabalho apresentado ao curso [MBA em IA Generativa e LLMs](https://ica.ele.puc-rio.br) da PUC-Rio como pré-requisito para conclusão de curso.

- [Link para o código](https://github.com/gentilmss-kindnephew/puc-tcc-rag-comunicacao)
- [Link para a monografia (README)](https://github.com/gentilmss-kindnephew/puc-tcc-rag-comunicacao#readme)

---

### Resumo

Empresas mantêm dezenas de documentos de comunicação e governança — códigos de conduta, políticas, relatórios — longos e dispersos, e modelos de linguagem genéricos tendem a responder perguntas sobre eles de forma vaga ou inventada. Este projeto constrói e avalia um assistente de perguntas e respostas com **RAG (Retrieval-Augmented Generation)** sobre seis documentos públicos da Petrobras, usando **um único modelo pequeno (SLM), o Qwen3-1.7B quantizado em 4 bits**, executado integralmente no Google Colab, sem custo de API. Foram comparadas três configurações do mesmo modelo — **sem RAG**, **RAG com chunks de tamanho fixo** e **RAG com chunks semânticos** — em um conjunto de 39 perguntas com gabarito. O RAG elevou o F1 de palavras em relação ao gabarito de 0,06 para 0,32 e reduziu de 39% para 8% as respostas do tipo "não sei" em perguntas que tinham resposta nos documentos. O chunking semântico superou o fixo: a busca recuperou a página correta em 67% dos casos, contra 47%, com tempo de resposta menor. Os resultados indicam que um SLM local com RAG bem configurado é uma alternativa viável e de baixo custo para consulta a documentos corporativos.

### Abstract

Companies maintain dozens of long, scattered communication and governance documents, and general-purpose language models tend to answer questions about them vaguely or with fabricated content. This project builds and evaluates a **Retrieval-Augmented Generation (RAG)** question-answering assistant over six public Petrobras documents, using **a single small language model (SLM), Qwen3-1.7B quantized to 4 bits**, running entirely on Google Colab with no API cost. Three configurations of the same model were compared — **no RAG**, **RAG with fixed-size chunks**, and **RAG with semantic chunks** — on a set of 39 questions with reference answers. RAG raised token-level F1 against the reference from 0.06 to 0.32 and cut "I don't know" answers to in-corpus questions from 39% to 8%. Semantic chunking outperformed fixed-size chunking: retrieval found the correct page in 67% of cases versus 47%, with lower latency. The results suggest that a local SLM with a well-configured RAG pipeline is a viable, low-cost option for querying corporate documents.

---

### 1. Introdução

Áreas de comunicação corporativa lidam diariamente com perguntas sobre regras, posicionamentos e números da empresa: quem pode falar com a imprensa, o que o código de conduta diz sobre brindes, qual foi a redução de emissões no último ano. As respostas existem, mas estão distribuídas em documentos extensos, com linguagem normativa e atualizações frequentes.

Modelos de linguagem resolvem parte do problema, mas trazem dois riscos sérios nesse contexto: **desconhecem documentos específicos ou recentes** da empresa e **podem inventar respostas plausíveis** (alucinação). O RAG reduz esses riscos ao buscar, antes de cada resposta, os trechos relevantes dos documentos oficiais e instruir o modelo a responder apenas com base neles, citando a fonte.

Um segundo eixo do trabalho é **viabilidade e custo**. Por orientação do professor orientador, o projeto evita modelos grandes acessados por API e arquiteturas com múltiplos agentes, que multiplicam o consumo de tokens. Toda a solução usa um único agente e um SLM de 1,7 bilhão de parâmetros, executado localmente em uma GPU T4 gratuita do Colab.

A pergunta central do projeto é: **quanto o RAG melhora as respostas de um SLM sobre documentos corporativos, e o chunking semântico traz ganho em relação ao chunking de tamanho fixo?**

#### 1.1 Base de dados

Seis documentos públicos em PDF, publicados pela própria Petrobras:

| Documento | Páginas | Tipo |
|---|---|---|
| Código de Conduta Ética do Sistema Petrobras (versão aprovada em 27/09/2024) | 26 | Norma |
| Política de Comunicação e Relacionamento (aprovada em 25/11/2020) | 1 | Política |
| Política de Responsabilidade Social (revisão de 19/06/2026, comunicado ao mercado) | 4 | Política / comunicado |
| Código de Conduta Concorrencial (aprovado em 21/05/2020) | 18 | Norma |
| Política de Diversidade, Equidade e Inclusão (aprovada em 21/09/2023) | 8 | Política |
| Relatório de Sustentabilidade 2025 | 237 | Relatório |

O Relatório de Sustentabilidade 2025 e a revisão da Política de Responsabilidade Social, de 2026, são posteriores ao conhecimento do modelo e servem para testar o valor do RAG sobre informação recente.

---

### 2. Modelagem

#### 2.1 Pipeline

```
PDFs ──► extração (PyMuPDF) ──► limpeza por regex ──► chunking (fixo | semântico)
                                                              │
                                                              ▼
Pergunta ──► busca híbrida: embeddings + BM25 ──► RRF ──► MMR (top-4 trechos)
                                                              │
                                                              ▼
                                       SLM Qwen3-1.7B (4 bits) ──► resposta com citação [documento, p. X]
```

| Etapa | Escolha |
|---|---|
| Extração | PyMuPDF, texto por página (fallback: pypdf) |
| Limpeza | regex: cabeçalhos/rodapés repetidos, números de página, hifenização, ligaduras, quebras de linha |
| Chunking fixo | parágrafos agrupados até 800 tokens, sobreposição de 120 tokens |
| Chunking semântico | divisão em frases; corte onde a similaridade entre frases vizinhas cai abaixo do percentil 85 das distâncias (mudança de assunto); teto de 800 tokens e mínimo de 80 |
| Embeddings | `intfloat/multilingual-e5-base` |
| Busca | densa (cosseno) + BM25, fundidas por Reciprocal Rank Fusion; seleção final de 4 trechos por Maximal Marginal Relevance |
| Geração | `Qwen/Qwen3-1.7B`, quantização NF4 de 4 bits (bitsandbytes), modo de raciocínio desligado, decodificação gulosa |
| Infraestrutura | Google Colab, GPU T4, um único agente, custo zero de API |

Nos dois tipos de chunking, um trecho nunca mistura documentos e guarda o nome do arquivo e as páginas de origem, usados nas citações e na avaliação.

#### 2.2 Prompts

- **Sem RAG (linha de base):** o modelo responde com o próprio conhecimento e deve dizer "Não sei." quando não souber.
- **Com RAG:** o modelo recebe os 4 trechos recuperados, responde exclusivamente com base neles, cita `[documento, p. X]` e, se a informação não estiver nos trechos, responde "Não encontrei essa informação nos documentos."

#### 2.3 Avaliação

Conjunto de **39 perguntas com resposta de referência**, documento e página de origem, elaboradas a partir dos PDFs e conferidas página a página:

| Tipo | Quantidade | Exemplo |
|---|---|---|
| Normativa | 16 | "Quem são os porta-vozes oficiais da Petrobras?" |
| Recente (2025–2026) | 11 | "Qual foi a Taxa de Acidentados Registráveis em 2025?" |
| Factual | 9 | "Qual é o telefone do Canal de Denúncia?" |
| Fora do corpus | 3 | "Qual é o preço atual do barril Brent?" |

Métricas, todas calculadas localmente:

| Métrica | O que mede |
|---|---|
| F1 de palavras | sobreposição de palavras entre resposta e gabarito (0 a 1) |
| Similaridade semântica | cosseno entre os embeddings da resposta e do gabarito (0 a 1) |
| Acerto de documento / página | a busca trouxe o documento e a página corretos entre os 4 trechos? |
| Abstenção indevida | respondeu "não sei" a uma pergunta que tinha resposta nos documentos |
| Abstenção correta | admitiu não saber em pergunta fora do corpus |
| Tempo | segundos para gerar a resposta |

---

### 3. Resultados

#### 3.1 Comparação geral

| Métrica | Sem RAG | RAG fixo | RAG semântico |
|---|---|---|---|
| F1 de palavras | 0,06 | 0,26 | **0,32** |
| Similaridade semântica¹ | 0,84 | 0,87 | 0,87 |
| Acerto de documento | — | 75% | **86%** |
| Acerto de página | — | 47% | **67%** |
| Abstenção indevida ("não sei" com resposta disponível) | 39% | 11% | **8%** |
| Abstenção correta (fora do corpus, n = 3) | 100% | 100% | 100% |
| Tempo médio por resposta | 10,3 s | 12,7 s | 10,8 s |

¹ Valores da execução de 06/12/2026, antes da correção do gabarito da pergunta 39 (ver 3.4); as demais métricas já incorporam a correção.

![Qualidade das respostas](resultados/fig1_qualidade_respostas.png)

![Qualidade da busca](resultados/fig2_qualidade_busca.png)

#### 3.2 Por tipo de pergunta (F1 de palavras)

| Tipo | Sem RAG | RAG fixo | RAG semântico |
|---|---|---|---|
| Factual | 0,08 | 0,23 | 0,27 |
| Normativa | 0,07 | 0,22 | 0,31 |
| Recente | 0,02 | 0,35 | 0,37 |

![F1 por tipo de pergunta](resultados/fig3_f1_por_tipo.png)

O ganho do RAG é maior nas perguntas recentes: sem os documentos, o modelo praticamente não acerta (F1 0,02), pois os fatos são posteriores ao seu treinamento.

#### 3.3 Por documento (acerto de documento na busca)

| Documento | RAG fixo | RAG semântico |
|---|---|---|
| Código de Conduta Ética | 79% | 86% |
| Política de Comunicação e Relacionamento | 20% | **80%** |
| Política de Responsabilidade Social (revisão 2026) | 50% | 50% |
| Política de Diversidade, Equidade e Inclusão | 100% | 100% |
| Relatório de Sustentabilidade 2025 | 100% | 100% |
| Código de Conduta Concorrencial | 100% | 100% |

A maior diferença está na Política de Comunicação, documento de uma página. Uma explicação provável: no chunking fixo ela vira um único bloco genérico, que perde a disputa com trechos de outros documentos que também falam de comunicação; no semântico, cada diretriz forma um trecho focado, recuperado com mais facilidade.

#### 3.4 Exemplos qualitativos

**Informação recente — "Qual foi a Taxa de Acidentados Registráveis (TAR) em 2025?"** (gabarito: 0,71)
- Sem RAG: "Não sei."
- RAG semântico: "A TAR da Petrobras em 2025 foi de 0,71 [RS_2025_PORT_v43_final, p. 214]."

**Achado fora do gabarito — "Qual é a política de home office para empregados administrativos?"**
A pergunta foi originalmente classificada como fora do corpus. As duas configurações com RAG responderam descrevendo o modelo híbrido de trabalho, o teletrabalho integral para três públicos e os percentuais de adesão, informação que de fato consta da página 190 do Relatório de Sustentabilidade. O gabarito foi corrigido; o caso ilustra a capacidade do RAG de localizar informação em documentos extensos.

**Falha de geração — "Qual é o telefone do Canal de Denúncia?"** (gabarito: 0800 601 6925)
As duas configurações com RAG recuperaram a página correta do Código de Conduta Ética, mas responderam 0800 282 8280, que é o telefone da **Ouvidoria**, citado na mesma página. A busca funcionou; o erro é do modelo pequeno ao separar dois números próximos no mesmo trecho.

---

### 4. Conclusões

1. **O RAG é decisivo para um SLM em documentos corporativos.** O F1 em relação ao gabarito subiu cerca de cinco vezes (0,06 → 0,32), e as respostas "não sei" a perguntas com resposta disponível caíram de 39% para 8%.
2. **O chunking semântico vale a pena neste corpus.** Ele superou o chunking fixo em todas as métricas de busca (página correta em 67% contra 47%) e na qualidade das respostas, com menor tempo de geração, porque trechos mais focados significam menos texto para o modelo processar.
3. **Viabilidade:** toda a solução roda em uma GPU gratuita, com um modelo de 1,7 bilhão de parâmetros em 4 bits, um único agente e nenhum custo de API, com respostas em cerca de 11 segundos.

**Limitações**
- Amostra pequena de perguntas fora do corpus (3) e conjunto total de 39 perguntas.
- O Relatório de Sustentabilidade é diagramado em formato de apresentação, com várias colunas, e a extração de texto mistura colunas vizinhas.
- A similaridade semântica por embeddings discrimina pouco entre as configurações (0,84 a 0,87) e foi tratada como métrica secundária.
- O modelo pequeno ainda confunde informações próximas dentro de um mesmo trecho (caso do Canal de Denúncia × Ouvidoria).

**Trabalhos futuros**
- Ampliar o conjunto de avaliação, especialmente perguntas fora do corpus, e validar uma amostra por avaliação humana.
- Adicionar um reranker (cross-encoder) entre a busca e a geração.
- Extração com reconhecimento de layout para documentos diagramados em colunas.

---

### 5. Como executar

1. Abra `rag_slm_petrobras_v1.ipynb` no Google Colab e selecione **Ambiente de execução → Alterar o tipo → GPU T4**.
2. No Google Drive, crie `TCC/corpus/` com os PDFs e coloque `perguntas.csv` em `TCC/`.
3. Execute **Ambiente de execução → Executar tudo** e autorize o acesso ao Drive quando solicitado.
4. Resultados em `TCC/resultados/`: `resumo_metricas.csv`, `respostas_detalhadas.csv` e `grafico_comparativo.png`. Os gráficos deste README foram gerados a partir de `respostas_detalhadas.csv` com o gabarito corrigido.

Tempo total aproximado: 25 a 35 minutos na T4, dos quais cerca de 20 minutos na avaliação (39 perguntas × 3 configurações).

**Estrutura do repositório**

```
├── rag_slm_petrobras_v1.ipynb   # pipeline completo e avaliação
├── perguntas.csv                # conjunto de avaliação com gabarito
├── resultados/
│   ├── resumo_metricas.csv
│   ├── respostas_detalhadas.csv
│   ├── fig1_qualidade_respostas.png
│   ├── fig2_qualidade_busca.png
│   └── fig3_f1_por_tipo.png
└── README.md
```

---

### 6. Referências

- LEWIS, P. et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS, 2020.
- QWEN TEAM. *Qwen3 Technical Report*. arXiv:2505.09388, 2025.
- WANG, L. et al. *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672, 2024.
- ROBERTSON, S.; ZARAGOZA, H. *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 2009.
- CORMACK, G.; CLARKE, C.; BÜTTCHER, S. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR, 2009.
- CARBONELL, J.; GOLDSTEIN, J. *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*. SIGIR, 1998.
- DETTMERS, T. et al. *QLoRA: Efficient Finetuning of Quantized LLMs*. arXiv:2305.14314, 2023.
- PETROBRAS. *Código de Conduta Ética do Sistema Petrobras*, 2024; *Política de Comunicação e Relacionamento*, 2020; *Política de Responsabilidade Social*, 2026; *Código de Conduta Concorrencial*, 2020; *Política de Diversidade, Equidade e Inclusão*, 2023; *Relatório de Sustentabilidade 2025*, 2026. Disponíveis em petrobras.com.br.

---

Matrícula: 252140100

Pontifícia Universidade Católica do Rio de Janeiro

Curso de Pós Graduação *MBA em IA Generativa e LLMs*
