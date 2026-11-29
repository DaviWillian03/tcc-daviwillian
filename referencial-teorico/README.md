# Referencial teórico e referências

Esta pasta reúne a base teórica do TCC e todas as obras citadas no artigo, com o link de cada uma.

- **Artigo:** Análise comparativa de algoritmos de aprendizado de máquina para detecção de conteúdo falso sobre as eleições presidenciais brasileiras
- **Aluno:** Davi Willian Silva de Paula
- **Orientador:** Paulo Henrique Rodrigues
- **Versão:** PC5, novembro de 2026

Arquivos:

| Arquivo | O que tem |
|---|---|
| `README.md` | Resumo do referencial teórico e lista das 20 referências, com link e o uso de cada uma no artigo |
| `referencias.bib` | As mesmas 20 referências em BibTeX, com os campos `url` e `doi` |

Os PDFs dos artigos não estão aqui porque são protegidos por direitos autorais. Cada link leva à página oficial da obra (DOI, editora ou anais).

---

## 1. Resumo do referencial teórico

### 1.1 Desinformação e conteúdo falso

Wardle e Derakhshan (2017) dividem a desordem informacional em três tipos, conforme a veracidade e a intenção:

- **misinformation:** conteúdo falso, sem intenção de causar dano;
- **disinformation** (desinformação): conteúdo falso, criado para prejudicar;
- **malinformation:** informação verdadeira usada para causar dano.

As bases usadas no TCC marcam só se o conteúdo foi verificado como falso. Elas não dizem qual era a intenção de quem publicou. Por isso, o que os modelos aprendem a detectar é o **conteúdo falso verificado**.

O termo *fake news* costuma designar conteúdo falso com aparência de notícia (Tandoc; Lim; Ling, 2018). No TCC, ele é usado em sentido amplo e inclui boatos de redes sociais e de aplicativos de mensagem.

### 1.2 Aprendizado de máquina e os algoritmos comparados

Um programa aprende quando melhora numa tarefa a partir da experiência (Mitchell, 1997). No aprendizado supervisionado, essa experiência são exemplos com a resposta certa ("falso" ou "não falso"). Os dados são divididos em **treino**, usado para aprender, e **teste**, guardado para a avaliação final.

| Algoritmo | Ideia | Referência |
|---|---|---|
| Naive Bayes | Calcula a chance de o texto ser falso pela frequência das palavras | — |
| SVM linear | Traça uma divisória reta entre falsos e verdadeiros, com a maior margem possível | Cortes e Vapnik (1995); Joachims (1998) |
| XGBoost | Junta centenas de árvores de decisão, e cada uma corrige os erros das anteriores | Chen e Guestrin (2016) |
| Regressão logística (referência) | Soma pesos das palavras para estimar a chance de o texto ser falso | — |

### 1.3 Preparação do texto

O texto vai para minúsculas, é dividido em palavras e perde as *stopwords* (palavras muito comuns). Pode também ser reduzido ao radical ("votar" e "votos" viram "vot"). Depois, o **TF-IDF** transforma cada texto em números. Ele dá peso maior a uma palavra que aparece muito naquele texto e pouco nos demais.

### 1.4 Como medir o acerto

"Positivo" significa "classificado como falso".

| Medida | O que mostra |
|---|---|
| Acurácia | Proporção de acertos sobre o total |
| Precisão | Entre os textos apontados como falsos, quantos eram falsos mesmo |
| Revocação | Entre os textos falsos, quantos o modelo encontrou |
| F1-score | Nota de 0 a 1 que combina precisão e revocação |
| Taxa de falsos positivos | Entre os textos não falsos, quantos foram acusados por engano |
| **Separação** | Revocação menos taxa de falsos positivos. Vai de −1 a 1, e 0 equivale a chutar. É o índice J de Youden (1950) |

Para comparar dois algoritmos nos mesmos textos, foi usado o teste de McNemar (Dietterich, 1998). Para medir a concordância entre duas revisões dos boatos, foi usado o kappa de Cohen (1960).

### 1.5 Mudança nos dados e pistas enganosas

O desempenho tende a cair quando os textos novos têm outro assunto, outra época ou outro formato. Outro risco é o **aprendizado por atalho**: o modelo passa a depender de uma pista fácil que não tem relação com a falsidade, como o nome do jornal ou o tamanho do texto (Geirhos et al., 2020).

---

## 2. Referências, links e uso no artigo

### Conceitos e fundamentos

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| TANDOC JR., E. C.; LIM, Z. W.; LING, R. Defining "Fake News": a typology of scholarly definitions. **Digital Journalism**, v. 6, n. 2, p. 137–153, 2018. | [DOI](https://doi.org/10.1080/21670811.2017.1360143) | Introdução | Definição de *fake news* como conteúdo falso com aparência de notícia |
| WARDLE, C.; DERAKHSHAN, H. **Information disorder**: toward an interdisciplinary framework for research and policy making. Strasbourg: Council of Europe, 2017. | [Conselho da Europa](https://www.coe.int/en/web/freedom-expression/information-disorder) | 2.1 | Os três tipos de desordem informacional |
| MITCHELL, T. M. **Machine Learning**. New York: McGraw-Hill, 1997. | [Página do livro](https://www.cs.cmu.edu/~tom/mlbook.html) | Introdução | Definição de aprendizado de máquina |
| GEIRHOS, R. et al. Shortcut learning in deep neural networks. **Nature Machine Intelligence**, v. 2, n. 11, p. 665–673, 2020. | [DOI](https://doi.org/10.1038/s42256-020-00257-z) | 2.5 e 5.6 | Conceito de aprendizado por atalho |

### Algoritmos

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| CORTES, C.; VAPNIK, V. Support-vector networks. **Machine Learning**, v. 20, n. 3, p. 273–297, 1995. | [DOI](https://doi.org/10.1007/BF00994018) | 2.2 | Origem da SVM |
| JOACHIMS, T. Text categorization with support vector machines: learning with many relevant features. In: **Machine Learning: ECML-98**. Berlin: Springer, 1998. (Lecture Notes in Computer Science, v. 1398), p. 137–142. | [DOI](https://doi.org/10.1007/BFb0026683) | 4.1 (H1) | Base da hipótese de que a SVM vai bem com texto |
| CHEN, T.; GUESTRIN, C. XGBoost: a scalable tree boosting system. In: **Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining**. New York: ACM, 2016. p. 785–794. | [DOI](https://doi.org/10.1145/2939672.2939785) | 2.2 | Origem do XGBoost |

### Medidas e testes estatísticos

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| YOUDEN, W. J. Index for rating diagnostic tests. **Cancer**, v. 3, n. 1, p. 32–35, 1950. | [DOI](<https://doi.org/10.1002/1097-0142(1950)3:1%3C32::AID-CNCR2820030106%3E3.0.CO;2-3>) | 2.4 | Índice J, chamado no artigo de "separação" |
| DIETTERICH, T. G. Approximate statistical tests for comparing supervised classification learning algorithms. **Neural Computation**, v. 10, n. 7, p. 1895–1923, 1998. | [DOI](https://doi.org/10.1162/089976698300017197) | 4.2 | Recomendação do teste de McNemar |
| COHEN, J. A coefficient of agreement for nominal scales. **Educational and Psychological Measurement**, v. 20, n. 1, p. 37–46, 1960. | [DOI](https://doi.org/10.1177/001316446002000104) | 5.6 | Kappa de concordância entre as duas revisões |

### Bases de dados

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| MONTEIRO, R. A. et al. Contributions to the study of fake news in Portuguese: new corpus and automatic detection results. In: **Computational Processing of the Portuguese Language (PROPOR)**. Cham: Springer, 2018. (Lecture Notes in Computer Science, v. 11122), p. 324–334. | [DOI](https://doi.org/10.1007/978-3-319-99722-3_33) | 3 e 4.2 | Fake.Br: 7.200 textos em pares; 89% de acurácia com SVM; 96% sem igualar o tamanho, resultado considerado enviesado pelos autores |
| GARCIA, G. L.; AFONSO, L. C. S.; PAPA, J. P. FakeRecogna: a new Brazilian corpus for fake news detection. In: **Computational Processing of the Portuguese Language (PROPOR)**. Cham: Springer, 2022. (Lecture Notes in Computer Science, v. 13208), p. 57–67. | [DOI](https://doi.org/10.1007/978-3-030-98305-5_6) | 3 | FakeRecogna: 11.902 notícias, falsas de seis agências de checagem |
| IASULAITIS, S. et al. FactPolCheckBr: a dataset of fake news fact-checked during the 2022 Brazilian presidential elections. **Latin American Data in Science**, v. 5, n. 1, p. 28–37, 2025. | [Revista](https://datainscience.com.br/lads/article/view/76) | Introdução | 1.873 conteúdos verificados por agências de checagem em 2022 |
| CABRAL, L. et al. FakeWhastApp.BR: NLP and machine learning techniques for misinformation detection in Brazilian Portuguese WhatsApp messages. In: **Proceedings of the 23rd International Conference on Enterprise Information Systems (ICEIS)**. Setúbal: SciTePress, 2021. p. 63–74. | [DOI](https://doi.org/10.5220/0010446800630074) | 3, 4.2 e 5.4 | FakeWhatsApp.Br: 59 grupos de 2018, rótulos manuais, melhor F1 de 0,73; enquetes informais rotuladas como desinformação |
| MARTINS, A. D. F. et al. COVID19.BR: a dataset of misinformation about COVID-19 in Brazilian Portuguese WhatsApp messages. In: **Anais do III Dataset Showcase Workshop (DSW)**. Porto Alegre: Sociedade Brasileira de Computação, 2021. p. 138–147. | [DOI](https://doi.org/10.5753/dsw.2021.17422) | 4.2 | Mensagens de WhatsApp sobre a pandemia, usadas para separar formato de assunto |

### Trabalhos relacionados

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| SILVA, R. A. B.; PEREIRA, E. T.; IASULAITIS, S. Detecção automática de fake news em Tweets em períodos eleitorais. **AtoZ: novas práticas em informação e conhecimento**, v. 14, p. 1–20, 2025. | [DOI](https://doi.org/10.5380/atoz.v14.95677) | Introdução e 3 | Rede neural com tweets de 2022: 96% de acurácia, mas só 34% do conteúdo falso encontrado |
| SILVA, G. O.; BIANCHI, R. A. C. Desempenho alto, generalização frágil: lacunas de generalização e aprendizado por atalho em detecção de fake news em português brasileiro. In: **Anais do Encontro Nacional de Inteligência Artificial e Computacional (ENIAC)**. Porto Alegre: Sociedade Brasileira de Computação, 2026. p. 503–514. | [Anais (SOL/SBC)](https://sol.sbc.org.br/index.php/eniac/article/view/46817) | Introdução, 3 e 6 | 17 configurações: F1 perto de 0,96 dentro da base e cerca de 0,70 entre bases |
| GUEDES, R.; BARROS, B.; NASCIMENTO, H. do. Identificação de notícias falsas em português: um olhar sobre a generalização de modelos. In: **Proceedings of the 17th International Conference on Computational Processing of Portuguese (PROPOR 2026)**. Salvador: Association for Computational Linguistics, 2026. v. 1, p. 717–726. | [ACL Anthology](https://aclanthology.org/2026.propor-1.71/) | 3 | BERTimbau treinado no Fake.Br acertou só cerca de 35% no FakeRecogna |
| MORI, A. L. V. et al. Language models and detection strategies for political disinformation in Brazil: a comparative applied study. In: **Anais do XLI Simpósio Brasileiro de Banco de Dados (SBBD)**. Porto Alegre: Sociedade Brasileira de Computação, 2026. p. 701–714. | [Anais (SOL/SBC)](https://sol.sbc.org.br/index.php/sbbd/article/view/44008) | 3 | Quatro bases de treino e teste numa base separada de notícias políticas de 2018 e 2022 |

### Metodologia

| Referência (ABNT) | Link | Onde é citada | O que o artigo usa |
|---|---|---|---|
| GIL, A. C. **Como elaborar projetos de pesquisa**. 7. ed. Barueri: Atlas, 2022. | Livro impresso (sem link) | 4.1 | Classificação da pesquisa: aplicada, descritiva e explicativa, experimental e quantitativa |

---

## 3. A lacuna que o TCC procura ocupar

Silva e Bianchi (2026), Guedes, Barros e Nascimento (2026) e Mori et al. (2026) já mostram que o desempenho muda fora da base de treino, mas sempre testando com notícias. Entre os trabalhos analisados, nenhum compara algoritmos clássicos na passagem de **notícias** para **mensagens eleitorais** e para **boatos de 2022**.
