import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Passo 9 – Formato ou assunto? Teste com o COVID19.BR

Este notebook **acrescenta** uma base ao estudo. Nada dos passos anteriores é refeito.

| Base | O que é | Uso aqui |
|---|---|---|
| **COVID19.BR** (Martins et al., DSW 2021) | Mensagens de grupos públicos de WhatsApp em **2020**, sobre a pandemia. Rótulo: desinformação (1) × não desinformação (0) | Treino e teste no **mesmo formato** do FakeWhatsApp.Br, mas com **outro assunto** |

**Pergunta:** o modelo treinado em notícias (Fake.Br) separou mal as mensagens eleitorais (separação ≈ 0,11). Isso acontece por causa do **formato** (notícia × mensagem) ou do **assunto**?

**Experimentos:**

1. **E1:** treinar em **mensagens de COVID** e testar nas **mensagens eleitorais** (teste do FakeWhatsApp.Br, o mesmo dos Passos 7 e 8).
2. **E2:** o caminho inverso: treinar em mensagens eleitorais e testar nas de COVID.
3. **E3:** comparar, com intervalo de confiança, a separação do modelo treinado em COVID com a do modelo treinado em notícias.

**Como ler:**
- Se o treino em COVID separar **bem melhor** que o treino em notícias, há evidência de que o **formato** pesa mais que o assunto.
- Se ficar **parecido**, o problema não é só o formato.
- Mudam também a época (2020 × 2018) e a forma de rotular, então o teste **não isola** o formato: ele tira o assunto da mistura.

**Tempo:** cerca de 15 a 30 minutos no Colab.

**Pré-requisito:** notebooks 00 a 04 executados (usa `fakebr_prep.csv` e `melhores_parametros.json`).""")

code(r"""import os, re, glob, json, ast, time, unicodedata, subprocess, warnings
import numpy as np
import pandas as pd
import requests
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.metrics import f1_score, confusion_matrix
from xgboost import XGBClassifier
from statsmodels.stats.proportion import proportion_confint
warnings.filterwarnings('ignore')

try:
    from google.colab import drive
    drive.mount('/content/drive')
    PASTA_TCC = '/content/drive/MyDrive/TCC'
    BRUTOS = '/content/dados_brutos'
except ImportError:
    PASTA_TCC = os.path.abspath('TCC')
    BRUTOS = os.path.join(PASTA_TCC, 'dados', 'brutos')
PROC = os.path.join(PASTA_TCC, 'dados', 'processados')
RES = os.path.join(PASTA_TCC, 'resultados')
SEED = 42
np.random.seed(SEED)
os.makedirs(BRUTOS, exist_ok=True)

# FakeWhatsApp.Br (o mesmo dos Passos 7 e 8)
URL_FWA = 'https://github.com/cabrau/FakeWhatsApp.Br'
DEST_FWA = os.path.join(BRUTOS, 'FakeWhatsApp.Br')
if not os.path.isdir(DEST_FWA):
    subprocess.run(['git', 'clone', '--depth', '1', '-q', URL_FWA, DEST_FWA], check=True)
versao_fwa = subprocess.run(['git', '-C', DEST_FWA, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('FakeWhatsApp.Br commit:', versao_fwa)""")

md("""## 1. Download do COVID19.BR

A fonte oficial é o depósito no **Zenodo** (registro 5193932), feito pelos autores. O código baixa os arquivos de lá.

O repositório do FakeWhatsApp.Br, do mesmo grupo de pesquisa, também traz um arquivo `wpp_2020.csv` com mensagens de 2020. Ele é usado **só como reserva**, se o Zenodo falhar, e o código confere se os dois arquivos têm as mesmas mensagens.""")

code(r"""DEST_COVID = os.path.join(BRUTOS, 'COVID19.BR')
os.makedirs(DEST_COVID, exist_ok=True)
fonte_covid = None
try:
    meta = requests.get('https://zenodo.org/api/records/5193932', timeout=60).json()
    print('Zenodo:', meta.get('metadata', {}).get('title'), '| versão:', meta.get('metadata', {}).get('version'))
    for arq in meta.get('files', []):
        nome = arq.get('key') or arq.get('filename')
        link = arq.get('links', {}).get('self') or arq.get('links', {}).get('download')
        caminho = os.path.join(DEST_COVID, nome)
        if not os.path.exists(caminho):
            with open(caminho, 'wb') as f:
                f.write(requests.get(link, timeout=300).content)
        print('  baixado:', nome, round(os.path.getsize(caminho) / 1e6, 2), 'MB')
    if any(n.endswith('.zip') for n in os.listdir(DEST_COVID)):
        for z in glob.glob(os.path.join(DEST_COVID, '*.zip')):
            subprocess.run(['unzip', '-o', '-q', z, '-d', DEST_COVID])
    fonte_covid = 'Zenodo 5193932'
except Exception as e:
    print('Falha ao baixar do Zenodo:', e)

def achar_tabela(pasta):
    # procura um arquivo com coluna de texto e coluna de rótulo
    for arq in sorted(glob.glob(os.path.join(pasta, '**', '*.csv'), recursive=True)) + \
               sorted(glob.glob(os.path.join(pasta, '**', '*.tsv'), recursive=True)):
        try:
            d = pd.read_csv(arq, sep=None, engine='python')
        except Exception:
            continue
        cols = {c.lower(): c for c in d.columns}
        if 'text' in cols and 'misinformation' in cols:
            return arq, d.rename(columns={cols['text']: 'text', cols['misinformation']: 'misinformation'})
    return None, None

arq_covid, covid_bruto = achar_tabela(DEST_COVID)
reserva = pd.read_csv(os.path.join(DEST_FWA, 'data', 'wpp_2020.csv'))
if covid_bruto is None:
    print('ATENÇÃO: usando a reserva wpp_2020.csv do repositório do FakeWhatsApp.Br.')
    arq_covid, covid_bruto, fonte_covid = 'wpp_2020.csv', reserva, 'FakeWhatsApp.Br/data/wpp_2020.csv (reserva)'
else:
    comum = len(set(covid_bruto.text.dropna()) & set(reserva.text.dropna()))
    print(f'Mensagens em comum entre Zenodo e wpp_2020.csv: {comum} de {covid_bruto.text.nunique()} (Zenodo) e {reserva.text.nunique()} (reserva)')
print('Arquivo usado:', arq_covid, '| fonte:', fonte_covid)
print('Colunas:', covid_bruto.columns.tolist())
print('Rótulos brutos:', covid_bruto['misinformation'].value_counts(dropna=False).to_dict())""")

code(r"""import nltk
for recurso in ['stopwords', 'rslp']:
    nltk.download(recurso, quiet=True)
from nltk.corpus import stopwords

NEGACOES = {'não', 'nem', 'nunca', 'jamais', 'nenhum', 'nenhuma', 'sem', 'nada', 'ninguém'}
STOP = set(stopwords.words('portuguese')) - NEGACOES
RE_URL = re.compile(r'(https?://\S+|www\.\S+)', re.I)
RE_MENCAO = re.compile(r'@\w+')
RE_HASHTAG = re.compile(r'#\w+')
RE_MARCA = re.compile(r'\(sic\.?\)|\[sic\.?\]|\(\.\.\.\)|\[\.\.\.\]', re.I)
RE_NUM = re.compile(r'\d+([.,]\d+)*')
RE_NAOLETRA = re.compile(r'[^a-zA-ZÀ-ÿ ]')

def normalizar(texto):
    t = unicodedata.normalize('NFC', str(texto))
    t = RE_URL.sub(' ', t); t = RE_MARCA.sub(' ', t)
    t = RE_MENCAO.sub(' ', t); t = RE_HASHTAG.sub(' ', t)
    t = t.lower(); t = RE_NUM.sub(' num ', t); t = RE_NAOLETRA.sub(' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def preparar_proc(texto):
    toks = [p for p in normalizar(texto).split() if len(p) > 1 or p == 'e']
    return ' '.join(t for t in toks if t not in STOP)

def agrupar(textos_proc, limiar=0.8):
    # mensagens com cosseno >= limiar, ligadas direta ou indiretamente, formam um grupo
    X = TfidfVectorizer(min_df=1, sublinear_tf=True).fit_transform(textos_proc)
    linhas, colunas = [], []
    for ini in range(0, X.shape[0], 1000):
        sim = (X[ini:ini + 1000] @ X.T).tocoo()
        m = sim.data >= limiar
        linhas.append(sim.row[m] + ini); colunas.append(sim.col[m])
    r, c = np.concatenate(linhas), np.concatenate(colunas)
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(X.shape[0], X.shape[0]))
    return connected_components(g, directed=False)[1]""")

md("""## 2. FakeWhatsApp.Br: mesma limpeza e mesma divisão dos Passos 7 e 8

O teste precisa ser **exatamente o mesmo** (795 de desinformação e 717 de não desinformação). O código confere isso.""")

code(r"""fwa = pd.read_csv(os.path.join(DEST_FWA, 'data', '2018', 'fakeWhatsApp.BR_2018.csv'), low_memory=False)
fwa = fwa[fwa['misinformation'] != -1].drop_duplicates('text')
fwa = fwa[fwa['words'] >= 5].reset_index(drop=True)
fwa['rotulo'] = fwa['misinformation'].astype(int)
fwa['texto'] = fwa['text'].astype(str)
fwa['texto_proc'] = [preparar_proc(t) for t in fwa['texto']]
fwa = fwa[fwa['texto_proc'].str.len() > 0].reset_index(drop=True)
fwa['grupo'] = agrupar(fwa['texto_proc'])
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
i_tr, i_te = next(gss.split(fwa, fwa['rotulo'], groups=fwa['grupo']))
fwa_tr, fwa_te = fwa.iloc[i_tr].reset_index(drop=True), fwa.iloc[i_te].reset_index(drop=True)
print('FakeWhatsApp.Br treino:', fwa_tr['rotulo'].value_counts().to_dict(), '| teste:', fwa_te['rotulo'].value_counts().to_dict())
if fwa_te['rotulo'].value_counts().to_dict() != {1: 795, 0: 717}:
    print('ATENÇÃO: o teste não bate com o dos Passos 7 e 8 (esperado 795/717). Avise antes de usar os resultados.')""")

md("""## 3. COVID19.BR: limpeza

Mesmas regras do FakeWhatsApp.Br:
- só mensagens rotuladas (0 ou 1);
- sem repetição exata;
- pelo menos 5 palavras;
- mensagens quase iguais (cosseno ≥ 0,8) agrupadas.

Além disso, saem as mensagens de COVID **quase iguais a alguma mensagem do FakeWhatsApp.Br**, para que nenhum teste use, na prática, um texto visto no treino.""")

code(r"""cv = covid_bruto.copy()
cv = cv[cv['misinformation'].isin([0, 1, '0', '1'])]
n1 = len(cv)
cv = cv.drop_duplicates('text')
cv['texto'] = cv['text'].astype(str)
cv['n_palavras_orig'] = cv['texto'].str.split().str.len()
cv = cv[cv['n_palavras_orig'] >= 5].copy()
cv['rotulo'] = cv['misinformation'].astype(int)
cv['texto_proc'] = [preparar_proc(t) for t in cv['texto']]
cv = cv[cv['texto_proc'].str.len() > 0].reset_index(drop=True)
print(f'COVID19.BR: {len(covid_bruto)} no arquivo | {n1} rotuladas | {len(cv)} após limpeza')

# Quase-duplicatas entre COVID19.BR e FakeWhatsApp.Br (todas as mensagens de 2018)
vec = TfidfVectorizer(min_df=1, sublinear_tf=True).fit(pd.concat([cv['texto_proc'], fwa['texto_proc']]))
Xc, Xf = vec.transform(cv['texto_proc']), vec.transform(fwa['texto_proc'])
sim_max = np.zeros(Xc.shape[0])
for ini in range(0, Xc.shape[0], 1000):
    sim_max[ini:ini + 1000] = (Xc[ini:ini + 1000] @ Xf.T).max(axis=1).toarray().ravel()
sobrepostas = int((sim_max >= 0.8).sum())
cv = cv[sim_max < 0.8].reset_index(drop=True)
print(f'Mensagens de COVID quase iguais a alguma do FakeWhatsApp.Br (retiradas): {sobrepostas}')

cv['grupo'] = agrupar(cv['texto_proc'])
mistos = int((cv.groupby('grupo')['rotulo'].nunique() > 1).sum())
print('Final:', cv['rotulo'].value_counts().to_dict(), '| grupos:', cv['grupo'].nunique(), '| grupos com rótulos diferentes:', mistos)""")

md("""### O assunto é mesmo outro? E o tamanho do texto denuncia a classe?

- **Assunto:** parte das mensagens que citam termos da pandemia e parte que cita termos de eleição. Se muitas mensagens de COVID falarem de política, a base não "muda o assunto" tanto quanto parece, e isso precisa ir para o texto.
- **Tamanho:** mediana de palavras por classe. Uma diferença grande seria uma pista enganosa, como a vista no FakeRecogna.""")

code(r"""TERMOS_COVID = r'covid|corona|pandemia|vacina|cloroquina|quarentena|isolamento|máscara|mascara|lockdown|vírus|virus'
TERMOS_ELEICAO = r'eleiç|eleic|urna|candidat|voto|votar|tse|bolsonaro|lula|haddad|\bpt\b'

def perfil(df, nome):
    t = df['texto'].str.lower()
    return {'base': nome, 'mensagens': len(df),
            'desinformacao': int(df.rotulo.sum()), 'nao_desinformacao': int((df.rotulo == 0).sum()),
            'pct_termos_covid': round(t.str.contains(TERMOS_COVID).mean() * 100, 1),
            'pct_termos_eleicao': round(t.str.contains(TERMOS_ELEICAO).mean() * 100, 1),
            'mediana_palavras_desinf': df[df.rotulo == 1]['texto'].str.split().str.len().median(),
            'mediana_palavras_nao_desinf': df[df.rotulo == 0]['texto'].str.split().str.len().median()}

quadro17 = pd.DataFrame([perfil(cv, 'COVID19.BR (2020)'), perfil(fwa, 'FakeWhatsApp.Br (2018)')])
quadro17""")

md("""## 4. Divisão do COVID19.BR

80% treino e 20% teste, **por grupo**, como no FakeWhatsApp.Br. O teste de COVID serve para o caminho inverso (E2) e como referência dentro da própria base.""")

code(r"""i_tr, i_te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(cv, cv['rotulo'], groups=cv['grupo']))
cv_tr, cv_te = cv.iloc[i_tr].reset_index(drop=True), cv.iloc[i_te].reset_index(drop=True)
assert set(cv_tr.grupo).isdisjoint(set(cv_te.grupo))
print('COVID19.BR treino:', cv_tr['rotulo'].value_counts().to_dict(), '| teste:', cv_te['rotulo'].value_counts().to_dict())

fake = pd.read_csv(os.path.join(PROC, 'fakebr_prep.csv'))
fake['texto_proc'] = fake['texto_proc'].fillna('')
fake['rotulo'] = fake['rotulo'].astype(int)
fk_tr = fake[fake.particao == 'treino'].reset_index(drop=True)
print('Fake.Br treino:', len(fk_tr))""")

md("""## 5. Modelos

Mesmas configurações dos Passos 4 e 7 (TF-IDF + NB / SVM linear / XGBoost, sem radicalização).
- **Fake.Br:** parâmetros escolhidos no Passo 4.
- **FakeWhatsApp.Br** e **COVID19.BR:** busca de parâmetros com validação cruzada em grupos (5 partes), só no treino de cada base.""")

code(r"""def pipe(nome):
    if nome == 'Naive Bayes':
        return Pipeline([('tfidf', TfidfVectorizer(min_df=2, max_features=50000, sublinear_tf=True)), ('clf', MultinomialNB())]), \
               {'tfidf__ngram_range': [(1, 1), (1, 2)], 'clf__alpha': [0.1, 0.5, 1.0]}
    if nome == 'SVM':
        return Pipeline([('tfidf', TfidfVectorizer(min_df=2, max_features=50000, sublinear_tf=True)), ('clf', LinearSVC(random_state=SEED, max_iter=5000))]), \
               {'tfidf__ngram_range': [(1, 1), (1, 2)], 'clf__C': [0.1, 1, 10]}
    return Pipeline([('tfidf', TfidfVectorizer(min_df=2, max_features=10000, sublinear_tf=True)),
                     ('clf', XGBClassifier(tree_method='hist', n_jobs=1, random_state=SEED, eval_metric='logloss', learning_rate=0.1))]), \
           {'clf__n_estimators': [200, 400], 'clf__max_depth': [4, 6]}

MODELOS = ['Naive Bayes', 'SVM', 'XGBoost']
with open(os.path.join(RES, 'melhores_parametros.json')) as f:
    PARAMS_FK = {k.split('|')[0]: {p: ast.literal_eval(v) for p, v in d.items()} for k, d in json.load(f).items() if k.endswith('sem_stem')}

def buscar(df, nome):
    p, grade = pipe(nome)
    gs = GridSearchCV(p, grade, cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), scoring='f1', n_jobs=-1)
    gs.fit(df['texto_proc'], df['rotulo'], groups=df['grupo'])
    return gs

modelos, linhas_cv = {}, []
for nome in MODELOS:
    t0 = time.time()
    p, _ = pipe(nome)
    modelos[('Fake.Br', nome)] = clone(p).set_params(**PARAMS_FK[nome]).fit(fk_tr['texto_proc'], fk_tr['rotulo'])
    for base, df in [('FakeWhatsApp.Br', fwa_tr), ('COVID19.BR', cv_tr)]:
        gs = buscar(df, nome)
        modelos[(base, nome)] = gs.best_estimator_
        linhas_cv.append({'base': base, 'modelo': nome, 'f1_cv_media': round(gs.best_score_, 4),
                          'f1_cv_desvio': round(gs.cv_results_['std_test_score'][gs.best_index_], 4),
                          'melhores_parametros': str(gs.best_params_)})
    print(nome, 'pronto em', round((time.time() - t0) / 60, 1), 'min')
quadro18_cv = pd.DataFrame(linhas_cv)
quadro18_cv""")

md("""## E1 e E2 – Desempenho por base de treino e de teste

Para cada teste com as duas classes, mostramos:
- **revocação:** parte da desinformação encontrada;
- **FP:** parte da não desinformação acusada por engano;
- **separação** = revocação − FP (índice J de Youden; vai de −1 a 1; 0 = chute);
- intervalos de confiança de 95% (Wilson para as taxas; *bootstrap* com 2.000 sorteios para a separação).

A linha **FakeWhatsApp.Br → FakeWhatsApp.Br** deve repetir o Passo 7 (separação entre 0,44 e 0,48). Ela é a conferência de que tudo foi refeito igual.""")

code(r"""rng = np.random.default_rng(SEED)

def ic_wilson(k, n):
    lo, hi = proportion_confint(k, n, method='wilson')
    return f'{lo:.3f}–{hi:.3f}'

def separacao_boot(y, p, B=2000):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(B):
        a, b = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        vals.append(p[a].mean() - p[b].mean())
    return np.percentile(vals, [2.5, 97.5])

def avaliar(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    rec, tfp = tp / (tp + fn), fp / (fp + tn)
    lo, hi = separacao_boot(y, p)
    return {'f1_falso': round(f1_score(y, p, zero_division=0), 3),
            'revocacao': round(rec, 3), 'ic_revocacao': ic_wilson(tp, tp + fn),
            'fp': round(tfp, 3), 'ic_fp': ic_wilson(fp, fp + tn),
            'separacao': round(rec - tfp, 3), 'ic_separacao': f'{lo:.3f}–{hi:.3f}'}

TESTES = {'FakeWhatsApp.Br (eleição 2018)': fwa_te, 'COVID19.BR (pandemia 2020)': cv_te}
pred, linhas = {}, []
for (treino, nome), m in modelos.items():
    for teste, df in TESTES.items():
        p = m.predict(df['texto_proc'])
        pred[(treino, nome, teste)] = p
        linhas.append({'treino': treino, 'teste': teste, 'modelo': nome, **avaliar(df['rotulo'], p)})
quadro19 = pd.DataFrame(linhas).sort_values(['teste', 'modelo', 'treino']).reset_index(drop=True)
quadro19""")

md("""## E3 – A diferença na separação é real ou pode ser acaso?

No mesmo teste do FakeWhatsApp.Br, comparamos a separação do modelo treinado em **COVID** com a do modelo treinado em **notícias** (Fake.Br). Usamos *bootstrap pareado*: sorteamos as mesmas mensagens para os dois modelos 2.000 vezes.

- Se o intervalo da diferença **não incluir o zero**, a diferença dificilmente é obra do acaso.
- Como são 3 comparações (uma por algoritmo), também mostramos o intervalo de 98,3% (correção de Bonferroni, como no Passo 4).""")

code(r"""def dif_pareada(y, pa, pb, B=2000):
    y, pa, pb = map(np.asarray, (y, pa, pb))
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(B):
        a, b = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        d.append((pa[a].mean() - pa[b].mean()) - (pb[a].mean() - pb[b].mean()))
    return np.array(d)

teste = 'FakeWhatsApp.Br (eleição 2018)'
y = fwa_te['rotulo'].values
linhas = []
for nome in MODELOS:
    pc, pf = pred[('COVID19.BR', nome, teste)], pred[('Fake.Br', nome, teste)]
    d = dif_pareada(y, pc, pf)
    obs = (pc[y == 1].mean() - pc[y == 0].mean()) - (pf[y == 1].mean() - pf[y == 0].mean())
    linhas.append({'modelo': nome, 'diferenca_separacao_covid_menos_noticias': round(obs, 3),
                   'ic95': f'{np.percentile(d, 2.5):.3f} a {np.percentile(d, 97.5):.3f}',
                   'ic98_3_bonferroni': f'{np.percentile(d, 0.833):.3f} a {np.percentile(d, 99.167):.3f}',
                   'zero_fora_do_ic98_3': bool(np.percentile(d, 0.833) > 0 or np.percentile(d, 99.167) < 0)})
quadro20 = pd.DataFrame(linhas)
quadro20""")

md("""## Palavras mais pesadas do SVM treinado no COVID19.BR

Para checar pistas enganosas: se o modelo de COVID transferir bem para eleição, queremos saber se é por palavras de **estilo de mensagem** (por exemplo, "compartilhe", "urgente") ou por palavras de **assunto**.""")

code(r"""est = modelos[('COVID19.BR', 'SVM')]
nomes = np.array(est.named_steps['tfidf'].get_feature_names_out())
coef = est.named_steps['clf'].coef_[0]
ordem = np.argsort(coef)
top_covid = pd.DataFrame({'palavras_desinformacao': nomes[ordem[::-1][:25]], 'palavras_nao_desinformacao': nomes[ordem[:25]]})
top_covid""")

md("## Salvando")

code(r"""quadro17.to_csv(os.path.join(RES, 'quadro17_perfil_covid19br.csv'), index=False)
quadro18_cv.to_csv(os.path.join(RES, 'quadro18_validacao_cruzada_passo9.csv'), index=False)
quadro19.to_csv(os.path.join(RES, 'quadro19_formato_assunto.csv'), index=False)
quadro20.to_csv(os.path.join(RES, 'quadro20_diferenca_separacao.csv'), index=False)
top_covid.to_csv(os.path.join(RES, 'top_palavras_SVM_covid19br.csv'), index=False)
with open(os.path.join(RES, 'versoes_bases_passo9.txt'), 'w') as f:
    f.write(f'FakeWhatsApp.Br: {URL_FWA} (commit {versao_fwa})\n')
    f.write(f'COVID19.BR: {fonte_covid} | arquivo: {arq_covid}\n')
    f.write(f'Mensagens de COVID retiradas por quase-duplicata com o FakeWhatsApp.Br: {sobrepostas}\n')
print('Resultados salvos em', RES)""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'}}
nbf.write(nb, '/home/claude/tcc-desinformacao/notebooks/09_formato_ou_assunto.ipynb')
print('ok')
