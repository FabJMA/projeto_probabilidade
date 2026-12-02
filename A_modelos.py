import importlib
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import same_color
from scipy import stats

# Base já limpa e dividida, vinda do 00_setup.py (precisa estar na mesma pasta).
# importlib porque um nome começando com número ("00_setup") não funciona com "import" normal.
setup = importlib.import_module("00_setup")
df, treino, teste = setup.df, setup.treino, setup.teste


# =====================================================================
# CONFIGURAÇÕES: é aqui que você muda nomes, títulos, cores e variáveis
# =====================================================================

PASTA_FIGURAS = "figuras"        # pasta onde as imagens são salvas
DPI_PADRAO = 150                 # qualidade das imagens
DPI_MATRIZ = 110                 # qualidade das matrizes de dispersão (são grandes)

AZUL, VERMELHO = "#1A237E", "#C62828"

# Variáveis numéricas usadas nos gráficos e tabelas
NUMERICAS = ["Income", "Limit", "Rating", "Cards", "Age", "Education", "Balance"]

# Grupo usado para separar os gráficos (coluna 0/1 do 00_setup)
GRUPO = "Student"
ROTULOS_GRUPO = {0: "Não", 1: "Sim"}                      # como aparece na legenda e nos eixos (nomes longos se sobrepõem nos boxplots)
CORES_GRUPO = {0: AZUL, 1: VERMELHO}                      # cor de cada grupo

# Quais variáveis entram em cada gráfico
VAR_Y = "Balance"                # variável resposta
VAR_X_DISPERSAO = "Rating"       # eixo X do gráfico de pontos (3.4)
VAR_X_SIMPSON = "Income"         # eixo X do Paradoxo de Simpson (3.8)

# Nome de eixo (se a variável não estiver aqui, aparece o próprio nome da coluna)
ROTULOS_EIXO = {"Balance": "Balance (US$)"}

# Nome do arquivo de cada figura (mude o texto da direita)
ARQUIVOS = {
    "dispersao_geral":         "A_01_geral.png",
    "dispersao_grupo":         "A_02_student.png",
    "hist_geral":              "A_03_hist_geral.png",
    "hist_grupo":              "A_04_hist_student.png",
    "box_geral_padronizado":   "A_05v1_box_geral.png",
    "box_geral_painel":        "A_05v2_box_geral.png",
    "box_grupo":               "A_06_box_student.png",
    "categoricas":             "A_07_balance_categoricas.png",
    "heatmap":                 "A_08_heatmap_geral.png",
    "matriz_geral":            "A_09_pairplot_geral.png",
    "matriz_grupo":            "A_10_pairplot_student.png",
    "simpson_geral":           "A_11_simpson_geral.png",
    "simpson_grupo":           "A_12_simpson_student.png",
}

# Título de cada gráfico. {x} e {r} são preenchidos pelo código, não apague as chaves.
TITULOS = {
    "dispersao_geral":       "Saldo × {x}",
    "dispersao_grupo":       "Saldo × {x}, separado por Student",
    "hist_geral":            "Histogramas — todos os clientes juntos",
    "hist_grupo":            "Histogramas — separados por Student",
    "box_geral_padronizado": "Boxplots — todas as variáveis (padronizadas)",
    "box_geral_painel":      "Boxplots — todos os clientes juntos",
    "box_grupo":             "Boxplots — separados por Student",
    "categoricas":           "Balance por variáveis categóricas sem efeito aparente",
    "heatmap":               "Matriz de correlação (todos os clientes)",
    "matriz_geral":          "Matriz de dispersão — todos os clientes juntos",
    "matriz_grupo":          "Matriz de dispersão — separada por Student",
    "simpson_geral":         "{y} × {x} — todos juntos (correlação = {r:.3f})",
    "simpson_grupo":         "{y} × {x} — separado por Student",
}


# Tabelas (salvas em CSV, abre direto no Excel)
PASTA_TABELAS = "tabelas"
ARQUIVOS_TABELAS = {
    "variaveis":        "Tabela_1_variaveis.csv",
    "descritiva_grupo": "Tabela_2_media_dp_por_grupo.csv",
}

# Tabela 1: descrição e unidade de cada variável. Fonte: documentação do conjunto Credit
# (pacote ISLR). A documentação só informa a unidade de Income (US$ mil) e Balance (US$);
# para Limit o "US$" é dedução (Balance está em US$) e Rating não tem unidade.
DESCRICAO_VARIAVEIS = {
    "Income":    ("Renda do cliente",                                  "milhares de US$"),
    "Limit":     ("Limite de crédito do cartão",                       "US$"),
    "Rating":    ("Nota de crédito do cliente",                        "adimensional"),
    "Cards":     ("Número de cartões de crédito",                      "quantidade"),
    "Age":       ("Idade",                                             "anos"),
    "Education": ("Escolaridade",                                      "anos de estudo"),
    "Gender":    ("Gênero (Male, Female)",                             "categórica"),
    "Student":   ("Se o cliente é estudante (No, Yes)",                "categórica"),
    "Married":   ("Se o cliente é casado (No, Yes)",                   "categórica"),
    "Ethnicity": ("Etnia (African American, Asian, Caucasian)",        "categórica"),
    "Balance":   ("Saldo médio devedor no cartão (variável resposta)", "US$"),
}

# =====================================================================
# Fim das configurações
# =====================================================================

PALETA = {ROTULOS_GRUPO[k]: cor for k, cor in CORES_GRUPO.items()}   # rótulo -> cor
ORDEM_GRUPO = list(ROTULOS_GRUPO.values())                           # ordem na legenda

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------

def _df_rotulado():
    """Cópia da base com o grupo (0/1) trocado pelos rótulos de ROTULOS_GRUPO."""
    d = df.copy()
    d[GRUPO] = d[GRUPO].map(ROTULOS_GRUPO)
    return d


def _eixo(variavel):
    return ROTULOS_EIXO.get(variavel, variavel)


def _salvar(figura, chave):
    """Salva a figura (Figure ou FacetGrid) com o nome definido em ARQUIVOS."""
    os.makedirs(PASTA_FIGURAS, exist_ok=True)
    caminho = os.path.join(PASTA_FIGURAS, ARQUIVOS[chave])
    dpi = DPI_MATRIZ if chave.startswith("matriz") else DPI_PADRAO
    figura.savefig(caminho, dpi=dpi)
    plt.close("all")


def _salvar_tabela(tabela, chave):
    """Salva a tabela em CSV (separador ;, vírgula decimal, acentos corretos no Excel)."""
    os.makedirs(PASTA_TABELAS, exist_ok=True)
    caminho = os.path.join(PASTA_TABELAS, ARQUIVOS_TABELAS[chave])
    tabela.to_csv(caminho, sep=";", decimal=",", encoding="utf-8-sig", index=False)


# ---------------------------------------------------------------------
# 2. Conhecendo os dados
# ---------------------------------------------------------------------

def conhecer_dados():
    print(df.shape)
    print(f"Linhas: {df.shape[0]}")
    print(f"Colunas: {df.shape[1]}")

    print(df.dtypes)
    df.info()

    # Dados faltantes
    print(df.isna().sum())            # NAs por coluna
    print(df.isna().sum().sum())      # total de NAs na base

    # Duplicados (o ID já foi retirado no 00_setup)
    print(df.duplicated().sum())      # quantidade de linhas duplicadas
    print(df[df.duplicated(keep=False)])   # mostra as linhas duplicadas, se houver


# ---------------------------------------------------------------------
# 3.1 Medidas resumo
# ---------------------------------------------------------------------

def resumo_estatistico():
    # 1) Equivalente ao summary(iris)
    print(df.describe().round(2))

    # 2) Tabela completa com DP e coeficiente de variação
    num = df[NUMERICAS]               # só as variáveis numéricas (sem as 0/1)

    def medidas(x):
        return pd.Series({
            "Média":   x.mean(),
            "Mediana": x.median(),
            "DP":      x.std(),
            "CV_pct":  100 * x.std() / x.mean(),
            "Mín":     x.min(),
            "Máx":     x.max(),
        })

    print(num.apply(medidas).round(2))


# ---------------------------------------------------------------------
# Tabelas do relatório (3.1 e 3.2)
# ---------------------------------------------------------------------

def tabelas():
    # Tabela 1: variáveis da base, descrição e unidade
    tabela1 = pd.DataFrame(
        [(v, d, u) for v, (d, u) in DESCRICAO_VARIAVEIS.items()],
        columns=["Variável", "Descrição", "Unidade"])
    print(f"n = {len(df)} observações e {len(tabela1)} variáveis")
    print(tabela1.to_string(index=False))
    _salvar_tabela(tabela1, "variaveis")

    # Tabela 2: média e desvio-padrão, geral e por grupo
    def media_dp(d):
        return d[NUMERICAS].agg(["mean", "std"]).T      # linhas: variáveis; colunas: mean, std

    linhas = pd.DataFrame({"Variável": NUMERICAS})
    geral = media_dp(df)
    linhas[f"Geral (n={len(df)}) média"] = geral["mean"].values
    linhas[f"Geral (n={len(df)}) dp"] = geral["std"].values
    for valor, rotulo in ROTULOS_GRUPO.items():
        d = df[df[GRUPO] == valor]
        r = media_dp(d)
        linhas[f"{GRUPO}: {rotulo} (n={len(d)}) média"] = r["mean"].values
        linhas[f"{GRUPO}: {rotulo} (n={len(d)}) dp"] = r["std"].values

    tabela2 = linhas.round(2)
    print(tabela2.to_string(index=False))
    _salvar_tabela(tabela2, "descritiva_grupo")


# ---------------------------------------------------------------------
# 3.4 Gráficos de pontos
# ---------------------------------------------------------------------

def graficos_dispersao():
    dfr = _df_rotulado()
    x, y = VAR_X_DISPERSAO, VAR_Y

    # 3.4.1 Visão geral
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=dfr, x=x, y=y, color=AZUL, s=40, alpha=0.6, ax=ax)
    ax.set_title(TITULOS["dispersao_geral"].format(x=x), fontweight="bold", color=AZUL)
    ax.set_xlabel(_eixo(x))
    ax.set_ylabel(_eixo(y))
    fig.tight_layout()
    _salvar(fig, "dispersao_geral")

    # 3.4.2 Separado por grupo
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=dfr, x=x, y=y, hue=GRUPO, hue_order=ORDEM_GRUPO,
                    palette=PALETA, s=40, alpha=0.7, ax=ax)
    ax.set_title(TITULOS["dispersao_grupo"].format(x=x), fontweight="bold", color=AZUL)
    ax.set_xlabel(_eixo(x))
    ax.set_ylabel(_eixo(y))
    fig.tight_layout()
    _salvar(fig, "dispersao_grupo")


# ---------------------------------------------------------------------
# 3.5 Histogramas
# ---------------------------------------------------------------------

def histogramas():
    dfr = _df_rotulado()
    # Formato longo: uma linha por cliente × variável (equivale ao pivot_longer do tutorial)
    longo = dfr.melt(id_vars=GRUPO, value_vars=NUMERICAS,
                     var_name="Variavel", value_name="Valor")

    # 3.5.1 Geral
    g = sns.displot(data=longo, x="Valor", col="Variavel", col_wrap=4,
                    bins=20, common_bins=False, color=AZUL,
                    facet_kws={"sharex": False, "sharey": False}, height=2.8)
    g.set_titles("{col_name}")
    g.set_axis_labels("Valor", "Frequência")
    g.figure.suptitle(TITULOS["hist_geral"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "hist_geral")

    # 3.5.2 Separado por grupo
    g = sns.displot(data=longo, x="Valor", hue=GRUPO, hue_order=ORDEM_GRUPO,
                    col="Variavel", col_wrap=4, bins=20, common_bins=False,
                    palette=PALETA, alpha=0.6, stat="density", common_norm=False,
                    facet_kws={"sharex": False, "sharey": False}, height=2.8)
    g.set_titles("{col_name}")
    g.set_axis_labels("Valor", "Densidade")
    g.figure.suptitle(TITULOS["hist_grupo"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "hist_grupo")


# ---------------------------------------------------------------------
# 3.6 Boxplots
# ---------------------------------------------------------------------

def boxplots():
    dfr = _df_rotulado()
    longo = dfr.melt(id_vars=GRUPO, value_vars=NUMERICAS,
                     var_name="Variavel", value_name="Valor")

    # 3.6.1 Geral
    # 3.6.1.1 Painel geral das variáveis (padronizadas)
    z = (df[NUMERICAS] - df[NUMERICAS].mean()) / df[NUMERICAS].std()
    zl = z.melt(var_name="Variavel", value_name="Valor padronizado")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=zl, x="Variavel", y="Valor padronizado",
                color=AZUL, boxprops={"alpha": 0.6}, ax=ax)
    ax.set_title(TITULOS["box_geral_padronizado"], fontweight="bold", color=AZUL)
    ax.set_xlabel("")
    fig.tight_layout()
    _salvar(fig, "box_geral_padronizado")

    # 3.6.1.2 Painel individual
    g = sns.catplot(data=longo, y="Valor", col="Variavel", col_wrap=4, kind="box",
                    color=AZUL, boxprops={"alpha": 0.6},
                    sharey=False, height=2.8, aspect=0.7)
    g.set_titles("{col_name}")
    g.set_axis_labels("", "Valor")
    g.set(xticks=[])
    g.figure.suptitle(TITULOS["box_geral_painel"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "box_geral_painel")

    # 3.6.2 Separado por grupo
    g = sns.catplot(data=longo, x=GRUPO, y="Valor", col="Variavel", col_wrap=4,
                    kind="box", order=ORDEM_GRUPO, hue=GRUPO, hue_order=ORDEM_GRUPO,
                    palette=PALETA, legend=False, boxprops={"alpha": 0.7},
                    sharey=False, height=2.8, aspect=0.9)
    g.set_titles("{col_name}")
    g.set_axis_labels("", "Valor")
    g.figure.suptitle(TITULOS["box_grupo"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "box_grupo")


# ---------------------------------------------------------------------
# Outras categóricas (Gender, Married, Ethnicity) sem efeito no saldo
# ---------------------------------------------------------------------

def outras_categoricas():
    # No 00_setup essas colunas viraram 0/1 e dummies; aqui voltam a texto para o gráfico
    dummies_etnia = [c for c in df.columns if c.startswith("Ethnicity_")]
    cat = pd.DataFrame({
        "Gender":    df["Female"].map({0: "Male", 1: "Female"}),
        "Married":   df["Married"].map({0: "No", 1: "Yes"}),
        "Ethnicity": df[dummies_etnia].idxmax(axis=1).str.replace("Ethnicity_", "", regex=False),
        VAR_Y:       df[VAR_Y],
    })

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, col in zip(axes, ["Gender", "Married", "Ethnicity"]):
        sns.boxplot(data=cat, x=col, y=VAR_Y, color=AZUL, boxprops={"alpha": 0.6}, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel(_eixo(VAR_Y))
    fig.suptitle(TITULOS["categoricas"], fontweight="bold", color=AZUL)
    fig.tight_layout()
    _salvar(fig, "categoricas")

    # Testes: teste t para 2 grupos, ANOVA para 3
    for col in ["Gender", "Married", "Ethnicity"]:
        grupos = [g[VAR_Y].values for _, g in cat.groupby(col)]
        if len(grupos) == 2:
            p = stats.ttest_ind(*grupos, equal_var=False).pvalue
        else:
            p = stats.f_oneway(*grupos).pvalue
        print(col, round(p, 3), cat.groupby(col)[VAR_Y].mean().round(0).to_dict())


# ---------------------------------------------------------------------
# 3.7 Correlação e matriz de dispersão
# ---------------------------------------------------------------------

def _mostra_cor(x, y, **kw):
    r = np.corrcoef(x, y)[0, 1]
    ax = plt.gca()
    ax.annotate(f"{r:.2f}", xy=(0.5, 0.5), xycoords="axes fraction",
                ha="center", va="center", fontsize=8 + 10 * abs(r))
    ax.set_axis_off()


def _mostra_cor_grupo(x, y, color=None, **kw):
    r = np.corrcoef(x, y)[0, 1]
    ax = plt.gca()
    # cor do primeiro grupo em cima, do segundo embaixo
    posicao = 0.68 if same_color(color, CORES_GRUPO[0]) else 0.32
    ax.annotate(f"{r:.2f}", xy=(0.5, posicao), xycoords="axes fraction",
                ha="center", va="center", color=color, fontsize=8 + 8 * abs(r))
    ax.set_axis_off()


def correlacao_e_matriz():
    dfr = _df_rotulado()

    # --- Correlação: tabela e mapa de calor
    matriz_cor = df[NUMERICAS].corr()
    print(matriz_cor.round(3))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(matriz_cor, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title(TITULOS["heatmap"], fontweight="bold", color=AZUL)
    fig.tight_layout()
    _salvar(fig, "heatmap")

    # --- 3.7.1 Matriz de dispersão geral
    g = sns.PairGrid(df[NUMERICAS], height=1.5, diag_sharey=False)
    g.map_lower(sns.scatterplot, color=AZUL, alpha=0.5, s=12)   # abaixo: dispersões
    g.map_diag(sns.histplot, kde=True, color=AZUL, alpha=0.4)   # diagonal: distribuição
    g.map_upper(_mostra_cor)                                    # acima: correlação
    g.figure.suptitle(TITULOS["matriz_geral"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "matriz_geral")

    # --- 3.7.2 Matriz de dispersão separada por grupo
    g = sns.PairGrid(dfr[NUMERICAS + [GRUPO]], hue=GRUPO, hue_order=ORDEM_GRUPO,
                     palette=PALETA, height=1.5, diag_sharey=False)
    g.map_lower(sns.scatterplot, alpha=0.6, s=12)
    g.map_diag(sns.kdeplot, fill=True, alpha=0.3, common_norm=False)
    g.map_upper(_mostra_cor_grupo)
    g.add_legend()
    g.figure.suptitle(TITULOS["matriz_grupo"], fontweight="bold", color=AZUL, y=1.02)
    _salvar(g, "matriz_grupo")

    # Correlação com a variável resposta dentro de cada grupo (tabela)
    print(dfr.groupby(GRUPO)[NUMERICAS].corr()[VAR_Y].unstack().round(2))


# ---------------------------------------------------------------------
# 3.8 Paradoxo de Simpson
# ---------------------------------------------------------------------

def paradoxo_simpson():
    dfr = _df_rotulado()
    x, y = VAR_X_SIMPSON, VAR_Y

    # 3.8.1 Visão geral
    r = df[x].corr(df[y])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=dfr, x=x, y=y, color=AZUL, s=30, alpha=0.6, ax=ax)
    sns.regplot(data=dfr, x=x, y=y, scatter=False, ci=None, color=VERMELHO, ax=ax)
    ax.set_title(TITULOS["simpson_geral"].format(x=x, y=y, r=r), fontweight="bold", color=AZUL)
    ax.set_ylabel(_eixo(y))
    fig.tight_layout()
    _salvar(fig, "simpson_geral")

    # 3.8.2 Separado por grupo: correlação em cada grupo + gráfico
    print(dfr.groupby(GRUPO).apply(lambda d: round(d[x].corr(d[y]), 3),
                                   include_groups=False))

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=dfr, x=x, y=y, hue=GRUPO, hue_order=ORDEM_GRUPO,
                    palette=PALETA, s=30, alpha=0.7, ax=ax)
    for grupo, d in dfr.groupby(GRUPO):                          # reta de cada grupo
        sns.regplot(data=d, x=x, y=y, scatter=False, ci=None,
                    color=PALETA[grupo], ax=ax)
    sns.regplot(data=dfr, x=x, y=y, scatter=False, ci=None,      # reta geral
                color="black", line_kws={"linestyle": "--"}, ax=ax)
    ax.set_title(TITULOS["simpson_grupo"].format(x=x, y=y), fontweight="bold", color=AZUL)
    ax.set_ylabel(_eixo(y))
    fig.tight_layout()
    _salvar(fig, "simpson_grupo")


# ---------------------------------------------------------------------
# 4. Treino e teste (a divisão em si está no 00_setup.py)
# ---------------------------------------------------------------------

def conferir_treino_teste():
    print(treino.shape)   # (280, 13)
    print(teste.shape)    # (120, 13)

    # Conferindo se os grupos aparecem nas duas bases em proporções parecidas
    print(treino[GRUPO].value_counts(normalize=True).round(2).rename(index=ROTULOS_GRUPO))
    print(teste[GRUPO].value_counts(normalize=True).round(2).rename(index=ROTULOS_GRUPO))


# ---------------------------------------------------------------------
# Execução: comente as linhas das partes que não quer rodar agora
# ---------------------------------------------------------------------

def main():
    conhecer_dados()
    resumo_estatistico()
    tabelas()
    graficos_dispersao()
    histogramas()
    boxplots()
    outras_categoricas()
    correlacao_e_matriz()
    paradoxo_simpson()
    conferir_treino_teste()


if __name__ == "__main__":
    main()
