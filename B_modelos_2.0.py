import importlib
import os

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor

CRITERIO_FINAL = "bic"

VARIAVEIS_BASE = [
    "Income",
    "Cards",
    "Age",
    "Education",
    "Student",
    "Married",
    "Female",
    "Ethnicity_African American",
    "Ethnicity_Asian",
]


def montar_formula(variaveis):
    if len(variaveis) == 0:
        return "Balance ~ 1"
    partes = [f"Q('{v}')" for v in variaveis]
    return "Balance ~ " + " + ".join(partes)


def ajustar(variaveis, dados):
    formula = montar_formula(variaveis)
    return smf.ols(formula, data=dados).fit()


def pegar_nota(modelo, criterio):
    if criterio == "aic":
        return modelo.aic
    return modelo.bic


def selecao_automatica(criterio, candidatas, dados):
    escolhidas = []
    nota_atual = pegar_nota(ajustar(escolhidas, dados), criterio)
    caminho = [("início", nota_atual)]

    print(f"\nSeleção por {criterio.upper()}")
    print(f"Começo (só intercepto): {nota_atual:.1f}")

    while True:
        tentativas = []

        for variavel in candidatas:
            if variavel in escolhidas:
                acao = "saiu"
                novas = [v for v in escolhidas if v != variavel]
            else:
                acao = "entrou"
                novas = escolhidas + [variavel]

            nota = pegar_nota(ajustar(novas, dados), criterio)
            tentativas.append((nota, acao, variavel, novas))

        melhor = min(tentativas, key=lambda t: t[0])
        nota, acao, variavel, novas = melhor

        if nota >= nota_atual:
            break

        escolhidas = novas
        nota_atual = nota
        caminho.append((f"{variavel} {acao}", nota))
        print(f"{variavel} {acao}: {criterio.upper()} = {nota:.1f}")

    print("Variáveis finais:", escolhidas)
    return ajustar(escolhidas, dados), caminho


def calcular_vif(modelo):
    matriz = modelo.model.exog
    nomes = modelo.model.exog_names
    resultado = {}

    for i, nome in enumerate(nomes):
        if nome == "Intercept":
            continue
        limpo = nome.replace("Q('", "").replace("')", "")
        resultado[limpo] = variance_inflation_factor(matriz, i)

    return pd.Series(resultado).round(2).sort_values(ascending=False)


def get_modelo_final():
    treino = importlib.import_module("padrao").treino
    with open("modelo_final.txt") as arquivo:
        formula = arquivo.read()
    return smf.ols(formula, data=treino).fit()


if __name__ == "__main__":
    treino = importlib.import_module("padrao").treino
    os.makedirs("figuras", exist_ok=True)

    m1 = ajustar(["Rating"], treino)
    m2 = ajustar(["Income", "Rating"], treino)
    m3_rating = ajustar(VARIAVEIS_BASE + ["Rating"], treino)
    m3_limit = ajustar(VARIAVEIS_BASE + ["Limit"], treino)

    if m3_limit.aic < m3_rating.aic:
        escolhida = "Limit"
    else:
        escolhida = "Rating"

    modelos = {
        "M1": m1,
        "M2": m2,
        "M3 (Rating)": m3_rating,
        "M3 (Limit)": m3_limit,
    }

    comparacao = pd.DataFrame(
        {
            "R2": [m.rsquared for m in modelos.values()],
            "R2_ajustado": [m.rsquared_adj for m in modelos.values()],
            "AIC": [m.aic for m in modelos.values()],
            "BIC": [m.bic for m in modelos.values()],
        },
        index=modelos.keys(),
    ).round(3)

    print("\nComparação dos modelos")
    print(comparacao)
    print(f"\nVariável mantida (menor AIC no M3): {escolhida}")

    print("\nTeste F entre modelos aninhados (M1, M2, M3 com Rating)")
    print(anova_lm(m1, m2, m3_rating))

    fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
    for eixo, criterio in zip(eixos, ["AIC", "BIC"]):
        valores = comparacao[criterio]
        eixo.bar(comparacao.index, valores, color="steelblue")
        eixo.set_ylim(valores.min() - 50, valores.max() + 50)
        eixo.set_title(f"{criterio} (menor é melhor)")
        eixo.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig("figuras/B_01_aic_bic.png", dpi=150)
    plt.show()

    candidatas = VARIAVEIS_BASE + [escolhida]
    modelo_aic, caminho_aic = selecao_automatica("aic", candidatas, treino)
    modelo_bic, caminho_bic = selecao_automatica("bic", candidatas, treino)

    fig, eixos = plt.subplots(1, 2, figsize=(10, 4))
    caminhos = [("AIC", caminho_aic), ("BIC", caminho_bic)]
    for eixo, (criterio, caminho) in zip(eixos, caminhos):
        rotulos = [passo for passo, _ in caminho]
        notas = [nota for _, nota in caminho]
        eixo.plot(rotulos, notas, marker="o", color="steelblue")
        eixo.set_title(f"Caminho da seleção por {criterio}")
        eixo.set_ylabel(criterio)
        eixo.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig("figuras/B_04_caminho_selecao.png", dpi=150)
    plt.show()

    com_ambas = ajustar(VARIAVEIS_BASE + ["Limit", "Rating"], treino)
    vif_ambas = calcular_vif(com_ambas)
    print("\nVIF com Limit e Rating juntos")
    print(vif_ambas)

    m3_escolhida = m3_limit if escolhida == "Limit" else m3_rating
    print(f"\nVIF do M3 (só {escolhida})")
    print(calcular_vif(m3_escolhida))

    plt.figure(figsize=(7, 4))
    plt.barh(vif_ambas.index[::-1], vif_ambas.values[::-1], color="steelblue")
    plt.axvline(10, color="red", linestyle="--", label="limite 10")
    plt.xlabel("VIF")
    plt.title("VIF com Limit e Rating juntos")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figuras/B_03_vif.png", dpi=150)
    plt.show()

    if CRITERIO_FINAL == "aic":
        modelo_final = modelo_aic
    else:
        modelo_final = modelo_bic

    print(f"\nModelo final ({CRITERIO_FINAL.upper()})")
    print(modelo_final.summary())

    coeficientes = modelo_final.params.drop("Intercept")
    intervalos = modelo_final.conf_int().drop("Intercept")
    quantidade = len(coeficientes)

    fig, eixos = plt.subplots(1, quantidade, figsize=(3 * quantidade, 3))
    for eixo, nome in zip(eixos, coeficientes.index):
        valor = coeficientes[nome]
        inferior, superior = intervalos.loc[nome]
        erro = [[valor - inferior], [superior - valor]]
        eixo.errorbar(valor, 0, xerr=erro, fmt="o", capsize=4)
        eixo.axvline(0, color="gray", linestyle="--")
        eixo.set_yticks([])
        eixo.set_title(nome.replace("Q('", "").replace("')", ""))
    fig.suptitle("Coeficientes e IC de 95% (modelo final)")
    plt.tight_layout()
    plt.savefig("figuras/B_02_coeficientes.png", dpi=150)
    plt.show()

    with open("modelo_final.txt", "w") as arquivo:
        arquivo.write(modelo_final.model.formula)
    print("\nSalvo: modelo_final.txt")

    modelo = get_modelo_final()
    print(modelo.summary())
