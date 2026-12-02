import importlib
import os

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from B_modelos import get_modelo_final

CRITERIO_FINAL = "bic"

VARIAVEIS = [
    "Income",
    "Rating",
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


def selecao_automatica(criterio, dados):
    escolhidas = []
    nota_atual = pegar_nota(ajustar(escolhidas, dados), criterio)

    print(f"\nSeleção por {criterio.upper()}")
    print(f"Começo (só intercepto): {nota_atual:.1f}")

    while True:
        tentativas = []

        for variavel in VARIAVEIS:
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
        print(f"{variavel} {acao}: {criterio.upper()} = {nota:.1f}")

    print("Variáveis finais:", escolhidas)
    return ajustar(escolhidas, dados)


def calcular_vif(modelo):
    matriz = modelo.model.exog
    nomes = modelo.model.exog_names
    resultado = {}

    for i, nome in enumerate(nomes):
        if nome == "Intercept":
            continue
        resultado[nome] = variance_inflation_factor(matriz, i)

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
    m3 = ajustar(VARIAVEIS, treino)
    modelos = {"M1": m1, "M2": m2, "M3": m3}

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

    print("\nTeste F entre modelos aninhados (M1, M2, M3)")
    print(anova_lm(m1, m2, m3))

    fig, eixos = plt.subplots(1, 2, figsize=(9, 4))
    for eixo, criterio in zip(eixos, ["AIC", "BIC"]):
        valores = comparacao[criterio]
        eixo.bar(comparacao.index, valores, color="steelblue")
        eixo.set_ylim(valores.min() - 50, valores.max() + 50)
        eixo.set_title(f"{criterio} (menor é melhor)")
    plt.tight_layout()
    plt.savefig("figuras/B_01_aic_bic.png", dpi=150)
    plt.show()

    modelo_aic = selecao_automatica("aic", treino)
    modelo_bic = selecao_automatica("bic", treino)

    com_limit = ajustar(VARIAVEIS + ["Limit"], treino)
    print("\nVIF com Limit e Rating juntos")
    print(calcular_vif(com_limit))
    print("\nVIF do M3 (sem Limit)")
    print(calcular_vif(m3))

    if CRITERIO_FINAL == "aic":
        modelo_final = modelo_aic
    else:
        modelo_final = modelo_bic

    print(f"\nModelo final ({CRITERIO_FINAL.upper()})")
    print(modelo_final.summary())

    coeficientes = modelo_final.params.drop("Intercept")
    intervalos = modelo_final.conf_int().drop("Intercept")
    erro_esq = coeficientes - intervalos[0]
    erro_dir = intervalos[1] - coeficientes
    nomes = [n.replace("Q('", "").replace("')", "") for n in coeficientes.index]

    plt.figure(figsize=(7, 4))
    plt.errorbar(coeficientes, nomes, xerr=[erro_esq, erro_dir], fmt="o", capsize=4)
    plt.axvline(0, color="gray", linestyle="--")
    plt.title("Coeficientes e IC de 95% (modelo final)")
    plt.tight_layout()
    plt.savefig("figuras/B_02_coeficientes.png", dpi=150)
    plt.show()

    with open("modelo_final.txt", "w") as arquivo:
        arquivo.write(modelo_final.model.formula)
    print("\nSalvo: modelo_final.txt")

    modelo = get_modelo_final()
    print(modelo.summary())