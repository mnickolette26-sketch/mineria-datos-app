import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def aplicar_filtros_dinamicos(df, filtros_categoricos=None, filtros_numericos=None):
    """
    Aplica filtros categóricos (listas de valores) y numéricos (tuplas min, max) sobre el DataFrame.
    """
    df_filtrado = df.copy()

    if filtros_categoricos:
        for col, valores in filtros_categoricos.items():
            if col in df_filtrado.columns and valores:
                df_filtrado = df_filtrado[df_filtrado[col].isin(valores)]

    if filtros_numericos:
        for col, (v_min, v_max) in filtros_numericos.items():
            if col in df_filtrado.columns:
                df_filtrado = df_filtrado[
                    (df_filtrado[col] >= v_min) & (df_filtrado[col] <= v_max)
                ]

    return df_filtrado


def graficar_distribucion(df, columna, tipo_grafico="Histograma"):
    """
    Genera gráfico de distribución (Histograma + KDE o Boxplot) para una columna numérica.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    if tipo_grafico == "Boxplot":
        sns.boxplot(x=df[columna], ax=ax, color="#4C78A8")
        ax.set_title(f"Diagrama de Caja (Boxplot) - {columna}")
    else:
        sns.histplot(df[columna], kde=True, ax=ax, color="#4C78A8")
        ax.set_title(f"Distribución - {columna}")
    ax.set_xlabel(columna)
    plt.tight_layout()
    return fig


def graficar_correlacion(df):
    """
    Genera un mapa de calor (heatmap) de correlaciones entre variables numéricas.
    """
    cols_num = df.select_dtypes(include=["int64", "float64"]).columns
    if len(cols_num) < 2:
        return None

    corr = df[cols_num].corr()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Matriz de Correlación")
    plt.tight_layout()
    return fig


def graficar_resultados_modelos(acc_arbol=None, df_reglas=None):
    """
    Genera un gráfico resumen con los resultados disponibles de los modelos:
    - Exactitud del árbol de decisión (si existe en sesión).
    - Top 5 reglas de asociación ordenadas por Lift (si existen en sesión).
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Subgráfico 1: Árbol de decisión
    if acc_arbol is not None:
        axes[0].bar(["Exactitud (Accuracy)", "Error"], [acc_arbol, 1 - acc_arbol], color=["#2E7D32", "#C62828"])
        axes[0].set_ylim(0, 1)
        axes[0].set_title(f"Desempeño Árbol de Decisión ({acc_arbol:.2%})")
    else:
        axes[0].text(0.5, 0.5, "Sin modelo de árbol entrenado", ha="center", va="center")
        axes[0].set_title("Árbol de Decisión")
        axes[0].axis("off")

    # Subgráfico 2: Reglas de asociación (Top 5 por Lift)
    if df_reglas is not None and not df_reglas.empty:
        top_reglas = df_reglas.sort_values(by="lift", ascending=False).head(5).copy()
        etiquetas = [
            f"{a[:15]} -> {c[:15]}"
            for a, c in zip(top_reglas["antecedentes"], top_reglas["consecuentes"])
        ]
        axes[1].barh(etiquetas[::-1], top_reglas["lift"].values[::-1], color="#1565C0")
        axes[1].set_xlabel("Lift")
        axes[1].set_title("Top Reglas de Asociación (Lift)")
    else:
        axes[1].text(0.5, 0.5, "Sin reglas de asociación generadas", ha="center", va="center")
        axes[1].set_title("Reglas de Asociación")
        axes[1].axis("off")

    plt.tight_layout()
    return fig