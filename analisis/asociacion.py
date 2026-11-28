import json
import os
from datetime import datetime
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

CARPETA_RESULTADOS = os.path.join("resultados", "asociacion")


def preparar_datos_transaccionales(df, columnas_seleccionadas, modo="columnas_binarias", separador=","):
    """
    Convierte el DataFrame a una matriz booleana (True/False) apta para Apriori y FP-Growth.
    """
    if not columnas_seleccionadas:
        raise ValueError("Selecciona al menos una columna para generar reglas de asociación.")

    sub_df = df[columnas_seleccionadas].copy()

    if modo == "canasta_texto":
        col = columnas_seleccionadas[0]
        transacciones = []
        for valor in sub_df[col].dropna().astype(str):
            items = [item.strip() for item in valor.split(separador) if item.strip()]
            if items:
                transacciones.append(set(items))

        if not transacciones:
            raise ValueError("No se encontraron ítems válidos en la columna de texto seleccionada.")

        todos_los_items = sorted({item for tx in transacciones for item in tx})
        matriz = pd.DataFrame(
            [{item: (item in tx) for item in todos_los_items} for tx in transacciones],
            dtype=bool
        )
        return matriz

    # Modo 'columnas_binarias': codifica categóricas y convierte valores > 0 o True en booleano
    df_encoded = pd.get_dummies(sub_df, drop_first=False)
    matriz = df_encoded.apply(lambda serie: pd.to_numeric(serie, errors="coerce").fillna(0) > 0).astype(bool)

    if matriz.empty or matriz.shape[1] == 0:
        raise ValueError("No se pudo construir una matriz transaccional válida con las columnas elegidas.")

    return matriz


def generar_reglas_asociacion(
    df,
    columnas_seleccionadas,
    algoritmo="apriori",
    min_soporte=0.1,
    min_confianza=0.5,
    min_lift=0.0,
    modo_preparacion="columnas_binarias",
    separador=","
):
    """
    Genera reglas de asociación usando 'apriori' o 'fpgrowth' y devuelve un DataFrame
    con antecedentes, consecuentes, soporte, confianza y lift.
    """
    matriz = preparar_datos_transaccionales(
        df=df,
        columnas_seleccionadas=columnas_seleccionadas,
        modo=modo_preparacion,
        separador=separador
    )

    alg = algoritmo.lower().strip()
    if alg == "fpgrowth":
        itemsets_frecuentes = fpgrowth(matriz, min_support=min_soporte, use_colnames=True)
    else:
        itemsets_frecuentes = apriori(matriz, min_support=min_soporte, use_colnames=True)

    columnas_salida = ["antecedentes", "consecuentes", "soporte", "confianza", "lift"]
    if itemsets_frecuentes.empty:
        return pd.DataFrame(columns=columnas_salida)

    reglas = association_rules(itemsets_frecuentes, metric="confidence", min_threshold=min_confianza)
    if reglas.empty:
        return pd.DataFrame(columns=columnas_salida)

    reglas = reglas[reglas["lift"] >= min_lift].copy()
    if reglas.empty:
        return pd.DataFrame(columns=columnas_salida)

    df_reglas = pd.DataFrame({
        "antecedentes": reglas["antecedents"].apply(lambda x: ", ".join(sorted(list(x)))),
        "consecuentes": reglas["consequents"].apply(lambda x: ", ".join(sorted(list(x)))),
        "soporte": reglas["support"].round(4),
        "confianza": reglas["confidence"].round(4),
        "lift": reglas["lift"].round(4),
    })

    return df_reglas.reset_index(drop=True)


def filtrar_y_ordenar_reglas(
    df_reglas,
    texto_antecedente="",
    texto_consecuente="",
    confianza_min=0.0,
    lift_min=0.0,
    ordenar_por="lift",
    ascendente=False
):
    """
    Filtra por antecedente, consecuente, confianza mínima y lift mínimo, y ordena por métrica o texto.
    """
    columnas_salida = ["antecedentes", "consecuentes", "soporte", "confianza", "lift"]
    if df_reglas is None or df_reglas.empty:
        return pd.DataFrame(columns=columnas_salida)

    df_res = df_reglas.copy()

    if texto_antecedente.strip():
        df_res = df_res[
            df_res["antecedentes"].str.contains(texto_antecedente.strip(), case=False, na=False)
        ]

    if texto_consecuente.strip():
        df_res = df_res[
            df_res["consecuentes"].str.contains(texto_consecuente.strip(), case=False, na=False)
        ]

    df_res = df_res[
        (df_res["confianza"] >= confianza_min) & (df_res["lift"] >= lift_min)
    ]

    col_orden = ordenar_por if ordenar_por in columnas_salida else "lift"
    return df_res.sort_values(by=col_orden, ascending=ascendente).reset_index(drop=True)


def guardar_resultado_asociacion(nombre, df_reglas, parametros):
    """
    Guarda un conjunto de reglas en JSON dentro de resultados/asociacion.
    """
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_limpio = "".join(c for c in nombre.strip() if c.isalnum() or c in (" ", "_", "-")).strip()
    if not nombre_limpio:
        nombre_limpio = f"reglas_{timestamp}"

    archivo_id = f"{timestamp}_{nombre_limpio.replace(' ', '_')}.json"
    ruta = os.path.join(CARPETA_RESULTADOS, archivo_id)

    contenido = {
        "id": archivo_id,
        "nombre": nombre_limpio,
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "parametros": parametros,
        "total_reglas": len(df_reglas),
        "reglas": df_reglas.to_dict(orient="records"),
    }

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(contenido, f, ensure_ascii=False, indent=2)

    return archivo_id


def listar_resultados_asociacion():
    """
    Retorna la lista de resultados guardados ordenados del más reciente al más antiguo.
    """
    if not os.path.exists(CARPETA_RESULTADOS):
        return []

    items = []
    for fname in sorted(os.listdir(CARPETA_RESULTADOS), reverse=True):
        if fname.endswith(".json"):
            ruta = os.path.join(CARPETA_RESULTADOS, fname)
            try:
                with open(ruta, "r", encoding="utf-8") as f:
                    data = json.load(f)
                items.append({
                    "id": fname,
                    "nombre": data.get("nombre", fname),
                    "fecha": data.get("fecha", ""),
                    "total_reglas": data.get("total_reglas", 0),
                    "parametros": data.get("parametros", {}),
                })
            except Exception:
                continue
    return items


def cargar_resultado_asociacion(archivo_id):
    """
    Carga un resultado guardado y devuelve (metadata, df_reglas).
    """
    ruta = os.path.join(CARPETA_RESULTADOS, archivo_id)
    if not os.path.exists(ruta):
        return None, pd.DataFrame(columns=["antecedentes", "consecuentes", "soporte", "confianza", "lift"])

    with open(ruta, "r", encoding="utf-8") as f:
        data = json.load(f)

    df_reglas = pd.DataFrame(data.get("reglas", []))
    return data, df_reglas


def eliminar_resultado_asociacion(archivo_id):
    """
    Elimina un archivo de resultado guardado.
    """
    ruta = os.path.join(CARPETA_RESULTADOS, archivo_id)
    if os.path.exists(ruta) and archivo_id.endswith(".json"):
        os.remove(ruta)
        return True
    return False