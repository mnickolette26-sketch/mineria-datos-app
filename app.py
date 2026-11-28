from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

from analisis.procesamiento import (
    validar_y_cargar_csv,
    limpiar_datos,
    obtener_resumen_estadistico,
)
from analisis.asociacion import (
    generar_reglas_asociacion,
    filtrar_y_ordenar_reglas,
    guardar_resultado_asociacion,
    listar_resultados_asociacion,
    cargar_resultado_asociacion,
    eliminar_resultado_asociacion,
)
from analisis.dashboard import graficar_resultados_modelos

# Configuración inicial de la página web
st.set_page_config(page_title="Minería de Datos - App", layout="wide")


def aplicar_estilo_rojo_negro():
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #0B0B0D;
                color: #F5F5F5;
            }

            [data-testid="stSidebar"] {
                background-color: #111114;
                border-right: 1px solid #8B0000;
            }

            h1, h2, h3, h4 {
                color: #FFFFFF;
                font-weight: 600;
            }

            h1 {
                border-left: 6px solid #E11D2E;
                padding-left: 12px;
            }

            [data-testid="stVerticalBlockBorderWrapper"],
            [data-testid="stDataFrame"],
            .stAlert {
                background-color: #141418;
                border-radius: 8px;
                border: 1px solid #3A1014;
                color: #F5F5F5;
            }

            .stButton > button,
            [data-testid="stDownloadButton"] > button {
                background-color: #D90429;
                color: #FFFFFF;
                border: 1px solid #FF2A4B;
                border-radius: 6px;
                font-weight: 600;
                padding: 0.45rem 1rem;
                transition: background-color 0.2s ease, border-color 0.2s ease;
            }

            .stButton > button:hover,
            [data-testid="stDownloadButton"] > button:hover {
                background-color: #8F031B;
                border-color: #FF4D6D;
                color: #FFFFFF;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 8px;
                background-color: #141418;
                padding: 6px 10px;
                border-radius: 8px;
                border: 1px solid #3A1014;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 6px;
                padding: 6px 14px;
                color: #D4D4D8;
                background-color: transparent;
                font-weight: 500;
            }

            .stTabs [aria-selected="true"] {
                background-color: #D90429 !important;
                color: #FFFFFF !important;
                font-weight: 600;
            }

            [data-baseweb="select"] > div,
            input,
            textarea {
                background-color: #18181D !important;
                color: #FFFFFF !important;
                border-color: #3A1014 !important;
            }

            [data-baseweb="select"] > div:focus-within,
            input:focus,
            textarea:focus {
                border-color: #FF2A4B !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def generar_informe_csv(
    nombre_archivo,
    df_original,
    df_limpio=None,
    acc_arbol=None,
    df_reglas=None,
):
    lineas = [
        "# Informe de Procesamiento — Archivo CSV Original",
        f"**Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Archivo original:** `{nombre_archivo or 'Sin nombre'}`",
        "",
        "## 1. Resumen del CSV Original",
    ]

    if df_original is not None:
        nulos_orig = int(df_original.isnull().sum().sum())
        dup_orig = int(df_original.duplicated().sum())
        lineas.extend([
            f"- **Dimensiones iniciales:** {df_original.shape[0]} filas × {df_original.shape[1]} columnas.",
            f"- **Columnas:** {', '.join(df_original.columns.astype(str))}.",
            f"- **Valores nulos detectados:** {nulos_orig}.",
            f"- **Filas duplicadas detectadas:** {dup_orig}.",
        ])
    else:
        lineas.append("- No se cargó un archivo CSV original.")

    lineas.extend(["", "## 2. Qué se hizo en la Limpieza Automática"])
    if df_limpio is not None and df_original is not None:
        eliminadas = df_original.shape[0] - df_limpio.shape[0]
        nulos_limpios = int(df_limpio.isnull().sum().sum())
        lineas.extend([
            "- Se eliminaron filas completamente duplicadas.",
            "- En columnas de texto se limpiaron espacios sobrantes y se completaron valores nulos con `'Desconocido'`.",
            "- En columnas numéricas se imputaron valores faltantes con la mediana.",
            f"- **Dimensiones tras limpieza:** {df_limpio.shape[0]} filas × {df_limpio.shape[1]} columnas (diferencia de {eliminadas} filas).",
            f"- **Valores nulos restantes:** {nulos_limpios}.",
        ])
    else:
        lineas.append("- La limpieza automática aún no se ha ejecutado sobre los datos.")

    lineas.extend(["", "## 3. Análisis y Modelos Aplicados"])
    lineas.append(
        f"- **Árbol de Decisión:** {'Entrenado (Accuracy: ' + f'{acc_arbol:.4f}' + ')' if acc_arbol is not None else 'Aún no entrenado'}."
    )
    if df_reglas is not None and not df_reglas.empty:
        lineas.append(f"- **Reglas de Asociación:** {len(df_reglas)} reglas generadas/cargadas.")
    else:
        lineas.append("- **Reglas de Asociación:** Sin reglas activas.")

    return "\n".join(lineas)


aplicar_estilo_rojo_negro()

if "seccion_activa" not in st.session_state:
    st.session_state["seccion_activa"] = "Ver Datos originales"

secciones = [
    "Ver Datos originales",
    "Ver datos limpios",
    "Ver Análisis Exploratorio de Datos",
    "Visualizaciones",
    "Módulo de Árbol de Decisión",
    "Módulo de Reglas de Asociación",
    "Resumen Comparativo de Modelos",
]

# --- PANEL LATERAL IZQUIERDO: CARGA CSV, LIMPIEZA, SECCIONES E INFORME ---
with st.sidebar:
    st.header("1. Carga CSV")
    uploaded_file = st.file_uploader("Elige un archivo CSV", type=["csv"])

    if uploaded_file is not None:
        df_cargado, error = validar_y_cargar_csv(uploaded_file)
        if error is not None:
            st.error(error)
            st.session_state.pop("df_original", None)
        else:
            st.session_state["df_original"] = df_cargado
            st.session_state["nombre_csv"] = uploaded_file.name
            st.success("CSV cargado correctamente.")

    st.markdown("---")
    st.header("2. Limpieza Automática de Datos")
    if st.session_state.get("df_original") is not None:
        if st.button("Ejecutar Limpieza Automática", use_container_width=True):
            df_limpio = limpiar_datos(st.session_state["df_original"])
            st.session_state["df_limpio"] = df_limpio
            st.success("Datos limpiados correctamente.")
    else:
        st.caption("Primero sube un archivo CSV.")

    st.markdown("---")
    st.header("Secciones")
    for sec in secciones:
        es_activa = st.session_state["seccion_activa"] == sec
        if st.button(
            sec,
            key=f"nav_sidebar_{sec}",
            use_container_width=True,
            type="primary" if es_activa else "secondary",
        ):
            st.session_state["seccion_activa"] = sec
            st.rerun()

    st.markdown("---")
    st.header("Informe")
    if st.session_state.get("df_original") is not None:
        nombre_csv = st.session_state.get("nombre_csv", "dataset.csv")
        informe_md = generar_informe_csv(
            nombre_archivo=nombre_csv,
            df_original=st.session_state.get("df_original"),
            df_limpio=st.session_state.get("df_limpio"),
            acc_arbol=st.session_state.get("acc_arbol"),
            df_reglas=st.session_state.get("asoc_reglas"),
        )
        st.download_button(
            label="Descargar Informe CSV (.md)",
            data=informe_md.encode("utf-8"),
            file_name=f"informe_{nombre_csv.replace('.csv', '')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.caption("Sube un CSV para habilitar el informe.")

# --- ÁREA PRINCIPAL ---
st.title("Plataforma Web de Minería de Datos")

seccion = st.session_state["seccion_activa"]
df_orig = st.session_state.get("df_original")
df_l = st.session_state.get("df_limpio")

if seccion == "Ver Datos originales":
    st.subheader("Ver Datos originales")
    if df_orig is None:
        st.info("Sube un archivo CSV en el panel izquierdo para ver los datos originales.")
    else:
        st.dataframe(df_orig, use_container_width=True)

elif seccion == "Ver datos limpios":
    st.subheader("Ver datos limpios")
    if df_l is None:
        st.info("Ejecuta la 'Limpieza Automática de Datos' en el panel izquierdo para ver este resultado.")
    else:
        st.dataframe(df_l, use_container_width=True)

elif seccion == "Ver Análisis Exploratorio de Datos":
    st.subheader("Ver Análisis Exploratorio de Datos (EDA)")
    if df_l is None:
        st.info("Primero limpia los datos en el panel izquierdo para generar el EDA.")
    else:
        resumen_num, info_col = obtener_resumen_estadistico(df_l)
        c1, c2 = st.columns(2)
        with c1:
            st.write("#### Estructura y Tipos de Datos")
            st.dataframe(info_col, use_container_width=True)
        with c2:
            st.write("#### Resumen Estadístico (Numéricas)")
            st.dataframe(resumen_num, use_container_width=True)

elif seccion == "Visualizaciones":
    st.subheader("Visualizaciones")
    if df_l is None:
        st.info("Primero limpia los datos en el panel izquierdo para ver las visualizaciones.")
    else:
        columnas_numericas = df_l.select_dtypes(include="number").columns
        if len(columnas_numericas) > 0:
            col_seleccionada = st.selectbox(
                "Selecciona una columna numérica para graficar su distribución:",
                columnas_numericas,
            )
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(df_l[col_seleccionada], kde=True, ax=ax, color="#D90429")
            ax.set_title(f"Distribución de {col_seleccionada}")
            st.pyplot(fig)
        else:
            st.info("El dataset no contiene columnas numéricas para graficar distribuciones.")

elif seccion == "Módulo de Árbol de Decisión":
    st.subheader("Módulo de Árbol de Decisión (RF3)")
    if df_l is None:
        st.info("Primero limpia los datos en el panel izquierdo para entrenar el modelo.")
    else:
        columnas_disponibles = df_l.columns.tolist()
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            variable_objetivo = st.selectbox(
                "Selecciona la Variable Objetivo (y):",
                columnas_disponibles,
            )
        with col_t2:
            variables_predictoras = st.multiselect(
                "Selecciona las Variables Predictoras (X):",
                [c for c in columnas_disponibles if c != variable_objetivo],
            )

        if variable_objetivo and variables_predictoras:
            max_depth = st.slider("Profundidad máxima del árbol (max_depth):", 1, 20, 5)
            test_size = st.slider("Proporción de prueba (Test Split):", 0.1, 0.5, 0.2)

            if st.button("Entrenar Árbol de Decisión"):
                try:
                    X = df_l[variables_predictoras]
                    y = df_l[variable_objetivo]

                    X = pd.get_dummies(X, drop_first=True)
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42
                    )

                    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
                    clf.fit(X_train, y_train)
                    y_pred = clf.predict(X_test)

                    acc = accuracy_score(y_test, y_pred)
                    st.session_state["acc_arbol"] = acc

                    st.success(f"¡Modelo entrenado con éxito! Exactitud (Accuracy): {acc:.4f}")
                    st.write("#### Métricas de Evaluación")
                    st.text(classification_report(y_test, y_pred))

                    st.write("#### Visualización del Árbol de Decisión")
                    fig_tree, ax_tree = plt.subplots(figsize=(12, 8))
                    plot_tree(
                        clf,
                        feature_names=list(X.columns),
                        class_names=[str(c) for c in clf.classes_],
                        filled=True,
                        ax=ax_tree,
                    )
                    st.pyplot(fig_tree)
                except Exception as e:
                    st.error(f"Error al entrenar el modelo: {e}")

elif seccion == "Módulo de Reglas de Asociación":
    st.subheader("Módulo de Reglas de Asociación (RF4)")
    if df_l is None:
        st.info("Primero limpia los datos en el panel izquierdo para generar reglas.")
    else:
        tab_asoc_gen, tab_asoc_guardados = st.tabs([
            "Generar, Filtrar y Ordenar Reglas",
            "Gestión de Resultados Guardados",
        ])

        with tab_asoc_gen:
            col_a1, col_a2, col_a3 = st.columns(3)
            with col_a1:
                algoritmo_asoc = st.selectbox(
                    "Algoritmo:",
                    ["apriori", "fpgrowth"],
                    format_func=lambda x: "Apriori" if x == "apriori" else "FP-Growth",
                    key="asoc_algoritmo",
                )
            with col_a2:
                modo_asoc = st.selectbox(
                    "Tipo de columnas:",
                    ["columnas_binarias", "canasta_texto"],
                    format_func=lambda x: (
                        "Columnas / Categóricas"
                        if x == "columnas_binarias"
                        else "Texto con ítems (canasta)"
                    ),
                    key="asoc_modo",
                )
            with col_a3:
                sep_asoc = st.text_input("Separador de ítems:", value=",", key="asoc_separador")

            if modo_asoc == "canasta_texto":
                cols_asoc = st.multiselect(
                    "Selecciona la columna con ítems:",
                    df_l.columns.tolist(),
                    max_selections=1,
                    key="asoc_cols_canasta",
                )
            else:
                cols_asoc = st.multiselect(
                    "Selecciona las columnas para el análisis:",
                    df_l.columns.tolist(),
                    key="asoc_cols_binarias",
                )

            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                min_sup = st.slider(
                    "Soporte mínimo:",
                    min_value=0.01,
                    max_value=1.0,
                    value=0.1,
                    step=0.01,
                    key="asoc_min_sup",
                )
            with col_p2:
                min_conf = st.slider(
                    "Confianza mínima:",
                    min_value=0.05,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    key="asoc_min_conf",
                )
            with col_p3:
                min_lift_gen = st.number_input(
                    "Lift mínimo al generar:",
                    min_value=0.0,
                    value=1.0,
                    step=0.1,
                    key="asoc_min_lift",
                )

            if st.button("Generar Reglas", key="btn_generar_reglas"):
                try:
                    reglas_generadas = generar_reglas_asociacion(
                        df=df_l,
                        columnas_seleccionadas=cols_asoc,
                        algoritmo=algoritmo_asoc,
                        min_soporte=min_sup,
                        min_confianza=min_conf,
                        min_lift=min_lift_gen,
                        modo_preparacion=modo_asoc,
                        separador=sep_asoc,
                    )
                    st.session_state["asoc_reglas"] = reglas_generadas
                    st.session_state["asoc_meta"] = {
                        "algoritmo": algoritmo_asoc,
                        "modo": modo_asoc,
                        "columnas": cols_asoc,
                        "min_soporte": min_sup,
                        "min_confianza": min_conf,
                        "min_lift": min_lift_gen,
                    }
                    st.success(f"Se generaron {len(reglas_generadas)} reglas de asociación.")
                except Exception as e:
                    st.error(f"Error al generar reglas: {e}")

            if "asoc_reglas" in st.session_state:
                st.write("#### Filtrar y Ordenar Reglas")
                col_f1, col_f2, col_f3, col_f4 = st.columns(4)
                with col_f1:
                    buscar_ant = st.text_input("Filtrar antecedente:", key="asoc_buscar_ant")
                with col_f2:
                    buscar_cons = st.text_input("Filtrar consecuente:", key="asoc_buscar_cons")
                with col_f3:
                    col_orden = st.selectbox(
                        "Ordenar por:",
                        ["lift", "confianza", "soporte", "antecedentes", "consecuentes"],
                        key="asoc_orden_col",
                    )
                with col_f4:
                    orden_asc = st.checkbox("Ascendente", value=False, key="asoc_orden_asc")

                reglas_mostradas = filtrar_y_ordenar_reglas(
                    df_reglas=st.session_state["asoc_reglas"],
                    texto_antecedente=buscar_ant,
                    texto_consecuente=buscar_cons,
                    ordenar_por=col_orden,
                    ascendente=orden_asc,
                )

                st.dataframe(reglas_mostradas, use_container_width=True)

                st.write("#### Guardar Resultado")
                col_g1, col_g2 = st.columns([3, 1])
                with col_g1:
                    nombre_guardado = st.text_input(
                        "Nombre del conjunto de reglas:",
                        placeholder="Ej. Reglas_compras_soporte_01",
                        key="asoc_nombre_guardar",
                    )
                with col_g2:
                    st.write("")
                    st.write("")
                    if st.button("Guardar Reglas", key="btn_guardar_reglas"):
                        archivo_id = guardar_resultado_asociacion(
                            nombre=nombre_guardado,
                            df_reglas=reglas_mostradas,
                            parametros=st.session_state.get("asoc_meta", {}),
                        )
                        st.success(f"Resultado guardado como `{archivo_id}`.")

        with tab_asoc_guardados:
            guardados = listar_resultados_asociacion()
            if not guardados:
                st.info("Todavía no hay resultados de asociación guardados.")
            else:
                mapa_guardados = {
                    f"{item['nombre']} | {item['fecha']} | {item['total_reglas']} reglas": item["id"]
                    for item in guardados
                }
                etiqueta_sel = st.selectbox(
                    "Resultados guardados:",
                    list(mapa_guardados.keys()),
                    key="asoc_lista_guardados",
                )
                id_seleccionado = mapa_guardados[etiqueta_sel]

                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    if st.button("Cargar y Ver Resultado", key="btn_cargar_asoc"):
                        meta, df_cargado = cargar_resultado_asociacion(id_seleccionado)
                        if meta is not None:
                            st.session_state["asoc_reglas"] = df_cargado
                            st.success(f"Cargado: **{meta['nombre']}**")
                            st.json(meta.get("parametros", {}))
                            st.dataframe(df_cargado, use_container_width=True)
                with col_b2:
                    if st.button("Eliminar Resultado", key="btn_eliminar_asoc"):
                        if eliminar_resultado_asociacion(id_seleccionado):
                            st.warning("Resultado eliminado.")
                            st.rerun()

elif seccion == "Resumen Comparativo de Modelos":
    st.subheader("Resumen Comparativo de Modelos")
    fig_modelos = graficar_resultados_modelos(
        acc_arbol=st.session_state.get("acc_arbol"),
        df_reglas=st.session_state.get("asoc_reglas"),
    )
    st.pyplot(fig_modelos)