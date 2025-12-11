from flask import Flask, render_template, request, redirect, url_for, Response
import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import io
import base64


app = Flask(__name__)

#importancion de mi configuracion
from configuracion import DATASET_PATH, HISTORIAL_PATH, MODELO_PATH, TIPO_CAMBIO_INR_MXN, REENTRENAR_CADA_N_FEEDBACKS



df_global = None
historial_global = None
clf_global = None
cols_global = None
nuevos_feedbacks = 0


def cargar_y_limpiar_dataset(path: str, tipo_cambio: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    #conversion a moneda mexicana
    if "price_inr" in df.columns:
        df["price_inr"] = pd.to_numeric(df["price_inr"], errors="coerce").fillna(0).astype(int)
    else:
        df["price"] = (
            df["price"].astype(str)
            .str.replace("₹", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df["price_inr"] = pd.to_numeric(df["price"], errors="coerce").fillna(0).astype(int)
    df["price_mx"] = (df["price_inr"] * tipo_cambio).astype(int)
    
#limpieza de la camara
    if "main_camera_mp" in df.columns:
        df["main_camera_mp"] = pd.to_numeric(df["main_camera_mp"], errors="coerce").fillna(0).astype(int)
    else:
        df["main_camera_mp"] = pd.to_numeric(
            df["camera"].astype(str).str.extract(r"(\d+)")[0],
            errors="coerce"
        ).fillna(0).astype(int)

    def limpiar_os(valor):
        if not isinstance(valor, str):
            return "desconocido"
        val = valor.lower()
        if "android" in val:
            return "android"
        elif "ios" in val:
            return "ios"
        else:
            return "desconocido"
    df["os_clean"] = df["os"].apply(limpiar_os)

    
    df["modelo"] = df["model"].astype(str)

    def asignar_categoria_mx(precio_mx):
        if precio_mx < 5000:
            return "baja"
        elif 5000 <= precio_mx <= 15000:
            return "media"
        else:
            return "alta"
    df["category_mx"] = df["price_mx"].apply(asignar_categoria_mx)

    return df


def cargar_historial(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path)
        
        if "gusto" not in df.columns:
            df["gusto"] = "si"
        
        for col in ["precio_min", "precio_max", "camara_min", "os", "modelo_elegido"]:
            if col not in df.columns:
                df[col] = None
        return df

    # inicio , semilla
    historial = pd.DataFrame({
        "precio_min": [6000, 15000, 8000, 12000],
        "precio_max": [8000, 20000, 12000, 18000],
        "camara_min": [12, 50, 24, 48],
        "os": ["android", "ios", "android", "ios"],
        "modelo_elegido": [
            "Xiaomi Redmi Note 12 Pro Plus",
            "Apple iPhone 14",
            "Samsung Galaxy A54",
            "Apple iPhone 13"
        ],
        "gusto": ["si", "si", "no", "no"]
    })
    historial.to_csv(path, index=False)
    return historial

def construir_matriz(historial: pd.DataFrame):
    X = pd.get_dummies(
        historial[["precio_min", "precio_max", "camara_min", "os", "modelo_elegido"]],
        columns=["os", "modelo_elegido"],
        drop_first=False
    )
    y = historial["gusto"].apply(lambda x: 1 if str(x).lower() == "si" else 0)
    return X, y

def entrenar_y_evaluar(historial: pd.DataFrame):
    X, y = construir_matriz(historial)

    stratify_param = y if y.value_counts().min() >= 2 else None

    #division 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_param
    )

    
    clf = DecisionTreeClassifier(max_depth=6, random_state=42)
    clf.fit(X_train, y_train)

   
    
    #Evaluacion 
    if len(y_test) > 0:
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print("\n=== Evaluación del árbol de decisión (80/20) ===")
        print(f"Precisión: {acc*100:.2f}%")
        print("Reporte de clasificación:\n", classification_report(y_test, y_pred, digits=4))
        print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
        print("===============================================\n")
    else:
        print("\nConjunto de prueba vacío.\n")

    joblib.dump({"clf": clf, "cols": X.columns.tolist()}, MODELO_PATH)
    return clf, X.columns

def cargar_modelo():
    if os.path.exists(MODELO_PATH):
        data = joblib.load(MODELO_PATH)
        return data["clf"], data["cols"]
    return None, None


def recomendar_opciones(clf, columnas, filtros, df, k=3):
    candidatos = df[
        (df["price_mx"] >= filtros["precio_min"]) &
        (df["price_mx"] <= filtros["precio_max"]) &
        (df["main_camera_mp"] >= filtros["camara_min"]) &
        ((df["os_clean"] == filtros["os"]) if filtros["os"] != "cualquiera" else True)
    ].copy()

    if candidatos.empty:
        return []

    opciones = []
    for _, row in candidatos.iterrows():
        entrada = pd.DataFrame([{
            "precio_min": filtros["precio_min"],
            "precio_max": filtros["precio_max"],
            "camara_min": filtros["camara_min"],
            "os": filtros["os"],
            "modelo_elegido": row["modelo"]
        }])
        entrada = pd.get_dummies(entrada, columns=["os", "modelo_elegido"])
        entrada = entrada.reindex(columns=columnas, fill_value=0)

        proba = clf.predict_proba(entrada)[0]
        prob_si, prob_no = proba[1], proba[0]
        opciones.append((
            row["modelo"],
            int(row["price_mx"]),
            int(row["main_camera_mp"]),
            row["os_clean"],
            prob_si,
            prob_no
        ))

    opciones_filtradas = [o for o in opciones if o[5] < 0.6] 
    opciones_ordenadas = sorted(opciones_filtradas, key=lambda x: x[4], reverse=True)  

    return opciones_ordenadas[:k]


def init_app():
    global df_global, historial_global, clf_global, cols_global
    df_global = cargar_y_limpiar_dataset(DATASET_PATH, TIPO_CAMBIO_INR_MXN)
    historial_global = cargar_historial(HISTORIAL_PATH)
    clf_global, cols_global = cargar_modelo()
    if clf_global is None or cols_global is None:
        clf_global, cols_global = entrenar_y_evaluar(historial_global)

init_app()


@app.route("/", methods=["GET", "POST"])
def index():
    df = df_global

    rangos_precio = [
        {"label": "2,000–5,000 MXN", "min": 2000, "max": 5000},
        {"label": "5,000–8,000 MXN", "min": 5000, "max": 8000},
        {"label": "8,000–12,000 MXN", "min": 8000, "max": 12000},
        {"label": "12,000–18,000 MXN", "min": 12000, "max": 18000},
        {"label": "18,000–30,000 MXN", "min": 18000, "max": 30000},
    ]
    opciones_camara = [8, 12, 24, 48, 64, 108]
    opciones_so = ["android", "ios", "cualquiera"]

    resultados = []
    recomendaciones = []
    rango = rangos_precio[0]
    camara_sel = opciones_camara[0]
    so_sel = "android"

    if request.method == "POST":
        precio_sel = request.form.get("precio_rango")
        camara_sel = int(request.form.get("camara_min"))
        so_sel = request.form.get("so_sel")

        rango = next((r for r in rangos_precio if r["label"] == precio_sel), rangos_precio[0])

        filtros_mask = (
            (df["price_mx"] >= rango["min"]) &
            (df["price_mx"] <= rango["max"]) &
            (df["main_camera_mp"] >= camara_sel)
        )
        if so_sel and so_sel != "cualquiera":
            filtros_mask &= (df["os_clean"] == so_sel)

        df_filtrado = df.loc[filtros_mask].copy()
        resultados = df_filtrado.to_dict(orient="records")

        filtros_usuario = {
            "precio_min": rango["min"],
            "precio_max": rango["max"],
            "camara_min": camara_sel,
            "os": so_sel if so_sel else "cualquiera"
        }

        if clf_global is not None:
            recomendaciones = recomendar_opciones(clf_global, cols_global, filtros_usuario, df, k=3)

    return render_template(
        "index.html",
        rangos_precio=rangos_precio,
        opciones_camara=opciones_camara,
        opciones_so=opciones_so,
        resultados=resultados,
        recomendaciones=recomendaciones,
        rango=rango,
        camara_sel=camara_sel,
        so_sel=so_sel
    )

@app.route("/feedback", methods=["POST"])
def feedback():
    global historial_global, clf_global, cols_global, nuevos_feedbacks

    nuevo_registro = {
        "precio_min": int(request.form.get("precio_min")),
        "precio_max": int(request.form.get("precio_max")),
        "camara_min": int(request.form.get("camara_min")),
        "os": request.form.get("so"),
        "modelo_elegido": request.form.get("modelo_elegido"),
        "gusto": request.form.get("gusto")  # "si" o "no"
    }

    historial_global = pd.concat([historial_global, pd.DataFrame([nuevo_registro])], ignore_index=True)
    historial_global.to_csv(HISTORIAL_PATH, index=False)

    nuevos_feedbacks += 1
    if nuevos_feedbacks >= REENTRENAR_CADA_N_FEEDBACKS:
        clf_global, cols_global = entrenar_y_evaluar(historial_global)
        nuevos_feedbacks = 0

    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
