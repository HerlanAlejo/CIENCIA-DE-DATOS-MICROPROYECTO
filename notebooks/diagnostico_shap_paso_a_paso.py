import sys
import time
import pickle
import numpy as np
import pandas as pd
import shap

print("=" * 55)
print("DIAGNOSTICO PASO A PASO - SHAP en Windows")
print("=" * 55)

print(f"\n[1] Version de shap: {shap.__version__}")
print(f"    Version de Python: {sys.version[:6]}")

import sklearn
print(f"    Version de sklearn: {sklearn.__version__}")

# Verificar si la extension compilada en C++ esta disponible
# (este es el sospechoso principal del cuelgue en Windows)
print("\n[2] Verificando extension compilada _cext...")
try:
    from shap import _cext
    print("    OK -- _cext SI esta disponible")
    print("    Funciones:", [x for x in dir(_cext) if not x.startswith('_')])
except ImportError as e:
    print("    PROBLEMA -- _cext NO esta disponible:", e)
    print("    Esto explicaria el cuelgue: SHAP usa un fallback lento en Python puro.")

# Cargar modelo y datos
print("\n[3] Cargando modelo y datos...")
t0 = time.time()
with open(r'C:\Users\HERLAN\Desktop\CIENCIA DE DATOS MICROPROYECTO\models\random_forest_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

df = pd.read_csv(
    r'C:\Users\HERLAN\Desktop\CIENCIA DE DATOS MICROPROYECTO\data\superstore_preparado.csv',
    encoding='utf-8-sig', parse_dates=['Order Date','Ship Date']
)
FEATURES = [
    'Year', 'Month', 'Quarter', 'DayOfWeek', 'WeekOfYear',
    'ShipDays', 'IsQuarterEnd',
    'Quantity', 'Discount',
    'Category_enc', 'Sub-Category_enc', 'Region_enc',
    'Segment_enc', 'Ship Mode_enc'
]
X = df[FEATURES].copy()
print(f"    OK -- {time.time()-t0:.2f}s")

# Crear el explainer (esto NO calcula nada todavia, solo prepara el objeto)
print("\n[4] Creando TreeExplainer (sin calcular shap_values aun)...")
t0 = time.time()
explainer = shap.TreeExplainer(rf_model, feature_perturbation='tree_path_dependent')
print(f"    OK -- {time.time()-t0:.2f}s")

# Probar con 1 SOLA fila primero
print("\n[5] Probando shap_values con 1 sola fila...")
t0 = time.time()
una_fila = X.iloc[[0]]
sv_1 = explainer.shap_values(una_fila)
print(f"    OK -- {time.time()-t0:.2f}s  -- shape: {np.array(sv_1).shape}")

# Probar con 10 filas
print("\n[6] Probando shap_values con 10 filas...")
t0 = time.time()
sv_10 = explainer.shap_values(X.iloc[:10])
print(f"    OK -- {time.time()-t0:.2f}s  -- shape: {np.array(sv_10).shape}")

# Probar con 50 filas
print("\n[7] Probando shap_values con 50 filas...")
t0 = time.time()
sv_50 = explainer.shap_values(X.iloc[:50])
t_50 = time.time()-t0
print(f"    OK -- {t_50:.2f}s  -- shape: {np.array(sv_50).shape}")
print(f"    Proyeccion para 300 filas: {t_50*6:.1f}s")
print(f"    Proyeccion para 1000 filas: {t_50*20:.1f}s")

print("\n" + "=" * 55)
print("DIAGNOSTICO COMPLETO -- revisa en que paso se trabo")
print("=" * 55)
