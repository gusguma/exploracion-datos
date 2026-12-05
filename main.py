import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier

import matplotlib.pyplot as plt

df = pd.read_csv('ev_battery_health.csv')

# Mostrar las primeras cinco filas
print("Primeras cinco filas:")
print(df.head())

# Mostrar las dimensiones del conjunto de datos
print("\nDimensiones del conjunto de datos:")
print("Número de filas:", df.shape[0])
print("Número de columnas:", df.shape[1])

# Mostrar las columnas del conjunto de datos
print("\nColumnas del conjunto de datos:")
print(df.columns.tolist())

# Información sobre los datos
print("\nInformación del conjunto de datos:")
df.info()

# Analizar los valores nulos
print("\nValores nulos por columna:")
print(df.isna().sum())

# Número de filas con algún valor nulo
print("\nFilas con valores nulos:")
print(df.isna().any(axis=1).sum())

# Analizar filas duplicadas
print("\nFilas duplicadas:")
print(df.duplicated().sum())

# Eliminar columnas innecesarias para la clasificación
df = df.drop(columns=[
    'observation_id',
    'manufacture_date',
    'observation_date',
    'last_service_date',
    'state_of_health_pct',
    'remaining_useful_life_cycles',
    'degradation_category',
    'capacity_fade_pct'
])

# Eliminar filas duplicadas
df = df.drop_duplicates()

# Eliminar filas con valores nulos
df = df.dropna()

# Mostrar dimensiones después de la limpieza
print("\nDimensiones después de la limpieza:")
print("Número de filas:", df.shape[0])
print("Número de columnas:", df.shape[1])

# Comprobar que no quedan valores nulos
print("\nValores nulos después de la limpieza:")
print(df.isna().sum().sum())

# Identificar las variables categóricas
variables_categoricas = df.select_dtypes(exclude='number').columns

print("\nVariables categóricas:")
print(variables_categoricas.tolist())

# Mostrar los valores diferentes de cada variable
print("\nNúmero de categorías por variable:")
print(df[variables_categoricas].nunique())

# Conservar los identificadores de las baterías
battery_ids = df['battery_id']

# Variables de entrada
X = df.drop(columns=['battery_id', 'failure_risk_label'])

# Variable objetivo
y = df['failure_risk_label']

# Transformar las variables categóricas de entrada a numéricas
X = pd.get_dummies(X, dtype=int)

# Transformar la variable objetivo a numérica
y = y.map({
    'Low': 0,
    'Medium': 1,
    'High': 2
})

# Mostrar las primeras filas después de la transformación
print("\nVariables de entrada transformadas:")
print(X.head())

# Mostrar las dimensiones de las variables de entrada
print("\nDimensiones de X:")
print(X.shape)

# Mostrar la distribución de la variable objetivo
print("\nDistribución de las clases:")
print(y.value_counts().sort_index())

# Comprobar los tipos de datos
print("\nTipos de datos después de la transformación:")
print(X.dtypes)

# Comprobar los valores nulos
print("\nValores nulos en X:", X.isna().sum().sum())
print("Valores nulos en y:", y.isna().sum())

# Separar los datos de entrenamiento y prueba por bateria
split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    split.split(X, y, groups=battery_ids)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Mostrar las dimensiones de los conjuntos
print("\nDatos de entrenamiento:", X_train.shape)
print("Datos de prueba:", X_test.shape)

# Estandarizar los datos para el clasificador SVM
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Crear el clasificador SVM
svm = SVC(kernel='rbf', class_weight='balanced')

# Entrenar el clasificador
svm.fit(X_train_scaled, y_train)

# Realizar predicciones
y_pred_svm = svm.predict(X_test_scaled)

# Evaluar el clasificador SVM
print("\nRESULTADOS DEL CLASIFICADOR SVM")

print("\nExactitud:")
print(accuracy_score(y_test, y_pred_svm))

print("\nMatriz de confusion:")
print(confusion_matrix(y_test, y_pred_svm))

print("\nInforme de clasificacion:")
print(classification_report(y_test, y_pred_svm))

# Crear el clasificador de arbol de decision
tree = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42,
    class_weight='balanced'
)

# Entrenar el clasificador
tree.fit(X_train, y_train)

# Realizar predicciones
y_pred_tree = tree.predict(X_test)

# Evaluar el clasificador de arbol de decision
print("\nRESULTADOS DEL CLASIFICADOR DECISION TREE")

print("\nExactitud:")
print(accuracy_score(y_test, y_pred_tree))

print("\nMatriz de confusion:")
print(confusion_matrix(y_test, y_pred_tree))

print("\nInforme de clasificacion:")
print(classification_report(y_test, y_pred_tree))

# Comparar los clasificadores
print("\nCOMPARACION DE CLASIFICADORES")

print("Exactitud SVM:", accuracy_score(y_test, y_pred_svm))
print("Exactitud Decision Tree:", accuracy_score(y_test, y_pred_tree))

# Calcular la matriz de correlacion
correlaciones = X.corr()

print("\nMATRIZ DE CORRELACION")
print(correlaciones)

# Obtener las correlaciones entre pares de variables
pares = []

for i in range(len(correlaciones.columns)):
    for j in range(i + 1, len(correlaciones.columns)):
        variable1 = correlaciones.columns[i]
        variable2 = correlaciones.columns[j]
        valor = correlaciones.iloc[i, j]
        pares.append((variable1, variable2, valor))

# Ordenar los pares por el valor absoluto de la correlacion
pares.sort(key=lambda par: abs(par[2]), reverse=True)

# Obtener los tres pares mas correlacionados
mejores_pares = pares[:3]

print("\nTRES PARES MAS CORRELACIONADOS:")

for variable1, variable2, valor in mejores_pares:
    print(variable1, "-", variable2, ":", valor)

# Representar los tres pares de variables mas correlacionados
for variable1, variable2, valor in mejores_pares:
    plt.figure(figsize=(8, 6))
    plt.scatter(X[variable1], X[variable2], c=y, cmap='viridis', alpha=0.5)
    plt.xlabel(variable1)
    plt.ylabel(variable2)
    plt.title(f"Correlacion: {valor:.4f}")
    plt.colorbar(ticks=[0, 1, 2], label='Riesgo de fallo')

# Representar las fronteras de decision para los tres mejores pares
for variable1, variable2, valor in mejores_pares:

    # Seleccionar las dos variables
    X_train_par = X_train[[variable1, variable2]]
    X_test_par = X_test[[variable1, variable2]]

    # Estandarizar los datos
    scaler_par = StandardScaler()

    X_train_par_scaled = scaler_par.fit_transform(X_train_par)
    X_test_par_scaled = scaler_par.transform(X_test_par)

    # Crear y entrenar el clasificador SVC
    svm_par = SVC(kernel='rbf', class_weight='balanced')
    svm_par.fit(X_train_par_scaled, y_train)

    # Realizar predicciones
    y_pred_par = svm_par.predict(X_test_par_scaled)

    # Mostrar la exactitud
    print("\nSVC para:", variable1, "-", variable2)
    print("Exactitud:", accuracy_score(y_test, y_pred_par))

    # Obtener los limites de los ejes
    x_min = X[variable1].min()
    x_max = X[variable1].max()

    y_min = X[variable2].min()
    y_max = X[variable2].max()

    # Crear una cuadricula de puntos
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 100),
        np.linspace(y_min, y_max, 100)
    )

    # Preparar los puntos de la cuadricula
    puntos = pd.DataFrame({
        variable1: xx.ravel(),
        variable2: yy.ravel()
    })

    # Estandarizar los puntos
    puntos_scaled = scaler_par.transform(puntos)

    # Predecir la clase de cada punto
    Z = svm_par.predict(puntos_scaled)

    # Recuperar las dimensiones de la cuadricula
    Z = Z.reshape(xx.shape)

    # Representar las regiones de decision
    plt.figure(figsize=(8, 6))

    plt.contourf(
        xx, yy, Z,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap='viridis',
        alpha=0.3
    )

    # Representar los datos reales de prueba
    plt.scatter(
        X_test[variable1],
        X_test[variable2],
        c=y_test,
        cmap='viridis',
        alpha=0.7,
        s=15
    )

    plt.xlabel(variable1)
    plt.ylabel(variable2)

    plt.title(
        f"Fronteras de decision SVC\n"
        f"Correlacion: {valor:.4f}"
    )

    plt.colorbar(ticks=[0, 1, 2], label='Riesgo de fallo')

plt.show()
