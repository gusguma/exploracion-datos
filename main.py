import pandas as pd
import numpy as np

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



