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



