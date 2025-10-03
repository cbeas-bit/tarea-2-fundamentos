import pandas as pd
from sklearn.linear_model import LinearRegression 
# sklearn(es un alias de Scikit-learn) = libreria para machine learning(modelos de regresion)
# lenear_model = modulo relacionado con regresion lineal

from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Datos
datos = {
 'Superficie_m2': [50, 70, 65, 90, 45],
 'Num_Habitaciones': [1, 2, 2, 3, 1],
 'Distancia_Metro_km': [0.5, 1.2, 0.8, 0.2, 2.0],
 'Precio_UF': [2500, 3800, 3500, 5200, 2100]
}

df_datos = pd.DataFrame(datos)

# Variables independientes (X) y dependiente (y)
Variables_independientes = df_datos[['Superficie_m2', 'Num_Habitaciones', 'Distancia_Metro_km']] # variables independiente para sacar la prediccion (aprender)= 3
Variables_dependientes = df_datos['Precio_UF'] #variable dependiente queremos predecir (queremos sacar)
    
# Crear y entrenar el modelo
modelo_regresion_lineal = LinearRegression()
modelo_regresion_lineal.fit(Variables_independientes, Variables_dependientes) # entrenar el modelo con los datos

# Hacer predicciones y agregar nueva columna
df_datos['Predic_Precio_UF'] = modelo_regresion_lineal.predict(Variables_independientes) #hace predicciones

# Evaluación del modelo (que tan bien predice)
r2_exactitud_dato = r2_score(Variables_dependientes, df_datos['Predic_Precio_UF']) #real, predicho... sirve para saber que tan bien predice
rmse = np.sqrt(mean_squared_error(Variables_dependientes, df_datos['Predic_Precio_UF'])) #promedio de variacion de los errores(cuanto varian)

print("\nCoeficientes:", modelo_regresion_lineal.coef_) #ver cuanto pesa cada variable
print("Intercepto:", modelo_regresion_lineal.intercept_) #valor base cuando todas las variables son 0
print("R²:", r2_exactitud_dato) #entre 0 y 1, mas cerca de 1 mejor
print("RMSE:", rmse) #entre mas bajo mejor
print("\nTabla con precios reales y prediccion:")
print(df_datos)
