import tensorflow as tf
import numpy as np
from PIL import Image
import sys
import os

# Rutas absolutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELO_PATH = os.path.join(BASE_DIR, '..', 'ml_models', 'modelo_comida.h5')

# Cargar modelo
print("Cargando modelo...")
modelo = tf.keras.models.load_model(MODELO_PATH)
 
CATEGORIAS = ['enchiladas', 'pozole', 'quesadillas', 'tacos', 'tortas']
 
def predecir(ruta_imagen):
    """Realiza predicción sobre una imagen"""
    
    # Cargar y preprocesar imagen
    img = Image.open(ruta_imagen)
    img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predecir
    predicciones = modelo.predict(img_array, verbose=0)[0]
    
    # Mostrar resultados
    print(f"\n🖼️  Imagen: {ruta_imagen}")
    print("-" * 40)
    
    for i, cat in enumerate(CATEGORIAS):
        barra = "█" * int(predicciones[i] * 20)
        print(f"{cat:12} {predicciones[i]:6.1%} {barra}")
    
    idx_max = np.argmax(predicciones)
    print("-" * 40)
    print(f"✅ Predicción: {CATEGORIAS[idx_max].upper()} ({predicciones[idx_max]:.1%})")
 
if __name__ == "__main__":
    if len(sys.argv) > 1:
        predecir(sys.argv[1])
    else:
        print("Uso: python probar_modelo.py <ruta_imagen>")
        print("Ejemplo: python probar_modelo.py test_taco.jpg")
