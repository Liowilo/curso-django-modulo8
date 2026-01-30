import numpy as np
from PIL import Image
import os
from django.conf import settings
 
# Intentar importar TensorFlow
try:
    import tensorflow as tf
    TENSORFLOW_DISPONIBLE = True
except ImportError:
    TENSORFLOW_DISPONIBLE = False
    print("⚠️ TensorFlow no disponible, usando modo simulación")
 
class ClasificadorComida:
    """Servicio para clasificar imágenes de comida mexicana"""
    
    # IMPORTANTE: El orden debe coincidir con el usado durante el entrenamiento
    # (orden alfabético de las carpetas del dataset)
    CATEGORIAS = ['enchiladas', 'pozole', 'quesadillas', 'tacos', 'tortas']
    IMG_SIZE = (224, 224)  # Tamaño estándar para modelos de imagen
    
    def __init__(self):
        self.modelo = None
        self._cargar_modelo()
    
    def _cargar_modelo(self):
        """Carga el modelo entrenado desde archivo"""
        modelo_path = os.path.join(
            settings.BASE_DIR, 'ml_models', 'modelo_comida.h5'
        )
        
        if TENSORFLOW_DISPONIBLE and os.path.exists(modelo_path):
            try:
                self.modelo = tf.keras.models.load_model(modelo_path)
                print("✅ Modelo cargado exitosamente")
            except Exception as e:
                print(f"❌ Error cargando modelo: {e}")
                self.modelo = None
        else:
            print("ℹ️ Modelo no encontrado, usando predicción simulada")
    
    def preprocesar_imagen(self, imagen_path):
        """Preprocesa la imagen para el modelo"""
        img = Image.open(imagen_path)
        img = img.convert('RGB')
        img = img.resize(self.IMG_SIZE)
        img_array = np.array(img) / 255.0  # Normalizar
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    
    def predecir(self, imagen_path):
        """
        Realiza la predicción de la imagen
        Retorna: (categoria, confianza, probabilidades_dict)
        """
        if self.modelo is not None:
            # Predicción real con el modelo
            img_array = self.preprocesar_imagen(imagen_path)
            predicciones = self.modelo.predict(img_array, verbose=0)[0]
        else:
            # Predicción simulada para desarrollo
            predicciones = self._prediccion_simulada()
        
        # Obtener la categoría con mayor probabilidad
        indice_max = np.argmax(predicciones)
        categoria = self.CATEGORIAS[indice_max]
        confianza = float(predicciones[indice_max])
        
        # Crear diccionario de probabilidades
        probabilidades = {
            f'prob_{cat}': float(predicciones[i])
            for i, cat in enumerate(self.CATEGORIAS)
        }
        
        return categoria, confianza, probabilidades
    
    def _prediccion_simulada(self):
        """Genera predicción aleatoria para pruebas"""
        probs = np.random.dirichlet(np.ones(5))
        return probs
 
 
# Instancia global del clasificador (singleton)
clasificador = ClasificadorComida()
