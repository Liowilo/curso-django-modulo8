import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
 
# Configuración
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASES = 5
CATEGORIAS = ['enchiladas', 'pozole', 'quesadillas', 'tacos', 'tortas']

# Rutas absolutas basadas en la ubicación del script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
 
def crear_generadores():
    """Crea generadores de datos con aumento de imágenes y validation_split"""

    # Un solo generador con validation_split (80% train, 20% validation)
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest',
        validation_split=0.2
    )

    train_generator = datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        subset='training'
    )

    val_generator = datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
        subset='validation'
    )

    return train_generator, val_generator
 
def crear_modelo():
    """Crea el modelo usando Transfer Learning con MobileNetV2"""
    
    # Cargar MobileNetV2 pre-entrenado (sin la capa superior)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Congelar las capas del modelo base
    base_model.trainable = False
    
    # Agregar nuestras capas personalizadas
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(NUM_CLASES, activation='softmax')(x)
    
    # Crear el modelo final
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model, base_model

def entrenar():
    """Ejecuta el entrenamiento del modelo"""
    
    print("=" * 50)
    print("🌮 ENTRENAMIENTO - Clasificador de Comida Mexicana")
    print("=" * 50)
    
    # Crear generadores
    print("\n📁 Cargando dataset...")
    train_gen, val_gen = crear_generadores()
    
    print(f"   Imágenes de entrenamiento: {train_gen.samples}")
    print(f"   Imágenes de validación: {val_gen.samples}")
    print(f"   Categorías: {list(train_gen.class_indices.keys())}")
    
    # Crear modelo
    print("\n🧠 Creando modelo con MobileNetV2...")
    model, base_model = crear_modelo()
    
    # Compilar
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Fase 1: Entrenar solo las capas nuevas
    print("\n🏋️ Fase 1: Entrenando capas superiores...")
    history1 = model.fit(
        train_gen,
        epochs=10,
        validation_data=val_gen,
        verbose=1
    )
    
    # Fase 2: Fine-tuning (descongelar últimas capas)
    print("\n🔧 Fase 2: Fine-tuning...")
    base_model.trainable = True
    
    # Congelar todas excepto las últimas 30 capas
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Recompilar con learning rate más bajo
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        epochs=5,
        validation_data=val_gen,
        verbose=1
    )
    
    return model, history1, history2

def guardar_modelo(model):
    """Guarda el modelo en formato .h5"""

    # Crear carpeta si no existe (ruta absoluta)
    models_dir = os.path.join(BASE_DIR, '..', 'ml_models')
    os.makedirs(models_dir, exist_ok=True)

    # Guardar modelo completo
    ruta_modelo = os.path.join(models_dir, 'modelo_comida.h5')
    model.save(ruta_modelo)
    print(f"\n✅ Modelo guardado en: {ruta_modelo}")

    # Mostrar tamaño del archivo
    tamano = os.path.getsize(ruta_modelo) / (1024 * 1024)
    print(f"   Tamaño: {tamano:.1f} MB")
 
def evaluar_modelo(model, val_gen):
    """Evalúa el modelo y muestra métricas"""
    
    print("\n📊 Evaluación final:")
    loss, accuracy = model.evaluate(val_gen, verbose=0)
    print(f"   Pérdida: {loss:.4f}")
    print(f"   Precisión: {accuracy:.2%}")
    
    return accuracy
 
# Ejecutar entrenamiento
if __name__ == "__main__":
    model, hist1, hist2 = entrenar()
    
    # Evaluar
    _, val_gen = crear_generadores()
    accuracy = evaluar_modelo(model, val_gen)
    
    # Guardar
    guardar_modelo(model)
    
    print("\n" + "=" * 50)
    print("🎉 ¡Entrenamiento completado!")
    print("=" * 50)
