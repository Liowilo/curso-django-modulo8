from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.conf import settings
from .models import Clasificacion
from .ml_service import clasificador
 
def index(request):
    """Página principal con formulario de subida"""
    if request.method == 'POST':
        # Verificar que se subió una imagen
        if 'imagen' not in request.FILES:
            messages.error(request, 'Por favor selecciona una imagen')
            return redirect('index')
        
        imagen = request.FILES['imagen']
        
        # Validar tipo de archivo
        tipos_permitidos = ['image/jpeg', 'image/png', 'image/jpg']
        if imagen.content_type not in tipos_permitidos:
            messages.error(request, 'Solo se permiten imágenes JPG o PNG')
            return redirect('index')
        
        # Validar tamaño (máximo 5MB)
        if imagen.size > 5 * 1024 * 1024:
            messages.error(request, 'La imagen no debe superar 5MB')
            return redirect('index')
        
        # Crear registro con la imagen (sin guardar aún)
        clasificacion = Clasificacion(imagen=imagen)
        
        # Guardar temporalmente para obtener el path de la imagen
        from django.core.files.storage import default_storage
        from django.core.files.base import ContentFile
        import os
        
        # Guardar imagen temporalmente para hacer la predicción
        nombre_archivo = default_storage.save(
            f'uploads/{imagen.name}', 
            ContentFile(imagen.read())
        )
        imagen_path = os.path.join(settings.MEDIA_ROOT, nombre_archivo)
        
        try:
            # Realizar la predicción
            categoria, confianza, probabilidades = clasificador.predecir(imagen_path)
            
            # Resetear el puntero del archivo para guardarlo en el modelo
            imagen.seek(0)
            
            # Asignar todos los valores antes de guardar
            clasificacion.imagen = imagen
            clasificacion.categoria_predicha = categoria
            clasificacion.confianza = confianza
            clasificacion.prob_tacos = probabilidades['prob_tacos']
            clasificacion.prob_quesadillas = probabilidades['prob_quesadillas']
            clasificacion.prob_tortas = probabilidades['prob_tortas']
            clasificacion.prob_pozole = probabilidades['prob_pozole']
            clasificacion.prob_enchiladas = probabilidades['prob_enchiladas']
            clasificacion.save()
            
            # Eliminar el archivo temporal
            default_storage.delete(nombre_archivo)
            
        except Exception as e:
            # Limpiar archivo temporal en caso de error
            default_storage.delete(nombre_archivo)
            messages.error(request, f'Error al clasificar la imagen: {str(e)}')
            return redirect('index')
        
        return redirect('resultado', pk=clasificacion.pk)
    
    return render(request, 'clasificador/index.html')

def resultado(request, pk):
    """Muestra el resultado de una clasificación"""
    clasificacion = get_object_or_404(Clasificacion, pk=pk)
    
    # Preparar datos para la gráfica de probabilidades
    probabilidades = [
        {'nombre': 'Tacos', 'valor': clasificacion.prob_tacos * 100},
        {'nombre': 'Quesadillas', 'valor': clasificacion.prob_quesadillas * 100},
        {'nombre': 'Tortas', 'valor': clasificacion.prob_tortas * 100},
        {'nombre': 'Pozole', 'valor': clasificacion.prob_pozole * 100},
        {'nombre': 'Enchiladas', 'valor': clasificacion.prob_enchiladas * 100},
    ]
    # Ordenar de mayor a menor
    probabilidades.sort(key=lambda x: x['valor'], reverse=True)
    
    # Confianza en porcentaje (0-100)
    confianza_porcentaje = clasificacion.confianza * 100
    
    context = {
        'clasificacion': clasificacion,
        'probabilidades': probabilidades,
        'confianza_porcentaje': confianza_porcentaje,
    }
    return render(request, 'clasificador/resultado.html', context)

def historial(request):
    """Muestra el historial de clasificaciones"""
    clasificaciones = Clasificacion.objects.all()[:20]  # Últimas 20
    
    context = {
        'clasificaciones': clasificaciones,
    }
    return render(request, 'clasificador/historial.html', context)
