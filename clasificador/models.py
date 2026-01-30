from django.db import models
 
class Clasificacion(models.Model):
    """Modelo para almacenar las clasificaciones de comida mexicana"""
    
    # Categorías disponibles
    CATEGORIAS = [
        ('tacos', 'Tacos'),
        ('quesadillas', 'Quesadillas'),
        ('tortas', 'Tortas'),
        ('pozole', 'Pozole'),
        ('enchiladas', 'Enchiladas'),
    ]
    
    # Campos principales
    imagen = models.ImageField(upload_to='uploads/%Y/%m/')
    categoria_predicha = models.CharField(max_length=50, choices=CATEGORIAS)
    confianza = models.FloatField(help_text="Porcentaje de confianza (0-1)")
    fecha = models.DateTimeField(auto_now_add=True)
    
    # Probabilidades individuales
    prob_tacos = models.FloatField(default=0)
    prob_quesadillas = models.FloatField(default=0)
    prob_tortas = models.FloatField(default=0)
    prob_pozole = models.FloatField(default=0)
    prob_enchiladas = models.FloatField(default=0)
    
    class Meta:
        ordering = ['-fecha']
        verbose_name = 'Clasificación'
        verbose_name_plural = 'Clasificaciones'
    
    def __str__(self):
        return f"{self.categoria_predicha} - {self.confianza:.1%}"
    
    def confianza_porcentaje(self):
        """Retorna la confianza como porcentaje formateado"""
        return f"{self.confianza * 100:.1f}%"
