from django.contrib import admin
from .models import Clasificacion
 
@admin.register(Clasificacion)
class ClasificacionAdmin(admin.ModelAdmin):
    list_display = ['id', 'categoria_predicha', 'confianza_porcentaje', 'fecha']
    list_filter = ['categoria_predicha', 'fecha']
    search_fields = ['categoria_predicha']
    readonly_fields = ['fecha', 'confianza', 'prob_tacos', 
                       'prob_quesadillas', 'prob_tortas', 
                       'prob_pozole', 'prob_enchiladas']
    
    def confianza_porcentaje(self, obj):
        return f"{obj.confianza * 100:.1f}%"
    confianza_porcentaje.short_description = 'Confianza'
