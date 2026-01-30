from django.urls import path
from . import views
 
urlpatterns = [
    path('', views.index, name='index'),
    path('resultado/<int:pk>/', views.resultado, name='resultado'),
    path('historial/', views.historial, name='historial'),
]
