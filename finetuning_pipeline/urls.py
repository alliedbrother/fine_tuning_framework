from django.urls import path
from . import views

app_name = 'finetuning_pipeline'

urlpatterns = [
    # Web interface
    path('', views.pipeline_flow, name='pipeline_flow'),
    path('start/', views.start_pipeline, name='start_pipeline'),
    path('<int:pipeline_run_id>/execute/<str:step_name>/', views.execute_step, name='execute_step'),
    path('<int:pipeline_run_id>/cancel/', views.cancel_pipeline, name='cancel_pipeline'),

    # API endpoints
    path('api/<int:pipeline_run_id>/status/', views.pipeline_status_api, name='pipeline_status_api'),
    path('api/history/', views.pipeline_history, name='pipeline_history'),
]
