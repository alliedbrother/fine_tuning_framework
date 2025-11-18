from django.shortcuts import render
from django.http import JsonResponse

def index(request):
    """Model training main page"""
    return JsonResponse({'message': 'Model training module - Coming soon!'})