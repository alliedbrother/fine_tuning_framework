from django.shortcuts import render
from django.http import JsonResponse

def index(request):
    """Validation main page"""
    return JsonResponse({'message': 'Validation module - Coming soon!'})