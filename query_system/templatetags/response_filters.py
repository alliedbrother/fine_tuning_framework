"""
Custom template filters for response formatting
"""

from django import template
import re

register = template.Library()

@register.filter
def clean_response(value):
    """Clean up response text by removing extra whitespace"""
    if not value:
        return value
    
    # Strip leading/trailing whitespace
    value = value.strip()
    
    # Replace multiple spaces with single space
    value = re.sub(r' +', ' ', value)
    
    # Replace multiple newlines with double newlines (paragraph breaks)
    value = re.sub(r'\n\s*\n\s*\n+', '\n\n', value)
    
    # Remove leading/trailing whitespace from each line
    lines = value.split('\n')
    cleaned_lines = [line.strip() for line in lines]
    value = '\n'.join(cleaned_lines)
    
    return value

@register.filter
def smart_truncate(value, length):
    """Smart truncation that doesn't break words"""
    if not value or len(value) <= length:
        return value
    
    # Find the last space before the limit
    truncated = value[:length]
    last_space = truncated.rfind(' ')
    
    if last_space > length * 0.8:  # If we find a space in the last 20% of the text
        return value[:last_space] + '...'
    else:
        return value[:length] + '...'


