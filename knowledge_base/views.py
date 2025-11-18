from django.http import JsonResponse
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import JSONParser, MultiPartParser, FormParser
from rest_framework import status
from rest_framework.response import Response

from .topic_modeler import topics_from_sentences, topics_from_pdf


def index(request):
    """Knowledge base main page"""
    return JsonResponse({'message': 'Knowledge base module with topic APIs'})


@api_view(["POST"])
@parser_classes([JSONParser])
def api_topics_from_sentences(request):
    """Run topic modeling over a list of sentences.

    Expected JSON: { "sentences": ["...", "..."], optional params }
    """
    try:
        payload = request.data or {}
        sentences = payload.get("sentences", [])
        if not isinstance(sentences, list):
            return Response({"error": "'sentences' must be a list of strings"}, status=status.HTTP_400_BAD_REQUEST)
        
        # Debug logging
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"API received {len(sentences)} sentences")
        for i, sentence in enumerate(sentences[:3]):  # Log first 3 sentences
            logger.info(f"API Sentence {i+1}: '{sentence[:150]}...'")
        if len(sentences) > 3:
            logger.info(f"... and {len(sentences) - 3} more sentences")

        # Parse parameters with error handling
        try:
            params = {
                "min_topic_size": int(payload.get("min_topic_size", 10)),
                "nr_topics": payload.get("nr_topics", "auto"),
                "top_n_words": int(payload.get("top_n_words", 10)),
                "calculate_probabilities": bool(payload.get("calculate_probabilities", True)),
                "max_sentences": int(payload.get("max_sentences", 3000)),
            }
        except (ValueError, TypeError) as e:
            return Response({"error": f"Invalid parameter values: {e}"}, status=status.HTTP_400_BAD_REQUEST)

        result = topics_from_sentences(sentences, **params)
        return Response(result, status=status.HTTP_200_OK)
    except Exception as e:
        return Response({"error": f"Failed to model topics: {e}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["POST"])
@parser_classes([MultiPartParser, FormParser])
def api_topics_from_document(request):
    """Upload a PDF and return topic modeling results from its content.

    Multipart form: field name 'file' with a PDF.
    Optional form fields mirror the JSON params of api_topics_from_sentences.
    """
    try:
        uploaded = request.FILES.get("file")
        if not uploaded:
            return Response({"error": "No file uploaded (expected field 'file')"}, status=status.HTTP_400_BAD_REQUEST)

        if not uploaded.name.lower().endswith(".pdf"):
            return Response({"error": "Only PDF files are supported"}, status=status.HTTP_400_BAD_REQUEST)

        # Parse parameters with error handling
        try:
            params = {
                "min_topic_size": int(request.data.get("min_topic_size", 10)),
                "nr_topics": request.data.get("nr_topics", "auto"),
                "top_n_words": int(request.data.get("top_n_words", 10)),
                "calculate_probabilities": str(request.data.get("calculate_probabilities", "true")).lower() == "true",
                "max_sentences": int(request.data.get("max_sentences", 3000)),
            }
        except (ValueError, TypeError) as e:
            return Response({"error": f"Invalid parameter values: {e}"}, status=status.HTTP_400_BAD_REQUEST)

        file_bytes = uploaded.read()
        result = topics_from_pdf(file_bytes, **params)
        # Attach filename in meta for clarity
        result.setdefault("meta", {})["filename"] = uploaded.name
        return Response(result, status=status.HTTP_200_OK)
    except Exception as e:
        return Response({"error": f"Failed to process document: {e}"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
