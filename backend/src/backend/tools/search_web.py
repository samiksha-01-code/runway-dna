import os
import json
from dotenv import load_dotenv
from tavily import TavilyClient

from langchain.tools import tool

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def search_web(query: str) -> str:
    """
    Search the web for fashion history, runway collections,
    designers, fashion shows, stylists, and documented
    outfit appearances.

    Returns search results with titles, URLs, content,
    and relevance scores.
    """

    if not query.strip():
        return json.dumps({"error": "Search query cannot be empty."})
    
    try:
        response = tavily_client.search(
            query=query,
            max_results=5,
        )

        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title", "Untitled"),
                "url":item.get("url", "No URL provided"),
                "content": item.get("content", "No content available."),
                "score": item.get("score", 0)
            })

        return json.dumps({
            "query": query,
            "results": results
            }, ensure_ascii=False, indent=2)

    except Exception as error:
        return json.dumps({
            "error": "web search failed.",
            "details": str(error)
        })