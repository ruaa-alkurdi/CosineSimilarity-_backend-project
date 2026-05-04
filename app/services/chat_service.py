"""
Chat Service - Connects RAG results with Groq/Llama to generate AI answers
"""
from groq import Groq
from app.core.config import get_settings
from app.services.rag_service import search_venues

settings = get_settings()
client = Groq(api_key=settings.groq_api_key)


def ask_about_venues(question: str, city: str = None) -> str:
    """
    Main function: search relevant venues + ask Llama to answer
    """

    # Step 1: Find relevant venues from ChromaDB
    relevant_venues = search_venues(query=question, city=city, n_results=5)

    if not relevant_venues:
        context = "No specific venue information available."
    else:
        context = "\n\n".join(relevant_venues)

    # Step 2: Build prompt
    prompt = f"""You are Guidora, a friendly AI travel assistant.
A user is asking about venues in {city or 'their destination'}.

Here is relevant venue information:
{context}

User question: {question}

Answer helpfully and naturally in 2-4 sentences. 
Focus on what's most useful for a traveler.
If you don't have enough info, say so honestly."""

    # Step 3: Send to Groq/Llama
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=300,
        temperature=0.7
    )

    return response.choices[0].message.content