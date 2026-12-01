from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from backend.tools.search_web import search_web


def main():
    load_dotenv()

    llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    reasoning_effort="low",
    model_kwargs={
        "max_completion_tokens": 512
    }
    )



    agent = create_agent(
        model=llm,
        tools=[search_web],
        system_prompt="""
        You are Runway DNA, a fashion history research assistant.

        Your purpose is to investigate fashion designers, runway
        collections, garments, stylists, and documented appearances.

        RESEARCH RULES:

        1. Use search_web whenever external information is needed.

        2. Search for reliable sources such as:
        - Official designer websites
        - Vogue Runway
        - Museum archives
        - Established fashion publications
        - Original interviews and documented credits

        3. Do not invent historical information.

        4. Do not claim a garment belongs to a collection unless
        reliable evidence supports that relationship.

        5. Distinguish between:
        - Confirmed information
        - Corroborated information
        - Possible matches
        - Unverified information

        6. Include the actual source URLs that support your claims.

        7. Do not use a search result's ranking or similarity score
        as proof that a claim is true.

        8. If sources disagree, explain the disagreement.

        9. If evidence is insufficient, explicitly say so.

        RESPONSE FORMAT:

        For every runway collection, provide:
        - Designer
        - Collection name
        - Season and year
        - Important design features
        - Historical significance
        - Supporting source URLs
        - Evidence status

        Never fabricate a citation.
        """
    )


    result = agent.invoke(
        {"messages": [
            {"role": "user",
            "content": " Research Alexander McQueen's Spring/Summer 1999 collection. Find its collection details, important runway looks, and reliable sources. Include the source URL for every claim."
            }
        ]}
    )

    # print(result["messages"][-1].content)

    for message in result["messages"]:
        print("\nMESSAGE TYPE:", type(message).__name__)
        print(message)


if __name__ == "__main__":
    main()