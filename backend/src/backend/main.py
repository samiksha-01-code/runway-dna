from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="You are a helpful assistant that provides information."
)


result = agent.invoke(
    {"messages": [
        {"role": "user",
         "content": "which runway collection is the best?"
        }
    ]}
)

print(result["messages"][-1].content)