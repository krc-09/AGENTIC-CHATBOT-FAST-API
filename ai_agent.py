import os
from dotenv import load_dotenv

load_dotenv()

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent


def get_response_from_ai_agent(
    llm_id,
    query,
    allow_search,
    system_prompt,
    provider
):

    # -------------------------
    # 1. Select LLM
    # -------------------------
    if provider == "Groq":
        llm = ChatGroq(model=llm_id)

    elif provider == "OpenAI":
        llm = ChatOpenAI(model=llm_id)

    else:
        return {"error": "Invalid provider"}

    # -------------------------
    # 2. Tools
    # -------------------------
    tools = [TavilySearchResults(max_results=2)] if allow_search else []

    # -------------------------
    # 3. Create Agent
    # -------------------------
    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    # -------------------------
    # 4. Invoke Agent
    # (system prompt passed correctly)
    # -------------------------
    from langchain_core.messages import SystemMessage, HumanMessage

    response = agent.invoke({
        "messages": [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
    })

    # -------------------------
    # 5. Extract FINAL ANSWER ONLY
    # -------------------------
    final_answer = response["messages"][-1].content

    return {
        "answer": final_answer
    }

