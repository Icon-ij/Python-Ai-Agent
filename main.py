import os
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

# -------------------------------
# Load GEMINI_API_KEY
# -------------------------------
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    raise ValueError("GEMINI_API_KEY not found in .env file.")


# -------------------------------
# Define Pydantic output model
# -------------------------------
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# -------------------------------
# Initialize Gemini LLM
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0, google_api_key=gemini_key
)

# -------------------------------
# Setup Wikipedia retrieval
# -------------------------------
wiki = WikipediaAPIWrapper(top_k_results=1)


def retrieve_wiki(query: str) -> str:
    """Retrieve top Wikipedia result for the query."""
    try:
        result = wiki.run(query)
        return result
    except Exception:
        return ""  # fallback to empty string if wiki fails


# -------------------------------
# Setup Pydantic parser & prompt
# -------------------------------
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a research assistant. Use the retrieved Wikipedia text to answer the query concisely. "
            "Wrap the output in this format only, and provide no extra text:\n{format_instructions}",
        ),
        ("human", "{query}\n\nWikipedia Text:\n{wiki_text}"),
    ]
).partial(format_instructions=parser.get_format_instructions())


# -------------------------------
# Main function
# -------------------------------
def run_agent(query: str):
    # Step 1: Retrieve Wikipedia content
    wiki_text = retrieve_wiki(query)

    # Step 2: Format prompt
    prompt_text = prompt_template.format_prompt(
        query=query, wiki_text=wiki_text
    ).to_string()

    # Step 3: Invoke Gemini
    response = llm.invoke(prompt_text)

    # Step 4: Parse structured output
    parsed = parser.parse(response.content)

    return parsed


# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    user_query = "Who won the World Series in the year the James Webb Space Telescope was launched?"
    result = run_agent(user_query)
    print(result.model_dump_json(indent=2))
