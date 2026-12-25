from dotenv import load_dotenv
import os
import httpx
from typing import Annotated, Any, Dict, Optional, Tuple
from typing_extensions import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from prompts import SYSTEM_PROMPT

from tools.dataset_tools import *
from tools.statistics_tools import *
from tools.visualization_tools import *
from tools.duckdb_tools import query_dataset_with_sql
from tools.ml_tools import (
    detect_anomalies,
    train_classification_model,
    train_regression_model,
    perform_clustering,
    evaluate_trained_model,
    predict_with_model,
)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

tools = [
    load_dataset,
    get_dataset_info,
    calculate_statistics,
    query_dataset_with_sql,
    create_bar_chart,
    create_line_chart,
    create_scatter_plot,
    create_histogram,
    create_pie_chart,
    create_heatmap,
    create_box_plot,
    create_violin_plot,
    detect_anomalies,
    train_classification_model,
    train_regression_model,
    perform_clustering,
    evaluate_trained_model,
    predict_with_model,
]

_llm_cache: Dict[Tuple[Any, ...], Any] = {}
_bound_llm_cache: Dict[Tuple[Any, ...], Any] = {}


def _get_max_tokens() -> int:
    try:
        max_tokens_env = int(os.getenv("GROQ_MAX_TOKENS", "700"))
    except ValueError:
        max_tokens_env = 700
    return max(100, min(max_tokens_env, 1000))


def build_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
):
    """Build or retrieve a cached LLM instance for the requested provider/model/key."""
    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()

    if resolved_provider == "ollama":
        from langchain_ollama import ChatOllama

        resolved_model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        resolved_base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        cache_key = ("ollama", resolved_model, resolved_base_url)
        if cache_key not in _llm_cache:
            _llm_cache[cache_key] = ChatOllama(
                model=resolved_model,
                base_url=resolved_base_url,
                temperature=0,
            )
        return _llm_cache[cache_key]

    from langchain_groq import ChatGroq

    resolved_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    resolved_api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    max_tokens = _get_max_tokens()
    cache_key = ("groq", resolved_model, resolved_api_key or "", max_tokens)
    if cache_key not in _llm_cache:
        _llm_cache[cache_key] = ChatGroq(
            model=resolved_model,
            temperature=0,
            api_key=resolved_api_key or "missing_key",
            max_tokens=max_tokens,
        )
    return _llm_cache[cache_key]


def get_llm_with_tools(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_base_url: Optional[str] = None,
):
    """Return a cached tool-bound LLM matching the active runtime configuration."""
    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    if resolved_provider == "ollama":
        resolved_model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        resolved_base_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        cache_key = ("ollama", resolved_model, resolved_base_url)
    else:
        resolved_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        resolved_api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
        cache_key = ("groq", resolved_model, resolved_api_key or "", _get_max_tokens())

    if cache_key not in _bound_llm_cache:
        base_llm = build_llm(
            provider=resolved_provider,
            model=model,
            api_key=api_key,
            ollama_base_url=ollama_base_url,
        )
        _bound_llm_cache[cache_key] = base_llm.bind_tools(tools)
    return _bound_llm_cache[cache_key]


# Module-level defaults preserved for backward compatibility
llm_provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
llm = build_llm(provider=llm_provider)
llm_with_tools = get_llm_with_tools(provider=llm_provider)


class State(TypedDict):
    messages: Annotated[list, add_messages]


tool_node = ToolNode(tools)


def chatbot(state: State, config: Optional[RunnableConfig] = None):
    configurable = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    active_provider = (
        configurable.get("llm_provider") or os.getenv("LLM_PROVIDER", "groq")
    ).strip().lower()
    active_model = configurable.get("groq_model") if active_provider != "ollama" else configurable.get("ollama_model")
    active_api_key = configurable.get("groq_api_key") or os.getenv("GROQ_API_KEY")
    active_ollama_url = configurable.get("ollama_base_url") or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)

    if active_provider != "ollama" and not active_api_key:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "⚠️ [Groq Configuration Error]: `GROQ_API_KEY` is missing. "
                        "Please add it in Streamlit Secrets, `.env`, or the sidebar."
                    )
                )
            ]
        }

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

    try:
        active_llm = get_llm_with_tools(
            provider=active_provider,
            model=active_model,
            api_key=active_api_key,
            ollama_base_url=active_ollama_url,
        )
        response = active_llm.invoke(messages)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 429:
            response = AIMessage(
                content="⚠️ [Groq Rate Limit]: Token limit reached (OTPM). Please wait a moment before trying again."
            )
        elif e.response.status_code == 401:
            response = AIMessage(
                content="⚠️ [Groq Authentication Error]: Invalid or missing GROQ_API_KEY. Please verify your Groq API key in Streamlit Secrets, `.env`, or the sidebar."
            )
        else:
            response = AIMessage(content=f"⚠️ [Groq API Error]: HTTP {e.response.status_code} - {e}")
    except (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError) as e:
        if active_provider == "ollama":
            response = AIMessage(
                content=f"⚠️ [Ollama Connection Error]: Unable to connect to local Ollama server at {active_ollama_url}. Please start it using 'ollama serve' or 'ollama run {DEFAULT_OLLAMA_MODEL}'."
            )
        else:
            response = AIMessage(content=f"⚠️ [Network Error]: Could not reach Groq servers: {e}")
    except Exception as e:
        err_msg = str(e)
        err_lower = err_msg.lower()
        status_code = getattr(e, "status_code", None)
        if status_code == 429 or "rate_limit" in err_lower or "429" in err_lower:
            response = AIMessage(
                content="⚠️ [Groq Rate Limit]: Token or request limit reached. Please wait a moment or try switching models in the sidebar."
            )
        elif status_code == 401 or "invalid api key" in err_lower or "api_key" in err_lower:
            response = AIMessage(
                content="⚠️ [Groq Authentication Error]: GROQ_API_KEY is missing or invalid. Please check Streamlit Secrets, `.env`, or the sidebar."
            )
        else:
            response = AIMessage(content=f"⚠️ [Error]: {err_msg}")

    return {"messages": [response]}


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit"]:
                break

            response = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )

            print("\nAI:", response["messages"][-1].content)
        except Exception as e:
            print(f"\n[Error]: {e}")
