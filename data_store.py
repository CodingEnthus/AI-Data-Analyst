"""
Session-aware dataset storage for AI Data Analyst.

- Inside a Streamlit session, stores the active DataFrame in `st.session_state`
  so concurrent users never overwrite each other's uploaded datasets.
- Propagates the active session container via `contextvars.ContextVar` so tools
  executed inside LangGraph worker threads still access the right user's DataFrame.
- Outside Streamlit (CLI mode and unit tests), falls back to a module-level reference.
"""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_SESSION_BOX_KEY = "_data_store_box"
_session_box_var: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "ai_data_analyst_session_box", default=None
)
_fallback_df: Any = None


def _get_streamlit_session_state() -> Any:
    """Return st.session_state when running inside an active Streamlit script context."""
    try:
        import streamlit as st

        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import (
                get_script_run_ctx,
            )
        except ImportError:
            from streamlit.runtime.scriptrunner import get_script_run_ctx  # type: ignore

        try:
            ctx = get_script_run_ctx(suppress_warning=True)
        except TypeError:
            ctx = get_script_run_ctx()
        if ctx is not None:
            return st.session_state
    except Exception:
        pass
    return None


def _get_or_create_box(session_state: Any) -> dict[str, Any]:
    """Return the mutable dict holding the session's DataFrame and bind it to ContextVar."""
    if _SESSION_BOX_KEY not in session_state:
        session_state[_SESSION_BOX_KEY] = {"df": None}
    box = session_state[_SESSION_BOX_KEY]
    _session_box_var.set(box)
    return box


def get_df() -> Any:
    """Get the active DataFrame for the current user session or CLI process."""
    session_state = _get_streamlit_session_state()
    if session_state is not None:
        return _get_or_create_box(session_state)["df"]

    box = _session_box_var.get()
    if box is not None:
        return box["df"]

    return _fallback_df


def set_df(value: Any) -> None:
    """Set the active DataFrame for the current user session or CLI process."""
    global _fallback_df
    session_state = _get_streamlit_session_state()
    if session_state is not None:
        _get_or_create_box(session_state)["df"] = value
        return

    box = _session_box_var.get()
    if box is not None:
        box["df"] = value
        return

    _fallback_df = value


@contextmanager
def session_scope(session_state: Any = None) -> Iterator[None]:
    """Ensure the active Streamlit session's DataFrame box is bound for nested/threaded calls."""
    if session_state is None:
        session_state = _get_streamlit_session_state()
    if session_state is None:
        yield
        return

    box = _get_or_create_box(session_state)
    token = _session_box_var.set(box)
    try:
        yield
    finally:
        _session_box_var.reset(token)


class _DataStoreModule(types.ModuleType):
    """Module proxy exposing `data_store.df` with transparent per-session isolation."""

    @property
    def df(self) -> Any:
        return get_df()

    @df.setter
    def df(self, value: Any) -> None:
        set_df(value)


_current_module = sys.modules[__name__]
_current_module.__class__ = _DataStoreModule
