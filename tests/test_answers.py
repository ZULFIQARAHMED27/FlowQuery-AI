import os

import pytest
import requests
from langchain_community.llms import Ollama
from langchain_community.llms.fake import FakeListLLM
from streamlit.testing.v1 import AppTest

import retrieval
from conftest import ROOT
from rag import RAGSystem

# Nothing listens on port 1, so this behaves like Ollama not running.
OLLAMA_DOWN = "http://127.0.0.1:1"


@pytest.fixture
def index(tmp_path, samples):
    name = str(tmp_path / "manual")
    path = os.path.join(samples, "product_manual.docx")
    assert retrieval.process_documents(path, name, retrieval.embedding_model)
    return name


def test_question_about_a_word_file_is_answered(index):
    rag = RAGSystem(index, llm=FakeListLLM(responses=["Up to 10 hours."]))
    result = rag.query("What is the battery life of the scanner?", k=2)

    assert result["answer"] == "Up to 10 hours."
    assert "battery" in result["formatted_docs"].lower()


def test_ollama_down_is_reported(index):
    rag = RAGSystem(index, llm=Ollama(model="mistral", base_url=OLLAMA_DOWN))
    result = rag.query("What is the battery life?")

    assert "Could not reach Ollama" in result["error"]
    assert "answer" not in result


def test_other_errors_keep_their_own_message(index):
    class BrokenLLM(FakeListLLM):
        def _call(self, *args, **kwargs):
            raise ValueError("model exploded")

    result = RAGSystem(index, llm=BrokenLLM(responses=["unused"])).query("Battery?")

    assert "model exploded" in result["error"]


def test_app_shows_the_ollama_error(index, monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", refuse)

    app = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=30)
    app.run()
    app.sidebar.text_input[0].set_value(index)
    app.main.text_input[0].set_value("What is the battery life?").run()
    next(b for b in app.button if "Get Answer" in b.label).click().run()

    assert not app.exception
    assert any("Could not reach Ollama" in e.value for e in app.error)
    assert not any("No relevant documents" in w.value for w in app.warning)


def test_app_answers_when_ollama_works(index, monkeypatch):
    monkeypatch.setattr(Ollama, "_generate", FakeListLLM(responses=["Up to 10 hours."])._generate)

    app = AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=30)
    app.run()
    app.sidebar.text_input[0].set_value(index)
    app.main.text_input[0].set_value("What is the battery life?").run()
    next(b for b in app.button if "Get Answer" in b.label).click().run()

    assert not app.exception and not app.error
    assert any("Up to 10 hours." in s.value for s in app.success)
