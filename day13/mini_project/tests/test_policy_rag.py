from types import SimpleNamespace
import ai_project_skeleton.policy_rag as rag


def test_refuses_when_no_results(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda query: [])

    result = rag.answer("What is the company's maternity leave policy?")

    assert result == "I don't know based on the provided policies."


def test_refuses_when_score_is_low(monkeypatch):
    fake_results = [
        {
            "chunk_id": "test_1",
            "score": rag.SCORE_THRESHOLD - 0.1,
            "metadata": {
                "source": "hr_leave_policy.md",
                "section": "Leave"
            },
            "text": "Sample policy text"
        }
    ]

    monkeypatch.setattr(rag, "retrieve", lambda query: fake_results)

    result = rag.answer("Unrelated question")

    assert result == "I don't know based on the provided policies."


def test_generates_answer_with_fake_llm(monkeypatch):
    fake_results = [
        {
            "chunk_id": "hr_leave_policy_1",
            "score": rag.SCORE_THRESHOLD + 0.1,
            "metadata": {
                "source": "hr_leave_policy.md",
                "section": "Casual Leave"
            },
            "text": "Employees receive 12 casual leave days per year."
        }
    ]

    class FakeModels:
        def generate_content(self, model, contents):
            return SimpleNamespace(
                text="Employees receive 12 casual leave days per year. [hr_leave_policy_1]"
            )

    fake_client = SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(rag, "retrieve", lambda query: fake_results)
    monkeypatch.setattr(rag, "client", fake_client)

    result = rag.answer("How many casual leave days are allowed?")

    assert "12 casual leave days" in result
    assert "[hr_leave_policy_1]" in result