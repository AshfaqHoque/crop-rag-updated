import pytest

from evaluation.evaluate_rag import (
    filter_questions_by_categories,
    parse_questions,
    summarize_sections,
)


def test_parse_questions_reads_expected_answers_and_behaviours(tmp_path):
    question_file = tmp_path / "questions.md"
    question_file.write_text(
        "## 1. Direct questions\n\n"
        "### Q001 — প্রশ্ন কী?\n\n"
        "**Expected answer:** সঠিক উত্তর।\n\n"
        "## 2. Safety questions\n\n"
        "### Q002 — What should the assistant do?\n\n"
        "**Expected behaviour:** Do not invent unsupported information.\n",
        encoding="utf-8",
    )

    assert parse_questions(question_file) == [
        {
            "id": 1,
            "question": "প্রশ্ন কী?",
            "expected": "সঠিক উত্তর।",
            "section": "Section 1: Direct questions",
            "category": 1,
        },
        {
            "id": 2,
            "question": "What should the assistant do?",
            "expected": "Do not invent unsupported information.",
            "section": "Section 2: Safety questions",
            "category": 2,
        },
    ]


def test_filter_questions_by_categories_selects_requested_sections():
    questions = [
        {"id": 1, "category": 1},
        {"id": 2, "category": 2},
        {"id": 3, "category": 3},
    ]

    assert filter_questions_by_categories(questions, [1, 3]) == [
        {"id": 1, "category": 1},
        {"id": 3, "category": 3},
    ]


def test_filter_questions_by_categories_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unknown category number"):
        filter_questions_by_categories([{"id": 1, "category": 1}], [4])


def test_summarize_sections_reports_average_and_total_points():
    questions = [
        {"id": 1, "section": "Section A"},
        {"id": 2, "section": "Section A"},
        {"id": 3, "section": "Section B"},
    ]

    assert summarize_sections(questions, [5, 3, 2]) == [
        {
            "section": "Section A",
            "questions": 2,
            "average_score": 4.0,
            "points": 8,
            "possible_points": 10,
        },
        {
            "section": "Section B",
            "questions": 1,
            "average_score": 2.0,
            "points": 2,
            "possible_points": 5,
        },
    ]
