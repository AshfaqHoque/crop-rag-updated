from scripts.evaluate_rag import parse_questions


def test_parse_questions_reads_expected_answers_and_behaviours(tmp_path):
    question_file = tmp_path / "questions.md"
    question_file.write_text(
        "### Q001 — প্রশ্ন কী?\n\n"
        "**Expected answer:** সঠিক উত্তর।\n\n"
        "### Q002 — What should the assistant do?\n\n"
        "**Expected behaviour:** Do not invent unsupported information.\n",
        encoding="utf-8",
    )

    assert parse_questions(question_file) == [
        {"id": 1, "question": "প্রশ্ন কী?", "expected": "সঠিক উত্তর।"},
        {
            "id": 2,
            "question": "What should the assistant do?",
            "expected": "Do not invent unsupported information.",
        },
    ]
