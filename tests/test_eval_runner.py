from scripts.evaluate import required_docs_for_message

def test_case_level_retrieval_expectation_applies_to_first_message_only():
    case = {"required_retrieved_documents": ["imported_memory_note"]}
    assert required_docs_for_message(case, {"operation": "message"}, 0) == ["imported_memory_note"]
    assert required_docs_for_message(case, {"operation": "message"}, 1) == []

def test_step_level_retrieval_expectation_overrides_case_level():
    case = {"required_retrieved_documents": ["first"]}
    step = {"required_retrieved_documents": ["second"]}
    assert required_docs_for_message(case, step, 0) == ["second"]
