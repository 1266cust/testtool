from __future__ import annotations

from test_tool.llm.client import LLMClient


def parse(text: str) -> dict:
    return LLMClient()._parse_json_response(text)


class TestJsonResponseParsing:
    def test_plain_json(self):
        assert parse('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        text = '```json\n{"a": 1, "b": [1, 2]}\n```'
        assert parse(text) == {"a": 1, "b": [1, 2]}

    def test_json_with_surrounding_prose(self):
        text = '这是我的结果：\n{"score": 90}\n请查收。'
        assert parse(text)["score"] == 90

    def test_truncated_inside_string(self):
        text = '{"issues": [{"case_id": "TC-1", "description": "步骤不够具体'
        result = parse(text)
        assert result["issues"][0]["case_id"] == "TC-1"

    def test_truncated_inside_array(self):
        text = '{"items": [1, 2, 3'
        result = parse(text)
        assert result["items"] == [1, 2, 3]

    def test_truncated_mid_element(self):
        text = '{"issues": [{"case_id": "TC-1"}, {"case_id": "TC-2", "desc": "未完成'
        result = parse(text)
        assert isinstance(result["issues"], list)
        assert result["issues"][0]["case_id"] == "TC-1"

    def test_truncated_nested_with_commas_in_string(self):
        text = '{"summary": "a, b, c", "items": ["x, y", "z'
        result = parse(text)
        assert result["summary"] == "a, b, c"
