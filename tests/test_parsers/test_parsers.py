import pytest
from pathlib import Path
from test_tool.parsers.text_parser import read_text_file
from test_tool.parsers.csv_parser import read_csv_file
from test_tool.parsers.json_parser import read_json_file
from test_tool.parsers.html_parser import read_html_file
from test_tool.parsers.image_parser import extract_text_from_file


class TestTextParser:
    def test_read_text_file(self, tmp_path: Path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("Hello World\n这是测试", encoding="utf-8")

        content = read_text_file(file_path)
        assert content == "Hello World\n这是测试"


class TestCSVParser:
    def test_read_csv_file(self, tmp_path: Path):
        file_path = tmp_path / "test.csv"
        file_path.write_text("列A,列B,列C\n值1,值2,值3\n值4,值5,值6", encoding="utf-8-sig")

        content = read_csv_file(file_path)
        assert "列A | 列B | 列C" in content
        assert "值1 | 值2 | 值3" in content


class TestJSONParser:
    def test_read_json_file(self, tmp_path: Path):
        file_path = tmp_path / "test.json"
        file_path.write_text('{"key": "value", "number": 123}', encoding="utf-8")

        content = read_json_file(file_path)
        assert '"key"' in content
        assert '"value"' in content
        assert '"number"' in content


class TestHTMLParser:
    def test_read_html_static_text(self, tmp_path: Path):
        file_path = tmp_path / "page.html"
        file_path.write_text(
            "<html><head><title>登录页</title>"
            "<style>.a{color:red}</style></head>"
            "<body><h1>用户登录</h1><p>请输入账号和密码</p>"
            "<input placeholder='请输入手机号'><button>登录</button>"
            "<script>var x = 1; alert('不该出现');</script>"
            "</body></html>",
            encoding="utf-8",
        )

        content = read_html_file(file_path)
        assert "用户登录" in content
        assert "请输入账号和密码" in content
        assert "请输入手机号" in content
        assert "登录" in content
        # 样式与脚本不应作为文本出现
        assert "color:red" not in content
        assert "var x = 1" not in content

    def test_read_html_js_template_literal(self, tmp_path: Path):
        file_path = tmp_path / "spa.html"
        file_path.write_text(
            "<html><body><div id='app'></div>"
            "<script>"
            "function render(){"
            "document.getElementById('app').innerHTML = "
            "`<h2>高保障池</h2><p>利用率 85% · 3 个 P1 服务</p>`;"
            "}"
            "</script></body></html>",
            encoding="utf-8",
        )

        content = read_html_file(file_path)
        assert "高保障池" in content
        assert "利用率 85%" in content

    def test_read_html_gbk_encoding(self, tmp_path: Path):
        file_path = tmp_path / "gbk.html"
        html = "<html><body><h1>资源总览</h1><p>纳管总卡数</p></body></html>"
        file_path.write_bytes(html.encode("gbk"))

        content = read_html_file(file_path)
        assert "资源总览" in content
        assert "纳管总卡数" in content

    def test_extract_text_from_file_routes_html(self, tmp_path: Path):
        file_path = tmp_path / "route.html"
        file_path.write_text("<html><body><h1>路由测试</h1></body></html>", encoding="utf-8")

        assert extract_text_from_file(file_path) == read_html_file(file_path)