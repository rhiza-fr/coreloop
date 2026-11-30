"""Tool descriptions and parameter descriptions parsed from numpy-style docstrings."""

from coreloop.tool_registry import parse_docstring, tool
from coreloop.tools import make_tools
from coreloop.tools.bash import make_bash_tool


def test_parse_docstring_splits_description_and_parameters():
    doc = """Summary line that is
        wrapped.

        - item one
        - item two

        Parameters
        ----------
        path :
            Path to the file,
            relative or absolute.
        flag :
            Use ``x``.

        Returns
        -------
        str
        """
    desc, params = parse_docstring(doc)
    assert desc == "Summary line that is wrapped.\n\n- item one\n- item two"
    assert params == {"path": "Path to the file, relative or absolute.", "flag": "Use `x`."}


def test_parse_docstring_without_sections():
    assert parse_docstring("  One line.  ") == ("One line.", {})
    assert parse_docstring(None) == ("", {})


def test_decorated_tool_gets_parameter_descriptions():
    @tool(name="doc_probe", allow_override=True)
    async def probe(path: str, n: int = 1) -> str:
        """Probe a file.

        Parameters
        ----------
        path :
            File to probe.
        n :
            How many times.
        """
        return path

    assert probe.description == "Probe a file."
    assert probe.parameters["properties"] == {
        "path": {"type": "string", "description": "File to probe."},
        "n": {"type": "integer", "description": "How many times.", "default": 1},
    }


def test_builtin_tools_have_clean_descriptions(tmp_path):
    tools = make_tools(tmp_path) + [make_bash_tool(str(tmp_path))]
    for t in tools:
        assert "----" not in t.description and "Parameters" not in t.description, t.name
        assert "  " not in t.description, t.name  # no leftover docstring indentation
        for name, prop in t.parameters["properties"].items():
            assert prop.get("description"), (t.name, name)


def test_edit_and_write_agree_on_when_to_use_write(tmp_path):
    tools = {t.name: t for t in make_tools(tmp_path)}
    assert "use write instead" in tools["edit"].description
    assert tools["write"].description.startswith("Use this to create a file")
