import pytest

from controller import stack
import common


@pytest.fixture(scope="session")
def live_stack(tmp_path_factory):
    """Real upstream MCP server + real TypeScript proxy on test ports."""
    d = tmp_path_factory.mktemp("stack")
    with stack(3201, 3200, d / "tool_traces.jsonl", d / "cassettes", d) as admin:
        yield {"admin": admin, "dir": d}
