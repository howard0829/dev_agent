"""위임 도구 파라미터 스키마 — 선택 인자가 필수로 굳지 않게 고정한다.

## 왜 이 테스트가 있나

`claude_agent_sdk.tool`은 **단순 dict 스키마의 모든 키를 required로** 펼친다
(`{"a": str, "b": str}` → `required: ["a", "b"]`). 그래서 `{"pattern": str, "path": str}`로
적어 둔 glob/grep은, 모델이 표준 Glob처럼 `pattern`만 넘기는 정상 호출을
`Input validation error: 'path' is a required property`로 거부했다(실측 2026-08-07).
클라 tool-executor는 `path`가 없으면 워크스페이스 루트를 쓰므로(`args.path ? … : this.workspace`)
**서버 스키마만 표준보다 엄격했던** 것이다.

⚠ SDK 내부 동작(§11 미검증)에 기대는 수정이라, 여기서 **required 목록을 값으로 고정**한다.
SDK가 JSON Schema dict를 그대로 통과시키지 않게 바뀌면 이 테스트가 아니라 실사용이 먼저
깨지므로, SDK 업그레이드 시 스모크 테스트를 함께 돌릴 것.
"""

from __future__ import annotations

import pytest

from deepassist.tools import registry


def spec(mcp_name: str) -> registry.DelegatedTool:
    return next(t for t in registry.DELEGATED if t.mcp_name == mcp_name)


@pytest.mark.parametrize("name", ["glob", "grep"])
def test_path_is_optional(name):
    params = spec(name).params
    # JSON Schema 형태여야 SDK가 required를 자기 마음대로 채우지 않는다.
    assert params["type"] == "object"
    assert params["required"] == ["pattern"]
    assert "path" in params["properties"]        # 선택 인자로 **존재는** 해야 한다
    assert params["properties"]["path"]["type"] == "string"


def test_read_requires_only_file_path():
    """`read`는 범위 인자를 얻으면서 JSON Schema가 됐다(ADR-0010) — **필수는 여전히 하나**다.

    단순 dict에 `start_line`을 더하면 SDK가 그것까지 required로 펼쳐, 모델이 `file_path`만
    넘기는 평범한 호출이 전부 거부된다(glob의 `path`가 그랬던 것과 같은 함정).
    """
    params = spec("read").params
    assert params["type"] == "object"
    assert params["required"] == ["file_path"]
    assert params["properties"]["file_path"]["type"] == "string"


@pytest.mark.parametrize("name,keys", [
    ("write", {"file_path", "content"}),
    ("edit", {"file_path", "old_string", "new_string"}),
    ("bash", {"command"}),
])
def test_required_only_tools_keep_simple_schema(name, keys):
    """전 인자가 필수인 도구는 단순 dict 그대로 둔다 — 불필요한 JSON Schema 변환 금지."""
    params = spec(name).params
    assert set(params) == keys
    assert all(v is str for v in params.values())
