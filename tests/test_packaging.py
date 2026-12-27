from pathlib import Path

import personal_research_agent


def test_editable_install_exposes_src_package() -> None:
    package_file = Path(personal_research_agent.__file__).resolve()
    expected = Path(__file__).resolve().parents[1] / "src" / "personal_research_agent" / "__init__.py"
    assert package_file == expected
