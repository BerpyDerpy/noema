"""No domain words in code (brief, section 5): they belong only in data files."""

import re
from pathlib import Path

import pytest
import yaml

from noma.sim.worldfile import load_world

ROOT = Path(__file__).parent.parent
WORLDS = sorted(p.parent for p in (ROOT / "worlds").glob("*/environment.yaml"))
CODE = sorted(p for p in (ROOT / "noma").rglob("*") if p.suffix in {".py", ".html", ".js", ".css"})


def words_in(text: str) -> set[str]:
    """Split identifiers too: leafSpots, leaf_spots and "leaf spots" all contain 'leaf'."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {word.lower() for word in re.findall(r"[A-Za-z]+", text)}


def names_in(world: Path) -> set[str]:
    raw = load_world(world).raw
    environment, objects, actions = raw["environment"], raw["objects"], raw["actions"]
    names = {environment["name"], *objects["types"], *actions["sensors"]}
    for area in environment.get("areas", []):
        names.add(area["name"])
        for attribute, value in area.get("attributes", {}).items():
            names.add(attribute)
            names.update(value["choose"] if isinstance(value, dict) else [value])
    for spec in objects["types"].values():
        for variable, values in spec.get("hidden", {}).items():
            names.update([variable, *values])
        for name, prop in spec.get("properties", {}).items():
            names.update([name, *prop.get("values", []), prop.get("unit", "")])
    names.update(rule["name"] for rule in objects.get("dynamics", []))
    return names


def names_in_knowledge(path: Path) -> set[str]:
    names = set()
    for kind in yaml.safe_load(path.read_text())["kinds"].values():
        for name, explanation in kind.get("explanations", {}).items():
            names.update([name, explanation["response"], *explanation["signs"]])
    return names


def banned_words() -> set[str]:
    lists = yaml.safe_load((ROOT / "worlds" / "vocabulary.yaml").read_text())
    banned = set(lists["extra"])
    for world in WORLDS:
        for name in names_in(world):
            banned |= words_in(name)
    for path in (ROOT / "knowledge").glob("*/knowledge.yaml"):
        for name in names_in_knowledge(path):
            banned |= words_in(name)
    return {word for word in banned if len(word) > 1} - set(lists["neutral"])


def offending(text: str, banned: set[str]) -> set[str]:
    neutral = yaml.safe_load((ROOT / "worlds" / "vocabulary.yaml").read_text())["neutral"]
    banned = {w for w in banned if w.removesuffix("s") not in neutral}
    return {w for w in words_in(text) if w in banned or (w.endswith("s") and w[:-1] in banned)}


@pytest.mark.parametrize("path", CODE, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_domain_words(path):
    assert offending(path.read_text(encoding="utf-8"), banned_words()) == set()


def test_the_check_catches_things():
    banned = banned_words()
    assert {"leaf", "spots", "mud", "nutrient", "bearing", "slick", "quarantine", "regrease"} <= banned
    for sample in ("if leaf_spots:", "isYellow = 1", "# avoid mud", "plants = []", "<p>soil</p>"):
        assert offending(sample, banned), sample
    assert len(CODE) > 8 and len(WORLDS) >= 2
