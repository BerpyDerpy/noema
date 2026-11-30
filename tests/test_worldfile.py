import pytest
import yaml

from noma.sim.worldfile import WorldFileError, load_world


def breaks(tiny, edit, message):
    with pytest.raises(WorldFileError, match=message) as caught:
        load_world(tiny.files(edit))
    return str(caught.value)


def test_errors_name_file_and_line(tiny):
    def edit(w):
        w["objects"]["types"]["base"]["properties"]["tint"]["table"][0]["chance"] = {"red": 0.5, "blue": 0.6}
    text = breaks(tiny, edit, "add to 1.1")
    file, line = text.split(": ")[0].rsplit(":", 1)
    assert file.endswith("objects.yaml") and int(line) > 1


@pytest.mark.parametrize("edit, message", [
    (lambda w: w["environment"].update(colour=1), "unknown key 'colour'"),
    (lambda w: w["environment"].pop("budget"), "'budget' is missing"),
    (lambda w: w["environment"]["rover_start"].update(on="sky"), "unknown thing type 'sky'"),
    (lambda w: w["environment"]["budget"].update(battery_wh="lots"), "must be a number"),
    (lambda w: w["environment"]["budget"].update(battery_wh={"range": [5, 1]}), "smaller first"),
    (lambda w: w["environment"]["place"].append({"type": "wall", "pattern": "spiral"}), "unknown pattern"),
    (lambda w: w["objects"]["types"]["base"].update(hazard_when=[{"kind": "huge"}]), "'huge' is not a value"),
    (lambda w: w["objects"]["types"]["base"].update(starts_as={}), "every hidden variable"),
    (lambda w: w["objects"]["types"]["base"]["properties"]["tint"]["table"].pop(), "last row"),
    (lambda w: w["objects"]["dynamics"].append({"name": "x", "kind": "hop"}), "change or spread"),
    (lambda w: w["actions"]["drive"].update(max_hop_m=2.0), "max_hop_m"),
    (lambda w: w["actions"]["sensors"]["near"]["reads"][0].update(property="smell"), "no property 'smell'"),
    (lambda w: w["actions"]["sensors"]["wide"].update(range_m=9), "does not cover"),
    (lambda w: w["display"]["types"].pop("wall"), "exactly the thing types"),
])
def test_mistakes_are_caught(tiny, edit, message):
    breaks(tiny, edit, message)


def test_on_off_yes_no_are_names(tiny):
    path = tiny.files()
    f = path / "objects.yaml"
    f.write_text(f.read_text().replace("plain", "on").replace("odd", "off"))
    assert load_world(path).raw["objects"]["types"]["base"]["hidden"]["kind"] == ["on", "off"]


def test_repeated_keys_are_caught(tiny):
    path = tiny.files()
    with open(path / "display.yaml", "a") as f:
        f.write("schema: again\n")
    with pytest.raises(WorldFileError, match="appears twice"):
        load_world(path)


def test_ranges_vary_by_seed_but_not_by_neighbouring_settings(tiny):
    def edit(w):
        w["environment"]["budget"]["battery_wh"] = {"range": [50, 60]}
    def edit_more(w):
        edit(w)
        w["environment"]["budget"]["time_s"] = {"range": [100, 900]}
    a, b = load_world(tiny.files(edit)), load_world(tiny.files(edit_more))
    batteries = [a.for_seed(s)["environment"]["budget"]["battery_wh"] for s in range(1, 30)]
    assert len(set(batteries)) > 3 and all(50 <= x <= 60 for x in batteries)
    assert batteries == [b.for_seed(s)["environment"]["budget"]["battery_wh"] for s in range(1, 30)]


def test_impossible_guarantee_is_reported(tiny):
    def edit(w):
        w["environment"]["guarantee"] = {"start_is_safe_within_m": 0}
        w["objects"]["types"]["base"]["hazard_when"] = [{"kind": "plain"}]
    from noma.sim.engine import Sim
    with pytest.raises(WorldFileError, match="no layout"):
        Sim(load_world(tiny.files(edit)), 1)
