import pytest

from src.config import load_config, random_state


def test_committed_config_has_no_conflict_markers():
    from src.config import CONFIG_PATH
    text = CONFIG_PATH.read_text()
    assert not any(m in text for m in ("<<<<<<<", "=======", ">>>>>>>"))
    assert random_state() == 42


def test_load_config_ignores_comments_and_blanks(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("# a comment\n\nrandom_state = 7\n")
    assert load_config(f) == {"random_state": "7"}


@pytest.mark.parametrize("bad", ["<<<<<<< HEAD\n", "no_equals_here\n", "=5\n"])
def test_load_config_rejects_malformed_lines(tmp_path, bad):
    f = tmp_path / "c.txt"
    f.write_text(bad)
    with pytest.raises(ValueError):
        load_config(f)


def test_split_is_reproducible_and_seed_driven():
    from src.data import load_data
    a = load_data()[1].index.tolist()
    assert a == load_data()[1].index.tolist()
    assert a != load_data(random_state=1)[1].index.tolist()
