import pytest

from spotifysuggest.config import Config, load_config, parse_override, save_config


def test_yaml_then_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("test_fraction: 0.1\nmodels: [popularity]\nseed: 3\n")
    config = load_config(path, {"seed": 9})
    assert config.test_fraction == 0.1
    assert config.models == ("popularity",)
    assert config.seed == 9  # override wins over file


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        load_config(overrides={"test_frac": 0.1})


def test_round_trip(tmp_path):
    config = Config(seed=5, models=("recent",), k_values=(10, 1))
    save_config(config, tmp_path / "c.yaml")
    loaded = load_config(tmp_path / "c.yaml")
    assert loaded == config
    assert loaded.k_values == (1, 10)


def test_audio_needs_embeddings():
    with pytest.raises(ValueError):
        Config(models=("audio",))
    Config(models=("audio",), embeddings="e.npz")


def test_bad_k_is_rejected():
    with pytest.raises(ValueError):
        Config(k_values=(0, 10))


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        Config(models=("svd",))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("test_fraction=0.1", ("test_fraction", 0.1)),
        ("recent_decay=1e-1", ("recent_decay", 0.1)),
        ("models=[popularity,recent]", ("models", ["popularity", "recent"])),
        ("embeddings=e.npz", ("embeddings", "e.npz")),
    ],
)
def test_parse_override(text, expected):
    assert parse_override(text) == expected


def test_parse_override_needs_equals():
    with pytest.raises(ValueError):
        parse_override("seed")
