from anima_hovawart.config import load_config


def test_default_config_loads():
    config = load_config("configs/default.toml")
    assert config.project.codename == "HOVAWART"
    assert config.mapping.bayes_decay_alpha == 0.1
    assert config.yolo26.model == "yolo26m.pt"
