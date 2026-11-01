"""CRAFT server: all infer/check sampling uses query-only bottleneck."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'training/loss_variants'))
from craft_model_20261031 import add_craft_to_train_config, install_observation_adapter


def install():
    original = eae_config.build_config
    def build(*args, **kwargs):
        native, config = original(*args, **kwargs)
        # All published recipes share architecture; fm_only/aux K affect only
        # training and are explicitly fixed here, never parsed from --override.
        config = add_craft_to_train_config(config, base_init=False, craft_fm_only=True)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = config
        return native, config
    eae_config.build_config = build
    install_observation_adapter()


if __name__ == '__main__':
    install()
    import eae_serve
    eae_serve.main()
