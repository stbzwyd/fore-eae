"""cmdchan server: all infer/check sampling adds the command-channel delta."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
sys.path.insert(0, str(ROOT/'eval'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmdchan_model import add_cmdchan_to_train_config, install_observation_adapter


def install():
    original = eae_config.build_config
    def build(*args, **kwargs):
        native, config = original(*args, **kwargs)
        config = add_cmdchan_to_train_config(config, base_init=False)
        from openpi.training import config as upstream
        upstream._CONFIGS_DICT[eae_config.CONFIG_NAME] = config
        return native, config
    eae_config.build_config = build
    install_observation_adapter()


if __name__ == '__main__':
    install()
    import eae_serve
    eae_serve.main()
