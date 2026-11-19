"""Install the wrist model into the existing scale-up E0 and E1 policy server."""
import dataclasses
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scaleup_20261104'))
from serve_scale import eae_config, install as _install_scale
from supplement_model import SupplementConfig


def install_supplement():
    _install_scale('bottleneck')
    build_scale = eae_config.build_config

    def build(*args, **kwargs):
        native, cfg = build_scale(*args, **kwargs)
        model = SupplementConfig(**dataclasses.asdict(cfg.model))
        cfg = dataclasses.replace(cfg, model=model)
        from openpi.training import config
        config._CONFIGS_DICT[eae_config.CONFIG_NAME] = cfg
        return native, cfg

    eae_config.build_config = build


def main():
    # Preserve the baseline server's paired sampler, RPC adapter and FM-only metadata.
    import serve_scale
    def install(interface):
        if interface != 'bottleneck':
            raise ValueError('The wrist checkpoint uses the bottleneck interface')
        install_supplement()
    serve_scale.install = install
    sys.argv[1:1] = ['--interface', 'bottleneck']
    serve_scale.main()


if __name__ == '__main__':
    main()
