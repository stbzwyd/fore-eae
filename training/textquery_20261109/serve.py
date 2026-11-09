"""Same command-only query model and token boundary transform at inference."""
import dataclasses
import importlib.util
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def install_model(cfg):
    from textquery_model import TextQueryConfig, TextQueryDataFactory
    return dataclasses.replace(cfg,model=TextQueryConfig(**dataclasses.asdict(cfg.model)),
        data=TextQueryDataFactory(cfg.data))


def main():
    sys.path.insert(0, str(HERE))
    if socket.gethostname().startswith('dsw-'):
        # Do not bind this launcher as sys.modules['launch']: the existing H20
        # bootstrap deliberately imports the pilot launcher under that name.
        spec=importlib.util.spec_from_file_location('textquery_serving_launcher',HERE/'launch.py')
        launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
        launcher.coverage.h20_bootstrap()
    sys.path.insert(0, str(ROOT/'training/scaleup_20261104'))
    import serve_scale
    previous_install = serve_scale.install

    def install(interface):
        if interface != 'bottleneck':
            raise ValueError('Text-query service requires its bottleneck checkpoint')
        previous_install(interface)
        original = serve_scale.eae_config.build_config

        def build(*args, **kwargs):
            native, cfg = original(*args, **kwargs)
            cfg = install_model(cfg)
            from openpi.training import config as upstream
            upstream._CONFIGS_DICT[serve_scale.eae_config.CONFIG_NAME] = cfg
            return native, cfg

        serve_scale.eae_config.build_config = build
        from textquery_model import install_observation_adapter
        install_observation_adapter()

    serve_scale.install = install
    sys.path.insert(0, str(ROOT.parents[2]/'starvla'))
    sys.argv = [sys.argv[0], '--interface', 'bottleneck', *sys.argv[1:]]
    return serve_scale.main()


if __name__ == '__main__':
    main()
