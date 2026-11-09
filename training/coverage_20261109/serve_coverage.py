"""Pure-FM coverage trial serving, including 16/32/64 query variants.

Pass --interface raw_prefix|bottleneck and --queries 16|32|64, then the ordinary
EAE server arguments. The public protocol/frozen evaluation worker is unchanged.
"""
import argparse
import dataclasses
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--interface', choices=['raw_prefix', 'bottleneck'], required=True)
    p.add_argument('--queries', type=int, choices=[16, 32, 64], default=32)
    args, rest = p.parse_known_args()
    sys.path.insert(0, str(HERE))
    if socket.gethostname().startswith('dsw-'):
        import launch
        launch.h20_bootstrap()
    sys.path.insert(0, str(ROOT / 'training/scaleup_20261104'))
    import serve_scale
    previous_install = serve_scale.install

    def install(interface):
        previous_install(interface)
        original = serve_scale.eae_config.build_config

        def build(*values, **kwargs):
            native, cfg = original(*values, **kwargs)
            cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model,
                craft_skill_queries=args.queries, craft_state_queries=args.queries))
            from openpi.training import config as upstream
            upstream._CONFIGS_DICT[serve_scale.eae_config.CONFIG_NAME] = cfg
            return native, cfg

        serve_scale.eae_config.build_config = build

    serve_scale.install = install
    # H20 bootstrap changes eae_config.RUN to the physical shared runtime;
    # the reusable server's derived StarVLA path is then not the source path.
    sys.path.insert(0, str(ROOT.parents[2] / 'starvla'))
    sys.argv = [sys.argv[0], '--interface', args.interface, *rest]
    return serve_scale.main()


if __name__ == '__main__':
    main()
