"""CPU-only, one-episode byte/semantic equivalence probe for the pinned converter.

Reads existing immutable B0 processed data/reference, writes a NEW E validation
directory. Does not convert/download on H20 or modify CONTROL/package files.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT.parent/'20261019_pi05_control_confirmation'
REPO='fore/robotwin2_clean50x50_official_pi05'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--serial-io',action='store_true');a=p.parse_args()
    order_path=CONTROL/'official_data/order_manifest.json';manifest=json.loads(order_path.read_text());entry=manifest['episodes'][0]
    reference=CONTROL/'official_data/lerobot'/REPO/'data/chunk-000/episode_000000.parquet'
    info=dict(source=entry['path'],instruction=entry['instruction'],order_sha256=sha(order_path),reference=str(reference),reference_sha256=sha(reference),training_started=False)
    if not a.execute:print(json.dumps(dict(status='INSPECT',**info),indent=2));return
    assert a.out is not None,'--execute requires --out'
    out=a.out.resolve();assert out.is_relative_to(ROOT) and not out.exists(),'New output must be inside E'
    out.mkdir(parents=True);os.environ.update(HF_LEROBOT_HOME=str(out/'lerobot'),HF_DATASETS_CACHE=str(out/'cache'),CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    import numpy as np
    import pyarrow.parquet as pq
    converter_path=CONTROL/'training/upstream/RoboTwin/policy/pi05/examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py'
    converter=module('pinned_single_episode_converter',converter_path)
    io_receipt=dict(mode='original_serial_io')
    if not a.serial_io:
        io=module('pinned_single_episode_io',CONTROL/'validation/data_embed/io_patch.py');io_receipt=io.install_io_patch()
    paths=[entry['path']];assert sha(entry['instruction_path'])==entry['instruction_sha256']
    np.random.seed(42)
    config=converter.DatasetConfig(image_writer_processes=2,image_writer_threads=4)
    dataset=converter.create_empty_dataset(REPO,'aloha',mode='image',has_effort=converter.has_effort(paths),has_velocity=converter.has_velocity(paths),dataset_config=config)
    try:converter.populate_dataset(dataset,paths,task='DEBUG',episodes=[0])
    finally:dataset.stop_image_writer()
    rebuilt=out/'lerobot'/REPO/'data/chunk-000/episode_000000.parquet';left=pq.read_table(reference);right=pq.read_table(rebuilt)
    columns={}
    for name in left.column_names:
        aa,bb=left[name].to_pylist(),right[name].to_pylist()
        columns[name]=aa==bb
    result=dict(info,status='PASS' if sha(rebuilt)==info['reference_sha256'] else 'BYTE_MISMATCH',rebuilt=str(rebuilt),rebuilt_sha256=sha(rebuilt),columns_exact=columns,all_columns_exact=all(columns.values()),rows_reference=left.num_rows,rows_rebuilt=right.num_rows,schema_exact=left.schema==right.schema,schema_metadata_exact=left.schema.metadata==right.schema.metadata,converter_sha256=sha(converter_path),io_receipt=io_receipt,scope='Only A100 one existing processed episode; not full raw-ZIP reconstruction, not H20 conversion')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
