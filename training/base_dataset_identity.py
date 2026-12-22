"""CPU exact typed-value identity for Parquet re-encoding diagnostics.

Includes schema, metadata, row order, numeric dtypes/values, image encoded bytes,
paths, and labels; excludes Parquet compression/page layout. This is a separate
content identity, never a claim that original file SHA values are equal.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def content_sha(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    h=hashlib.sha256();h.update(b'robotwin-parquet-exact-typed-values-v1\0')
    def blob(value):h.update(struct.pack('<Q',len(value)));h.update(value)
    def value(item,typ):
        if item is None:h.update(b'\0');return
        h.update(b'\1')
        if pa.types.is_struct(typ):
            for field in typ:value(item[field.name],field.type)
        elif pa.types.is_list(typ) or pa.types.is_fixed_size_list(typ) or pa.types.is_large_list(typ):
            h.update(struct.pack('<Q',len(item)))
            for x in item:value(x,typ.value_type)
        elif pa.types.is_binary(typ) or pa.types.is_large_binary(typ):blob(item)
        elif pa.types.is_string(typ) or pa.types.is_large_string(typ):blob(item.encode())
        elif pa.types.is_boolean(typ):h.update(b'\1' if item else b'\0')
        elif pa.types.is_floating(typ):h.update(struct.pack('<f' if typ.bit_width==32 else '<d',item))
        elif pa.types.is_integer(typ):h.update(int(item).to_bytes(typ.bit_width//8,'little',signed=pa.types.is_signed_integer(typ)))
        else:raise TypeError('Unregistered dataset type '+str(typ))
    file=pq.ParquetFile(path);schema=file.schema_arrow
    for field in schema:blob(field.name.encode());blob(str(field.type).encode());h.update(bytes([field.nullable]))
    for key,item in sorted((schema.metadata or {}).items()):blob(key);blob(item)
    h.update(struct.pack('<Q',file.metadata.num_rows))
    for batch in file.iter_batches(batch_size=64):
        # Row-major canonical order makes record-batch boundaries immaterial.
        cols=[column.to_pylist() for column in batch.columns]
        for row in range(batch.num_rows):
            for field,col in zip(schema,cols):value(col[row],field.type)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('files',nargs='+',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    rows=[dict(path=str(path.resolve()),bytes=path.stat().st_size,content_sha256=content_sha(path)) for path in a.files]
    result=dict(protocol='robotwin-parquet-exact-typed-values-v1',files=rows,all_content_equal=len({r['content_sha256'] for r in rows})==1,file_byte_identity_claimed=False)
    if a.out:
        with a.out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
