"""H20 only: make cuRobo's second-stage warp reductions well defined on sm_90.
The original shuffles with mask2 = lanes < elems while all 32 lanes of warp 0 execute and read lanes >= elems
(undefined behaviour; traps with 'illegal instruction' on H20). Lanes >= elems now contribute 0 under FULL_MASK,
and line_search (which only ran lanes < elems) now runs all of warp 0 so the FULL_MASK shuffle cannot hang.
Originals are kept as *.cu.orig."""
import re, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ['lbfgs_step_kernel.cu', 'line_search_kernel.cu']:
    p = root/name; orig = p.with_suffix('.cu.orig')
    if not orig.exists(): shutil.copy2(p, orig)
    s = orig.read_text()
    s, n1 = re.subn(r'psum_t\s+val2\s*=\s*data\[threadIdx\.x % 32\];',
                    'psum_t val2 = (threadIdx.x % 32) < elems ? data[threadIdx.x % 32] : (psum_t)0;', s)
    s, n2 = re.subn(r'__shfl_down_sync\(mask2,', '__shfl_down_sync(FULL_MASK,', s)
    s, n3 = re.subn(r'if \(threadIdx\.x < elems\)', 'if (threadIdx.x / 32 == 0)', s)
    p.write_text(s); print(name, 'val2 init', n1, 'shfl', n2, 'warp0', n3)
