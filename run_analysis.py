import sys
from analysis_lib import *
for s in (sys.argv[1:] or STAGES):
    run_stage(s, force=True)
    print(s, "done", flush=True)
