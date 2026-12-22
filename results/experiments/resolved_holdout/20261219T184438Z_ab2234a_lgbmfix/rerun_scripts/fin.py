import sys; sys.argv=["x","status"]
try:
    from ev import *
except SystemExit: pass
run.stage_finalize(cfg,rd)
