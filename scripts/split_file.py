"""Split every painted part of a file and report: split_file.py in out.3mf [strategy] [clearance]"""
import sys,time; sys.path.insert(0,'src')
from threemfusion.io.read_mesh import read_any
from threemfusion.io.write import write_3mf
from threemfusion.geometry.partition import *
from threemfusion.geometry.validate import check_split
d=read_any(sys.argv[1]); st=SplitSettings(Strategy(sys.argv[3] if len(sys.argv)>3 else 'through'),clearance=float(sys.argv[4]) if len(sys.argv)>4 else 0)
out=[]
for p in d.parts:
    t=time.time(); r=split_part(p,d.palette,st); a=time.time()-t; q=check_split(r.original,r.solids,r.parts,p.paint)
    print(f"{p.name} {st.strategy.value} split {a:.1f}s check {time.time()-t-a:.1f}s ok={q.ok} {q.problems} {q.warnings} vol {q.original_volume:.3f}/{q.parts_volume:.3f} miss {q.missing_volume:.1e} extra {q.extra_volume:.1e} over {q.overlap_volume:.1e} dev {q.surface_deviation:.1e} color {q.color_area_error:.1e} border {q.color_border_error:.3f}/{q.color_border_max:.3f}",r.notes)
    for x in r.parts: print('   %-55s %7d tris %3d pieces %10.2f mm3 %s %s'%(x.name,len(x.faces),x.report.pieces,x.report.diagnosis.volume,x.report.problems,x.report.warnings))
    out+=r.parts
write_3mf(out,d.palette,sys.argv[2])
