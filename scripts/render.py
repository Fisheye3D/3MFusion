"""Render 3MF files side by side to a PNG: shot.py out.png file... [--explode]"""
import sys; sys.path.insert(0,'src')
import numpy as np, pyvista as pv
from threemfusion.io.read_mesh import read_any
args=[a for a in sys.argv[2:] if a!='--explode']; ex='--explode' in sys.argv
pl=pv.Plotter(off_screen=True,shape=(1,len(args)),window_size=(700*len(args),700))
for i,a in enumerate(args):
    d=read_any(a); pl.subplot(0,i); pl.background_color='#20242b'
    c0=np.mean([p.bounds().mean(0) for p in d.parts],0)
    for p in d.parts:
        s=p.surface(); v=s.vertices+((p.bounds().mean(0)-c0)*.9 if ex else 0)
        m=pv.PolyData.from_regular_faces(v,s.faces); m.cell_data['c']=np.array([c.rgb for c in d.palette],np.uint8)[s.labels]
        pl.add_mesh(m,scalars='c',rgb=True,smooth_shading=False)
    pl.camera_position=[(1,-1.6,.8),(0,0,0),(0,0,1)]; pl.reset_camera()
pl.screenshot(sys.argv[1])
