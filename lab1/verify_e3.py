"""Part E3 evidence quoted in the report, recomputed from the saved outputs.

    python lab1/verify_e3.py      (run from the repository root, after Parts C, D and E)

Prints: TSDF missed-collision distances, the opacity of the Gaussians that trigger
3DGS false alarms, and the share of 3DGS / VGGT points far from every real surface.
Uses the flying-robot labels (every surface is an obstacle).
"""
import sys; sys.path[:0]=["lab1","."]
import numpy as np, torch, open3d as o3d, json
import downstream as dn
from dataset import load_eval_scene
from eval_splats import load_splats
R=.15; scene=load_eval_scene(__import__("pathlib").Path("data/lab1"))
pts=np.load("results/e/test_points_seed0_r0.15.npy"); v,f=scene.gt_mesh()
dist=lambda p: dn._raycasting_scene(v,f).compute_distance(o3d.core.Tensor(np.asarray(p,np.float32))).numpy()
d=dist(pts); gt=d<=R
t=dn.TSDFOccupancy(scene.depths(scene.train),scene.poses(scene.train),scene.depth_intrinsics(),voxel_size_m=.04,robot_radius_m=R)
fn=gt&~t.is_occupied(pts); print("flying FN",fn.sum(),"dist cm q10/50/90",np.quantile(d[fn],[.1,.5,.9])*100)
print("tsdf attrs",[k for k in vars(t)])
q=dn.SplatOccupancy(load_splats("results/c/splats.npz"),robot_radius_m=R)
fp=q.is_occupied(pts)&~gt; p=torch.from_numpy(pts[fp].astype(np.float32)).to(q.device); tr=[]
with torch.no_grad():
  for s in range(0,len(p),8):
    D=p[s:s+8,None]-q.means[None]; c=q.icov
    qq=c[:,0]*D[...,0]**2+c[:,1]*D[...,1]**2+c[:,2]*D[...,2]**2+c[:,3]*D[...,0]*D[...,1]+c[:,4]*D[...,0]*D[...,2]+c[:,5]*D[...,1]*D[...,2]
    tr.append((q.alpha*torch.exp(-.5*qq)).argmax(1).cpu())
tr=torch.cat(tr).numpy(); a=q.alpha.cpu().numpy()[tr]
print("FP",fp.sum(),"trigger opacity min/10/50/90",a.min(),np.quantile(a,[.1,.5,.9]))
surf=np.load("results/c/surface_points.npy"); vg=np.load("results/d/vggt_main.npz")["points_world"]
for n,c in (("3dgs",surf),("vggt",vg)):
  x=dist(c); print(n,"pts dist to mesh: >5cm",(x>.05).mean(),">15cm",(x>.15).mean(),"mean",x.mean())
print("test point height above lowest mesh z: q",np.quantile(pts[:,2]-v[:,2].min(),[.05,.5,.95]),"extent",np.ptp(v[:,2]))
