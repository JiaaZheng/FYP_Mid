"""Bake reduced visual meshes in link coordinates for the WebGL viewer."""
import base64
import json
import fast_simplification
import numpy as np
from scipy.spatial.transform import Rotation
from g1 import ROOT, URDF, ET

def encode(arr,dtype):
    return base64.b64encode(np.asarray(arr,dtype=dtype).tobytes()).decode()

def build():
    meshes=[]
    links=[link for link in ET.parse(URDF).findall('link') if link.find('visual') is not None]
    for body,link in enumerate(links):
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh')
            if mesh is None: continue
            stl=(URDF.parent/mesh.get('filename')).read_bytes()
            faces=np.frombuffer(stl,dtype=[('normal','<3f4'),('points','<f4',(3,3)),('attr','<u2')],offset=84)
            pts,idx=np.unique(faces['points'].reshape(-1,3),axis=0,return_inverse=True)
            tri=np.ascontiguousarray(idx.reshape(-1,3),dtype=np.int32)
            if len(tri)>2500:
                pts,tri=fast_simplification.simplify(pts,tri,target_count=2500)
            origin=visual.find('origin')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            pts=Rotation.from_euler('xyz',rpy).apply(pts*np.fromstring(mesh.get('scale','1 1 1'),sep=' '))+xyz
            face_norm=np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]])
            normals=np.zeros_like(pts)
            for i in range(3): np.add.at(normals,tri[:,i],face_norm)
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            assert tri.max()<65536
            material=visual.find('material')
            meshes.append(dict(body=body,material=2 if material is not None and material.get('name')=='dark' else 1,
                               vertices=encode(np.column_stack((pts,normals)),'<f4'),indices=encode(tri,'<u2')))
    dest=ROOT/'viewer/g1'
    dest.mkdir(exist_ok=True)
    (dest/'model.json').write_text(json.dumps(meshes,separators=(',',':')))
    print(len(meshes),'visual meshes')

if __name__=='__main__': build()
