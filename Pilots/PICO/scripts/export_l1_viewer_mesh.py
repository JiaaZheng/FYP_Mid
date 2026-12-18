"""Export the delivery model's visual groups in body-local coordinates."""
import base64
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

def pack(array, dtype):
    return base64.b64encode(array.astype(dtype).tobytes()).decode()

root = Path("/home/ROBOT_USER/miniconda3/envs/xarm/lib/python3.10/site-packages/xarm/assets/xarm")
model = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
geoms = []
for i in range(model.ngeom):
    if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[i] != 2:
        continue
    mesh = model.geom_dataid[i]
    v = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
    face = model.mesh_face[model.mesh_faceadr[mesh]:][:model.mesh_facenum[mesh]]
    cell, inverse = np.unique(np.round(v / .0025).astype(int), axis=0, return_inverse=True)
    vertices = np.zeros((len(cell), 3))
    np.add.at(vertices, inverse, v)
    vertices /= np.bincount(inverse)[:, None]
    quat = model.geom_quat[i]
    vertices = Rotation.from_quat(quat[[1,2,3,0]]).apply(vertices) + model.geom_pos[i]
    tri = inverse[face]
    tri = tri[(tri[:,0] != tri[:,1]) & (tri[:,1] != tri[:,2]) & (tri[:,0] != tri[:,2])]
    a,b,c = vertices[tri].transpose(1,0,2)
    normals = np.zeros_like(vertices)
    face_normals = np.cross(b-a,c-a)
    for col in tri.T:
        np.add.at(normals,col,face_normals)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    assert len(vertices)<65536
    material = model.geom_matid[i]
    geoms.append(dict(body=int(model.geom_bodyid[i]), material=int(material),
                      vertices=pack(np.column_stack((vertices,normals)),'<f4'), indices=pack(tri,'<u2')))
print(json.dumps(geoms,separators=(',',':')))
