"""Render the viewer's L1 meshes from one fixed external camera, without a browser."""
import base64
import json
import moderngl as gl
import numpy as np
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT = 640, 480

class Camera:
    def __init__(self, mesh_path):
        self.ctx = gl.create_standalone_context(backend='egl')
        self.fbo = self.ctx.simple_framebuffer((WIDTH, HEIGHT), components=3)
        self.program = self.ctx.program(vertex_shader="""
            #version 330
            in vec3 vertex, normal;
            uniform mat4 view_projection, body;
            out vec3 n;
            void main(){ gl_Position=view_projection*body*vec4(vertex,1); n=mat3(body)*normal; }
        """, fragment_shader="""
            #version 330
            uniform vec3 color;
            in vec3 n; out vec4 rgb;
            void main(){rgb=vec4(color*(0.55+0.45*max(dot(normalize(n),normalize(vec3(.6,-.5,1))),0.0)),1);}
        """)
        eye=np.array([1.35,-.50,.85])
        focus=np.array([.08,0,.43])
        forward=focus-eye
        forward/=np.linalg.norm(forward)
        across=np.cross(forward,[0,0,1])
        across/=np.linalg.norm(across)
        view=np.eye(4)
        view[:3,:3]=[across,np.cross(across,forward),-forward]
        view[:3,3]=-view[:3,:3]@eye
        f=1/np.tan(np.deg2rad(21))
        proj=np.array([[f*HEIGHT/WIDTH,0,0,0],[0,f,0,0],[0,0,-1.004,-.02004],[0,0,-1,0]])
        self.matrix('view_projection',proj@view)
        self.meshes=[]
        def array(data,indices=None):
            vbo=self.ctx.buffer(data)
            ibo=self.ctx.buffer(indices) if indices is not None else None
            return self.ctx.vertex_array(self.program,[(vbo,'3f 3f','vertex','normal')],ibo,index_element_size=2)
        for mesh in json.loads(mesh_path.read_text()):
            self.meshes.append((mesh['body'],mesh['material'],array(base64.b64decode(mesh['vertices']),base64.b64decode(mesh['indices']))))
        grid=[]
        for a in np.arange(-1,1.01,.1):
            grid.extend([(a,-1,0,0,0,1),(a,1,0,0,0,1),(-1,a,0,0,0,1),(1,a,0,0,0,1)])
        self.grid=array(np.array(grid,dtype='f4').tobytes())

    def matrix(self,key,value):
        self.program[key].write(np.asarray(value.T,dtype='f4').tobytes())

    def render(self,bodies):
        poses=np.asarray(bodies)
        mats=np.tile(np.eye(4),(len(poses),1,1))
        mats[:,:3,:3]=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
        mats[:,:3,3]=poses[:,:3]
        self.fbo.use()
        self.ctx.enable(gl.DEPTH_TEST)
        self.fbo.clear(.91,.935,.915,1.)
        self.matrix('body',np.eye(4))
        self.program['color'].value=(.78,.82,.78)
        self.grid.render(mode=gl.LINES)
        for body,mat,mesh in self.meshes:
            self.matrix('body',mats[body])
            self.program['color'].value=(.29,.35,.36) if mat==2 else (.62,.70,.69)
            mesh.render()
        return np.frombuffer(self.fbo.read(components=3,alignment=1),dtype='u1').reshape(HEIGHT,WIDTH,3)[::-1].copy()
