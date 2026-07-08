import pyrealsense2 as rs
import numpy as np
import open3d as o3d

# -------------------------------
# Inicializar RealSense
# -------------------------------
pipeline = rs.pipeline()
config = rs.config()
fps = 30

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, fps)

profile = pipeline.start(config)

# Alinear profundidad con color
align = rs.align(rs.stream.color)

# Obtener parámetros intrínsecos
color_profile = profile.get_stream(rs.stream.color)
intr = color_profile.as_video_stream_profile().get_intrinsics()

intrinsic = o3d.camera.PinholeCameraIntrinsic(
    intr.width,
    intr.height,
    intr.fx,
    intr.fy,
    intr.ppx,
    intr.ppy
)




pcd = o3d.geometry.PointCloud()
first = True

print("Esperando estabilización...")
for i in range(fps*2):
    pipeline.wait_for_frames()

frames = pipeline.wait_for_frames()
frames = align.process(frames)

depth_frame = frames.get_depth_frame()
color_frame = frames.get_color_frame()

if not depth_frame or not color_frame:
    raise RuntimeError('--error--')

depth = np.asanyarray(depth_frame.get_data())
color = np.asanyarray(color_frame.get_data())

depth_o3d = o3d.geometry.Image(depth)
color_o3d = o3d.geometry.Image(color)

rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
    color_o3d,
    depth_o3d,
    depth_scale=1000.0,      # RealSense usa mm
    depth_trunc=3.0,
    convert_rgb_to_intensity=False
)

cloud = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd,
    intrinsic
)

# Eliminar puntos aislados
cloud, ind = cloud.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

# Reducir densidad
cloud = cloud.voxel_down_sample(voxel_size=0.002)

# Estimar normales
cloud.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.01,
        max_nn=30
    )
)

# Corregir orientación
cloud.transform([
    [1, 0, 0, 0],
    [0,-1, 0, 0],
    [0, 0,-1, 0],
    [0, 0, 0, 1]
])

pcd.points = cloud.points
pcd.colors = cloud.colors

o3d.visualization.draw_geometries([pcd])

       
