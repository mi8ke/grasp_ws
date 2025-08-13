# grasp1_headless_save_all.py
import os
import numpy as np
import open3d as o3d

np.random.seed(42)

def se3(R, t):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t; return T

def rot_from_rpy(roll, pitch, yaw):
    Rx = np.array([[1,0,0],[0,np.cos(roll),-np.sin(roll)],[0,np.sin(roll),np.cos(roll)]])
    Ry = np.array([[ np.cos(pitch),0,np.sin(pitch)],[0,1,0],[-np.sin(pitch),0,np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    return Rz @ Ry @ Rx

def preprocess_for_fpfh(pcd, voxel):
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel*2.5, max_nn=40))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel*5.0, max_nn=150)
    )
    return pcd, fpfh

# ===== 1) CADモデル（箱） =====
model_mesh = o3d.geometry.TriangleMesh.create_box(width=0.06, height=0.04, depth=0.03)
model_mesh.compute_vertex_normals()
model_pcd = model_mesh.sample_points_poisson_disk(number_of_points=40000)
model_pcd.paint_uniform_color([0.1, 0.7, 0.1])

T_model_grasp = np.eye(4)
T_model_grasp[:3,3] = [0.03, 0.02, 0.02]

# ===== 2) シーン合成 =====
roll, pitch, yaw = np.deg2rad([10, -15, 25])
R_gt = rot_from_rpy(roll, pitch, yaw)
t_gt = np.array([0.15, -0.05, 0.60])
T_cam_model_gt = se3(R_gt, t_gt)

scene_obj = o3d.geometry.PointCloud(model_pcd)
scene_obj.transform(T_cam_model_gt)

# ★GTの物体点群（ノイズ付与前）を保存用に退避
scene_obj_gt = o3d.geometry.PointCloud(scene_obj)

# ガウスノイズ（控えめ）
noise = np.random.normal(scale=0.0012, size=np.asarray(scene_obj.points).shape)
scene_obj_noisy = o3d.geometry.PointCloud()
scene_obj_noisy.points = o3d.utility.Vector3dVector(np.asarray(scene_obj.points) + noise)
scene_obj_noisy.paint_uniform_color([0.1, 0.7, 0.1])

# 外れ点 & 床
num_outliers = 1200
outliers = np.random.uniform(low=[0.0, -0.2, 0.45], high=[0.3, 0.2, 0.8], size=(num_outliers,3))
out_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(outliers))
out_pcd.paint_uniform_color([0.8, 0.8, 0.8])

plane = o3d.geometry.TriangleMesh.create_box(width=1.0, height=1.0, depth=0.002).translate([-0.5,-0.5,0.5])
plane_pcd = plane.sample_points_poisson_disk(15000)
plane_pcd.paint_uniform_color([0.7,0.7,0.7])

# 前処理前の「元のシーン」
scene_pcd_raw = scene_obj_noisy + out_pcd + plane_pcd

# ===== ★ 保存（元の点群・途中結果） =====
os.makedirs("out", exist_ok=True)
o3d.io.write_point_cloud("out/scene_obj_gt.ply", scene_obj_gt)          # 物体のみ（ノイズなし、真値ポーズ）
o3d.io.write_point_cloud("out/scene_obj_noisy.ply", scene_obj_noisy)    # 物体のみ（ノイズあり）
o3d.io.write_point_cloud("out/scene_full_raw.ply", scene_pcd_raw)       # 平面・外れ点含む「元のシーン」

# ===== 2.5) 前処理：ダウンサンプル→平面除去→ROI→外れ値除去 =====
scene_pcd = scene_pcd_raw.voxel_down_sample(voxel_size=0.004)
o3d.io.write_point_cloud("out/scene_downsampled.ply", scene_pcd)        # ダウンサンプル直後

plane_model, inliers = scene_pcd.segment_plane(distance_threshold=0.005, ransac_n=3, num_iterations=200)
scene_no_plane = scene_pcd.select_by_index(inliers, invert=True)
o3d.io.write_point_cloud("out/scene_no_plane.ply", scene_no_plane)      # 床除去後

pts = np.asarray(scene_no_plane.points)
mask = (pts[:,2] > 0.52) & (pts[:,2] < 0.78)
scene_roi = scene_no_plane.select_by_index(np.where(mask)[0])
scene_roi, _ = scene_roi.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
o3d.io.write_point_cloud("out/scene_roi.ply", scene_roi)                # これまで通りのROI

# ===== 3) 登録（RANSAC→ロバストICP） =====
voxel = 0.006
model_ds, model_fpfh = preprocess_for_fpfh(model_pcd, voxel)
scene_ds, scene_fpfh = preprocess_for_fpfh(scene_roi, voxel)

ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
    model_ds, scene_ds, model_fpfh, scene_fpfh, mutual_filter=False,
    max_correspondence_distance=voxel*3.0,
    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
    ransac_n=4,
    checkers=[
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel*3.0)
    ],
    criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(500000, 1000)
)

loss = o3d.pipelines.registration.TukeyLoss(k=voxel*2.5)
icp = o3d.pipelines.registration.registration_icp(
    model_ds, scene_ds, max_correspondence_distance=voxel*2.0,
    init=ransac.transformation,
    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
)
T_cam_model_est = icp.transformation

# ===== 4) 評価と保存 =====
def rot_error_deg(T_est, T_gt):
    R_e = T_est[:3,:3]; R_g = T_gt[:3,:3]
    R_rel = R_e @ R_g.T
    c = (np.trace(R_rel)-1)/2
    c = np.clip(c, -1.0, 1.0)
    return np.rad2deg(np.arccos(c))

T_cam_model_gt = T_cam_model_gt  # 明示
T_cam_grasp_est = T_cam_model_est @ T_model_grasp
T_cam_grasp_gt  = T_cam_model_gt  @ T_model_grasp

pos_est = T_cam_grasp_est[:3,3]
pos_gt  = T_cam_grasp_gt[:3,3]
pos_err = np.linalg.norm(pos_est - pos_gt)
rot_err = rot_error_deg(T_cam_model_est, T_cam_model_gt)

print("=== Result (HEADLESS + ALL SAVED) ===")
print("T_cam_model_est:\n", T_cam_model_est)
print("GT pose:\n", T_cam_model_gt)
print(f"Grasp position EST (m): {pos_est}")
print(f"Grasp position  GT (m): {pos_gt}")
print(f"Position error (m): {pos_err:.4f}")
print(f"Rotation error (deg): {rot_err:.2f}")

model_aligned = o3d.geometry.PointCloud(model_pcd)
model_aligned.paint_uniform_color([0.9, 0.1, 0.1])
model_aligned.transform(T_cam_model_est)
o3d.io.write_point_cloud("out/model_aligned.ply", model_aligned)

with open("out/poses.txt", "w") as f:
    np.set_printoptions(suppress=True, precision=6)
    f.write("T_cam_model_est:\n{}\n\n".format(T_cam_model_est))
    f.write("T_cam_model_gt:\n{}\n\n".format(T_cam_model_gt))
    f.write("T_cam_grasp_est:\n{}\n\n".format(T_cam_grasp_est))
    f.write("T_cam_grasp_gt:\n{}\n".format(T_cam_grasp_gt))

print("Saved to ./out:")
print(" - scene_obj_gt.ply        # 物体のみ(ノイズなし, 真値ポーズ)")
print(" - scene_obj_noisy.ply     # 物体のみ(ノイズあり)")
print(" - scene_full_raw.ply      # 前処理前の元シーン(床/外れ点含む)")
print(" - scene_downsampled.ply   # ダウンサンプル後")
print(" - scene_no_plane.ply      # 床除去後")
print(" - scene_roi.ply           # ROI & 外れ値除去後 (推定に使用)")
print(" - model_aligned.ply       # 推定ポーズでモデルを重ねた結果")
print(" - poses.txt               # 変換行列類")
