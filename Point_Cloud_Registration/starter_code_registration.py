import numpy as np
from matplotlib import pyplot as plt
import pandas as pd


def load_point_cloud(path):
    # Load the point cloud data (do NOT change this function!)
    data = pd.read_csv(path, header=None)
    point_cloud = data.to_numpy()
    return point_cloud


def nearest_search(pcd_source, pcd_target):
    """
        For each point in pcd_source, find its nearest neighbor in pcd_target.
        Returns:
          corr_source: (N,3) the source points (possibly pruned if target is empty)
          corr_target: (N,3) corresponding nearest target points
          ec_dist_mean: mean Euclidean distance over correspondences
    """
    # TODO: Implement the nearest neighbour search
    # TODO: Compute the mean nearest euclidean distance between the source and target point cloud
    if pcd_source.size == 0 or pcd_target.size == 0:
        return np.empty((0, 3)), np.empty((0, 3)), 0.0

    # Try a KD-tree for speed; fall back to a Brute Force NumPy implementation if scipy isn't available.
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(pcd_target)
        dists, idxs = tree.query(pcd_source, k=1)
    except Exception:
        # Safe NumPy fallback in chunks to avoid huge memory usage
        src = pcd_source
        tgt = pcd_target
        n = src.shape[0]
        idxs = np.empty(n, dtype=np.int64)
        dists = np.empty(n, dtype=np.float64)
        chunk = 4096
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            # compute ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y
            X = src[start:end]                                  # (c,3)
            XX = np.sum(X**2, axis=1, keepdims=True)            # (c,1)
            YY = np.sum(tgt**2, axis=1)[None, :]                # (1,m)
            XY = X @ tgt.T                                      # (c,m)
            d2 = XX + YY - 2.0 * XY                             # (c,m)
            loc = np.argmin(d2, axis=1)                         # (c,)
            idxs[start:end] = loc
            dists[start:end] = np.sqrt(np.maximum(0.0, d2[np.arange(end - start), loc]))

    corr_source = pcd_source
    corr_target = pcd_target[idxs]
    ec_dist_mean = float(np.mean(dists)) if len(dists) > 0 else 0.0
    return corr_source, corr_target, ec_dist_mean


def estimate_pose(corr_source, corr_target):
    """
    Estimate rigid transform (R,t) that maps source -> target using SVD.
    Returns:
      pose: 4x4 homogeneous transform
      translation_x, translation_y, translation_z (scalars)
    """
    # TODO: Compute the 6D pose (4x4 transform matrix)
    # TODO: Get the 3D translation (3x1 vector)
    if corr_source.shape[0] == 0:
        pose = np.eye(4)
        return pose, 0.0, 0.0, 0.0

    src = corr_source
    tgt = corr_target

    # 1) subtract centroids
    mu_s = np.mean(src, axis=0)
    mu_t = np.mean(tgt, axis=0)
    X = src - mu_s
    Y = tgt - mu_t

    # 2) covariance and SVD
    H = X.T @ Y
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # 3) fix improper rotation (reflection) if det(R) < 0
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # 4) translation
    t = mu_t - R @ mu_s

    pose = np.identity(4)
    pose[:3, :3] = R
    pose[:3, 3] = t
    translation_x = float(t[0])
    translation_y = float(t[1])
    translation_z = float(t[2])
    return pose, translation_x, translation_y, translation_z


def icp(pcd_source, pcd_target, iters=30, tol=1e-6):
    """
    Run ICP for a fixed number of iterations.
    - Starts from identity
    - Each iter: NN -> estimate_pose -> update
    - Tracks mean distance and per-iter translation components
    Returns:
      pose: 4x4 transform mapping original source -> target
    Also shows the requested plots.
    """
    # TODO: Put all together, implement the ICP algorithm
    # TODO: Use your implemented functions "nearest_search" and "estimate_pose"
    # TODO: Run 30 iterations
    # TODO: Show the plot of mean euclidean distance (from function "nearest_search") for each iteration
    # TODO: Show the plot of pose translation (from function "estimate_pose") for each iteration

    # Working copy of the source (homogeneous for fast transforms)
    N = pcd_source.shape[0]
    src_h = np.hstack([pcd_source, np.ones((N, 1))])  # (N,4)
    # Cumulative transform
    T_total = np.eye(4)
    # Metrics
    mean_dists = []
    tx_list, ty_list, tz_list = [], [], []

    for k in range(iters):
        # Transform current source
        src_cur = (T_total @ src_h.T).T[:, :3]

        # Nearest neighbor correspondences
        corr_src, corr_tgt, md = nearest_search(src_cur, pcd_target)
        mean_dists.append(md)

        # Estimate incremental transform mapping src_cur -> target
        T_inc, tx, ty, tz = estimate_pose(corr_src, corr_tgt)
        tx_list.append(tx)
        ty_list.append(ty)
        tz_list.append(tz)

        # Update cumulative transform (new first)
        T_total = T_inc @ T_total

        # Simple early stop if little change
        if k > 0 and abs(mean_dists[-2] - mean_dists[-1]) < tol:
            break
    # Plot mean Euclidean distance per iteration
    plt.figure()
    plt.plot(range(1, len(mean_dists) + 1), mean_dists, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('Mean nearest Euclidean distance')
    plt.title('ICP Convergence')
    plt.grid(True)
    plt.show()

    # Plot translation components per iteration
    plt.figure()
    plt.plot(range(1, len(tx_list) + 1), tx_list, label='tx', marker='o')
    plt.plot(range(1, len(ty_list) + 1), ty_list, label='ty', marker='o')
    plt.plot(range(1, len(tz_list) + 1), tz_list, label='tz', marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('Translation (units of dataset)')
    plt.title('Per-iteration Translation from estimate_pose')
    plt.legend()
    plt.grid(True)
    plt.show()

    #pose = np.identity(4)
    pose = T_total
    return pose


def rotation_error_deg(R_est, R_gt):
    # angle of R_err = R_gt^T R_est
    R_err = R_gt.T @ R_est
    # clamp for numerical safety
    c = (np.trace(R_err) - 1.0) / 2.0
    c = np.clip(c, -1.0, 1.0)
    return np.degrees(np.arccos(c))

def translation_error_norm(t_est, t_gt):
    return float(np.linalg.norm(t_est - t_gt))

def main():
    # Dataset and ground truth poses
    #########################################################################################
    # Training and test data (3 pairs in total)
    train_file = ['bunny', 'dragon']
    test_file = ['armadillo']

    # Ground truth pose (from training data only, used for validating your implementation)
    GT_poses = []
    gt_pose = [0.8738,-0.1128,-0.4731,24.7571,
            0.1099,0.9934,-0.0339,4.5644,
            0.4738,-0.0224,0.8804,10.8654,
            0.0,0.0,0.0,1.0]
    gt_pose = np.array(gt_pose).reshape([4,4])
    GT_poses.append(gt_pose)
    gt_pose = [0.7095,-0.3180,0.6289,46.3636,
               0.3194,0.9406,0.1153,3.3165,
               -0.6282,0.1191,0.7689,-6.4642,
               0.0,0.0,0.0,1.0]
    gt_pose = np.array(gt_pose).reshape([4,4])
    GT_poses.append(gt_pose)
    #########################################################################################



    # Training (validate your algorithm)
    ##########################################################################################################
    for i in range(2):
        # Load data
        path_source = './training/' + train_file[i] + '_source.csv'
        path_target = './training/' + train_file[i] + '_target.csv'
        pcd_source = load_point_cloud(path_source)
        pcd_target = load_point_cloud(path_target)
        gt_pose_i = GT_poses[i]

        # Visualize the point clouds before the registration
        ax = plt.axes(projection='3d')
        ax.scatter3D(pcd_source[:,0], pcd_source[:,1], pcd_source[:,2], cmap='Greens')
        ax.scatter3D(pcd_target[:,0], pcd_target[:,1], pcd_target[:,2], cmap='Reds')
        plt.legend(["Source Point Cloud" , "Target Point Cloud"])
        ax.set_title('Point Clouds Before Registration')
        plt.show()



        # TODO: Use your implemented ICP algorithm to get the estimated 6D pose (from source to target point cloud)
        pose = icp(pcd_source, pcd_target)

        # Transform the point cloud
        # TODO: Replace the ground truth pose with your computed pose and transform the source point cloud
        pts = np.vstack([np.transpose(pcd_source), np.ones(len(pcd_source))])
        cloud_registered = np.matmul(pose, pts)
        cloud_registered = np.transpose(cloud_registered[0:3, :])

        # TODO: Evaluate the rotation and translation error of your estimated 6D pose with the ground truth pose
        R_est, t_est = pose[:3,:3], pose[:3,3]
        R_gt,  t_gt  = gt_pose_i[:3,:3], gt_pose_i[:3,3]
        rot_err = rotation_error_deg(R_est, R_gt)
        trans_err = translation_error_norm(t_est, t_gt)
        print(f"[{train_file[i]}] Rotation error: {rot_err:.3f} deg, Translation error: {trans_err:.3f}")

        # Visualize the point clouds after the registration
        ax = plt.axes(projection='3d')
        ax.scatter3D(cloud_registered[:,0], cloud_registered[:,1], cloud_registered[:,2], cmap='Greens')
        ax.scatter3D(pcd_target[:,0], pcd_target[:,1], pcd_target[:,2], cmap='Reds')
        plt.legend(["Transformed Source Point Cloud", "Target Point Cloud"])
        ax.set_title('Point Clouds After Registration')
        plt.show()
    ##########################################################################################################



    # Test
    ####################################################################################
    for i in range(1):
        # Load data
        path_source = './test/' + test_file[i] + '_source.csv'
        path_target = './test/' + test_file[i] + '_target.csv'
        pcd_source = load_point_cloud(path_source)
        pcd_target = load_point_cloud(path_target)

        # Visualize the point clouds before the registration
        ax = plt.axes(projection='3d')
        ax.scatter3D(pcd_source[:,0], pcd_source[:,1], pcd_source[:,2])
        ax.scatter3D(pcd_target[:,0], pcd_target[:,1], pcd_target[:,2])
        plt.legend(["Source Point Cloud" , "Target Point Cloud"])
        ax.set_title('Point Clouds Before Registration')
        plt.show()

        # TODO: Use your implemented ICP algorithm to get the estimated 6D pose (from source to target point cloud)
        pose = icp(pcd_source, pcd_target)

        # TODO: Show your outputs in the report
        # TODO: 1. Show your estimated 6D pose (4x4 transformation matrix)
        # TODO: 2. Visualize the registered point cloud and the target point cloud
        print("Test: Estimated pose (4x4):\n", pose)

        # Visualize the registered point cloud against the target
        pts = np.vstack([np.transpose(pcd_source), np.ones(len(pcd_source))])
        cloud_registered = np.matmul(pose, pts)
        cloud_registered = np.transpose(cloud_registered[0:3, :])

        ax = plt.axes(projection='3d')
        ax.scatter3D(cloud_registered[:,0], cloud_registered[:,1], cloud_registered[:,2])
        ax.scatter3D(pcd_target[:,0], pcd_target[:,1], pcd_target[:,2])
        plt.legend(["Transformed Source Point Cloud", "Target Point Cloud"])
        ax.set_title('Point Clouds After Registration (Test)')
        plt.show()

    ####################################################################################

if __name__ == '__main__':
    main()