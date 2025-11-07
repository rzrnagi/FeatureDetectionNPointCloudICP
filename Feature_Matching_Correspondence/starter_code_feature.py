import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt
import csv
import os

class FrameCalib:
    """Frame Calibration

    Fields:
        p0-p3: (3, 4) Camera P matrices. Contains extrinsic and intrinsic parameters.
        r0_rect: (3, 3) Rectification matrix
        velo_to_cam: (3, 4) Transformation matrix from velodyne to cam coordinate
            Point_Camera = P_cam * R0_rect * Tr_velo_to_cam * Point_Velodyne
        """

    def __init__(self):
        self.p0 = []
        self.p1 = []
        self.p2 = []
        self.p3 = []
        self.r0_rect = []
        self.velo_to_cam = []


def read_frame_calib(calib_file_path):
    """Reads the calibration file for a sample

    Args:
        calib_file_path: calibration file path

    Returns:
        frame_calib: FrameCalib frame calibration
    """

    data_file = open(calib_file_path, 'r')
    data_reader = csv.reader(data_file, delimiter=' ')
    data = []

    for row in data_reader:
        data.append(row)

    data_file.close()

    p_all = []

    for i in range(4):
        p = data[i]
        p = p[1:]
        p = [float(p[i]) for i in range(len(p))]
        p = np.reshape(p, (3, 4))
        p_all.append(p)

    frame_calib = FrameCalib()
    frame_calib.p0 = p_all[0]
    frame_calib.p1 = p_all[1]
    frame_calib.p2 = p_all[2]
    frame_calib.p3 = p_all[3]

    # Read in rectification matrix
    tr_rect = data[4]
    tr_rect = tr_rect[1:]
    tr_rect = [float(tr_rect[i]) for i in range(len(tr_rect))]
    frame_calib.r0_rect = np.reshape(tr_rect, (3, 3))

    # Read in velodyne to cam matrix
    tr_v2c = data[5]
    tr_v2c = tr_v2c[1:]
    tr_v2c = [float(tr_v2c[i]) for i in range(len(tr_v2c))]
    frame_calib.velo_to_cam = np.reshape(tr_v2c, (3, 4))

    return frame_calib


class StereoCalib:
    """Stereo Calibration

    Fields:
        baseline: distance between the two camera centers
        f: focal length
        k: (3, 3) intrinsic calibration matrix
        p: (3, 4) camera projection matrix
        center_u: camera origin u coordinate
        center_v: camera origin v coordinate
        """

    def __init__(self):
        self.baseline = 0.0
        self.f = 0.0
        self.k = []
        self.center_u = 0.0
        self.center_v = 0.0


def krt_from_p(p, fsign=1):
    """Factorize the projection matrix P as P=K*[R;t]
    and enforce the sign of the focal length to be fsign.


    Keyword Arguments:
    ------------------
    p : 3x4 list
        Camera Matrix.

    fsign : int
            Sign of the focal length.


    Returns:
    --------
    k : 3x3 list
        Intrinsic calibration matrix.

    r : 3x3 list
        Extrinsic rotation matrix.

    t : 1x3 list
        Extrinsic translation.
    """
    s = p[0:3, 3]
    q = np.linalg.inv(p[0:3, 0:3])
    u, b = np.linalg.qr(q)
    sgn = np.sign(b[2, 2])
    b = b * sgn
    s = s * sgn

    # If the focal length has wrong sign, change it
    # and change rotation matrix accordingly.
    if fsign * b[0, 0] < 0:
        e = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
        b = np.matmul(e, b)
        u = np.matmul(u, e)

    if fsign * b[2, 2] < 0:
        e = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
        b = np.matmul(e, b)
        u = np.matmul(u, e)

    # If u is not a rotation matrix, fix it by flipping the sign.
    if np.linalg.det(u) < 0:
        u = -u
        s = -s

    r = np.matrix.transpose(u)
    t = np.matmul(b, s)
    k = np.linalg.inv(b)
    k = k / k[2, 2]

    # Sanity checks to ensure factorization is correct
    if np.linalg.det(r) < 0:
        print('Warning: R is not a rotation matrix.')

    if k[2, 2] < 0:
        print('Warning: K has a wrong sign.')

    return k, r, t


def get_stereo_calibration(left_cam_mat, right_cam_mat):
    """Extract parameters required to transform disparity image to 3D point
    cloud.

    Keyword Arguments:
    ------------------
    left_cam_mat : 3x4 list
                   Left Camera Matrix.

    right_cam_mat : 3x4 list
                   Right Camera Matrix.


    Returns:
    --------
    stereo_calibration_info : Instance of StereoCalibrationData class
                              Placeholder for stereo calibration parameters.
    """

    stereo_calib = StereoCalib()
    k_left, r_left, t_left = krt_from_p(left_cam_mat)
    _, _, t_right = krt_from_p(right_cam_mat)

    stereo_calib.baseline = abs(t_left[0] - t_right[0])
    stereo_calib.f = k_left[0, 0]
    stereo_calib.k = k_left
    stereo_calib.center_u = k_left[0, 2]
    stereo_calib.center_v = k_left[1, 2]

    return stereo_calib

#get sample stereo calib
def load_stereo_calib_for_sample(calib_dir, sample_name):
    calib_path = os.path.join(calib_dir, f"{sample_name}.txt")
    fc = read_frame_calib(calib_path)
    # Left (P2), Right (P3)
    sc = get_stereo_calibration(fc.p2, fc.p3)
    return fc, sc

#function to draw keypoints and output the image
def draw_keypoints(image_gray, kps, out_path):
    vis = cv.drawKeypoints(image_gray, kps, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv.imwrite(out_path, vis)

#function to detect keypoints and output keypoints, descriptors and type of norm
def detect_describe(img, method="ORB", n_kp=1000):
    if method.upper() == "ORB":
        det = cv.ORB_create(nfeatures=n_kp, edgeThreshold=31, patchSize=31)
        kps, des = det.detectAndCompute(img, None)
        # ORB returns up to nfeatures; enforce exactly n_kp by taking strongest responses
        if len(kps) > n_kp:
            idx = np.argsort([-kp.response for kp in kps])[:n_kp]
            kps = [kps[i] for i in idx]
            des = des[idx]
        return kps, des, "NORM_HAMMING"
    elif method.upper() == "SIFT":
        det = cv.SIFT_create(nfeatures=n_kp)
        kps, des = det.detectAndCompute(img, None)
        if len(kps) > n_kp:
            idx = np.argsort([-kp.response for kp in kps])[:n_kp]
            kps = [kps[i] for i in idx]
            des = des[idx]
        return kps, des, "L2"
    elif method.upper() == "AKAZE":
        det = cv.AKAZE_create()
        kps, des = det.detectAndCompute(img, None)
        # AKAZE yields binary descriptors
        if len(kps) > n_kp:
            idx = np.argsort([-kp.response for kp in kps])[:n_kp]
            kps = [kps[i] for i in idx]
            des = des[idx]
        return kps, des, "NORM_HAMMING"
    else:
        raise ValueError("Unsupported method")

#match features
def match_keypoints(desL, desR, norm_kind, ratio=0.75):
    if norm_kind == "L2":
        index_params = dict(algorithm=1, trees=5)  # FLANN KDTree
        search_params = dict(checks=64)
        flann = cv.FlannBasedMatcher(index_params, search_params)
        knn = flann.knnMatch(desL, desR, k=2)
    else:
        bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(desL, desR, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good

#epipolar rectifer
def epipolar_rectified_filter(kpL, kpR, matches, vert_tol=1.5):
    refined = []
    for m in matches:
        (uL, vL) = kpL[m.queryIdx].pt
        (uR, vR) = kpR[m.trainIdx].pt
        if abs(vL - vR) <= vert_tol:
            refined.append(m)
    return refined

#get estimated depth from left and right matches
def disparity_depth_from_matches(kpL, kpR, matches, f, B, max_depth=80.0, min_disp=0.5, max_disp=512.0):
    us, vs, disps, depths = [], [], [], []
    for m in matches:
        uL, vL = kpL[m.queryIdx].pt
        uR, vR = kpR[m.trainIdx].pt
        disp = (uL - uR)
        if disp >= min_disp and disp <= max_disp:
            Z = (f * B) / disp
            if 0.0 < Z <= max_depth:
                us.append(uL); vs.append(vL); disps.append(disp); depths.append(Z)
    return us, vs, disps, depths

def ransac_inliers(kpL, kpR, matches, r_thresh=1.0, conf=0.999, max_iters=5000):
    ptsL = np.float32([kpL[m.queryIdx].pt for m in matches])
    ptsR = np.float32([kpR[m.trainIdx].pt for m in matches])
    F, mask = cv.findFundamentalMat(ptsL, ptsR, method=cv.FM_RANSAC,
                                    ransacReprojThreshold=r_thresh,
                                    confidence=conf, maxIters=max_iters)
    if F is None or mask is None:
        return [], None
    inlier_mask = mask.ravel().astype(bool)
    inliers = [m for m, keep in zip(matches, inlier_mask) if keep]
    return inliers, F

#function evaluate RMSE of calculated depth map and GT
def rmse_depth(pred, gt):
    pred = np.asarray(pred, dtype=np.float32)
    gt   = np.asarray(gt,   dtype=np.float32)
    if pred.size == 0 or gt.size == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred - gt) ** 2)))

#get the according gt depth
def sample_gt_at_points(depth_gt, u_list, v_list, gt_scale=1.0):
    """
    depth_gt: HxW depth image (0 = invalid). Units can be scaled by gt_scale.
    Returns lists (gt_depths, pred_mask) for valid pixels aligned to input points.
    """
    H, W = depth_gt.shape[:2]
    gt_vals = []
    idxs = []
    for i, (u, v) in enumerate(zip(u_list, v_list)):
        ui, vi = int(round(u)), int(round(v))
        if 0 <= vi < H and 0 <= ui < W:
            z = float(depth_gt[vi, ui])
            if z > 0:
                gt_vals.append(z * gt_scale)
                idxs.append(i)
    return gt_vals, idxs

def load_depth_gt(gt_dir, sample_name, loader="auto", gt_scale=1.0):
    """
    Reads ground-truth depth. Adjust loader/scale to your dataset:
    - If PNG stores depth in meters:  loader='auto', gt_scale=1.0
    - If PNG stores millimeters:     gt_scale=1e-3
    """
    path = os.path.join(gt_dir, sample_name + ".png")
    if not os.path.exists(path):
        return None
    if loader == "auto":
        depth = cv.imread(path, cv.IMREAD_UNCHANGED)
    else:
        depth = cv.imread(path, cv.IMREAD_ANYDEPTH)
    if depth is None:
        return None
    # No scaling here; applied when sampling via gt_scale.
    return depth

## Input
left_image_dir = os.path.abspath('./training/left')
right_image_dir = os.path.abspath('./training/right')
test_left_dir = os.path.abspath('./test/left')
test_right_dir = os.path.abspath('./test/right')
calib_dir = os.path.abspath('./training/calib')
test_calib_dir = os.path.abspath('./test/calib')
sample_list = ['000001', '000002', '000003', '000004','000005', '000006', '000007', '000008', '000009', '000010']
test_list     = ['000011','000012','000013','000014','000015']
gt_dir = os.path.abspath('./training/gt_depth_map')
GT_SCALE = 1.0

## Output
output_file = open("P3_result.txt", "a")
output_file.truncate(0)
out1_dir = os.path.abspath('./out1')
out2_dir = os.path.abspath('./out2')
out3_dir = os.path.abspath('./out3')

# Detector types
detector_choices = ['ORB', 'SIFT', 'AKAZE']

detector_choice = detector_choices[2]
n_keypoints = 1000

## Main
rme_sum = [0, 0]
for sample_name in sample_list:
    left_image_path = left_image_dir +'/' + sample_name + '.png'
    right_image_path = right_image_dir +'/' + sample_name + '.png'

    img_left = cv.imread(left_image_path, 0)
    img_right = cv.imread(right_image_path, 0)

    # TODO: Initialize a feature detector
    kp_left, des_left, norm_kind = detect_describe(img_left, detector_choice, n_kp=n_keypoints)
    kp_right, des_right, _ = detect_describe(img_right, detector_choice, n_kp=n_keypoints)

    # TODO: Perform feature matching
    matched_pts = match_keypoints(des_left, des_right, norm_kind, ratio=0.75)

    # TODO: Perform outlier rejection
    rectified_matches = epipolar_rectified_filter(kp_left, kp_right, matched_pts, vert_tol=1.5)
    inliers, F = ransac_inliers(kp_left, kp_right, matched_pts, r_thresh=2, conf=0.999, max_iters=5000)
    rec_inliers, _ = ransac_inliers(kp_left, kp_right, rectified_matches, r_thresh=2, conf=0.999, max_iters=5000)
    # Read calibration
    frame_calib = None
    stereo_calib = None
    _, sc = load_stereo_calib_for_sample(calib_dir, sample_name)
    f, B = sc.f, sc.baseline

    # Find disparity and depth
    # pixel_u_list = [] # x pixel on left image
    # pixel_v_list = [] # y pixel on left image
    # disparity_list = []
    # depth_list = []
    # for i, match in enumerate(matches):
    #   	pass
    u_list_rec, v_list_rec, disp_list_rec, depth_list_rec = disparity_depth_from_matches(kp_left, kp_right, rectified_matches, f, B,
                                                                         max_depth=80.0)
    u_list_ransac, v_list_ransac, disp_list_ransac, depth_list_ransac = disparity_depth_from_matches(kp_left, kp_right, inliers, f, B,
                                                                         max_depth=80.0)
    depth_gt = load_depth_gt(gt_dir, sample_name, gt_scale=GT_SCALE)
    gt_vals_rec, idxs_rec = sample_gt_at_points(depth_gt, u_list_rec, v_list_rec, gt_scale=GT_SCALE)
    pred_vals_rec = [depth_list_rec[i] for i in idxs_rec]
    rmse_rec = rmse_depth(pred_vals_rec, gt_vals_rec)

    gt_vals_ran, idxs_ran = sample_gt_at_points(depth_gt, u_list_ransac, v_list_ransac, gt_scale=GT_SCALE)
    pred_vals_ran = [depth_list_ransac[i] for i in idxs_ran]
    rmse_ran = rmse_depth(pred_vals_ran, gt_vals_ran)
    rme_sum[0] += rmse_rec
    rme_sum[1] += rmse_ran
    print("matched pairs#: ", len(matched_pts), "rectified matches#: ", len(rectified_matches), "ransac matches#: ", len(inliers))
    print('RMSE epipolar: ', rmse_rec, " RMSE ransac: ", rmse_ran)
print(rme_sum)
    # Draw matches
    # img = cv.drawMatches(img_left, kp_left, img_right, kp_right, matches, None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    # plt.imshow(img)
    # plt.show()



# 1.1 draw 1k key points on left images in train and test set

for sample_name in test_list:
    left_image_path = test_left_dir + '/' + sample_name + '.png'
    right_image_path = test_right_dir + '/' + sample_name + '.png'
    img_left = cv.imread(left_image_path, cv.IMREAD_GRAYSCALE)
    img_right = cv.imread(right_image_path, cv.IMREAD_GRAYSCALE)
    kp_left, des_left, norm_kind = detect_describe(img_left, detector_choice, n_kp=n_keypoints)
    kp_right, des_right, _ = detect_describe(img_right, detector_choice, n_kp=n_keypoints)
    out_path = os.path.join(out1_dir, f"{sample_name}_left_{detector_choice}_1000kp.png")
    draw_keypoints(img_left, kp_left, out_path)

    # 1.2 match keypoints, do epipolar filtering, output img and calculate depth
    matched_pts = match_keypoints(des_left, des_right, norm_kind, ratio=0.75)
    rectified_matches = epipolar_rectified_filter(kp_left, kp_right, matched_pts, vert_tol=1.5)
    _, sc = load_stereo_calib_for_sample(test_calib_dir, sample_name)
    f, B = sc.f, sc.baseline
    u_list_rec, v_list_rec, disp_list_rec, depth_list_rec = disparity_depth_from_matches(kp_left, kp_right, rectified_matches, f, B,
                                                                         max_depth=80.0)
    # write result
    img_matches_rec = cv.drawMatches(img_left, kp_left, img_right, kp_right, rectified_matches, None,
                                 flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv.imwrite(os.path.join(out2_dir, f"{sample_name}_matches_rectified.png"), img_matches_rec)

    # 1.3 outlier rejection
    inliers, _ = ransac_inliers(kp_left, kp_right, matched_pts, r_thresh=2.0, conf=0.999, max_iters=5000)
    img_matches_ran = cv.drawMatches(img_left, kp_left, img_right, kp_right, inliers, None,
                                 flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv.imwrite(os.path.join(out3_dir, f"{sample_name}_matches_ransac.png"), img_matches_ran)
    print("matched pairs#: ", len(matched_pts), "rectified matches#: ", len(rectified_matches), "ransac matches#: ", len(inliers))



    pixel_u_list, pixel_v_list, disparity_list, depth_list = disparity_depth_from_matches(kp_left, kp_right,
                                                                                                     inliers, f, B,
                                                                                                     max_depth=80.0)
    # Output
    for u, v, disp, depth in zip(pixel_u_list, pixel_v_list, disparity_list, depth_list):
        line = "{} {:.2f} {:.2f} {:.2f} {:.2f}".format(sample_name, u, v, disp, depth)
        output_file.write(line + '\n')

output_file.close()
