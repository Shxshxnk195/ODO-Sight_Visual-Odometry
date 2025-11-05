import cv2
import numpy as np
import os
import argparse
from utils import feature_tracking
def load_ground_truth(path):
    gt = []
    with open(path, 'r') as f:
        for line in f.readlines():
            vals = [float(x) for x in line.strip().split()]
            pose = np.reshape(vals, (3, 4))
            gt.append(pose)
    return gt


def load_calib(calib_path):
    with open(calib_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith('P0:'):
            P0 = np.array([float(x) for x in line.split()[1:]]).reshape(3, 4)
            break
    K = P0[:, :3]
    return K

def load_images(sequence_path):
    image_dir = os.path.join(sequence_path, "image_0")
    images = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(".png")])
    return images

def load_poses(pose_file):
    poses = []
    with open(pose_file, 'r') as f:
        lines = f.readlines()
    for line in lines:
        T = np.fromstring(line, dtype=float, sep=' ').reshape(3, 4)
        T = np.vstack((T, [0, 0, 0, 1]))
        poses.append(T)
    return poses
def get_absolute_scale(gt_poses, frame_id):
    if frame_id == 0 or frame_id >= len(gt_poses):
        return 1.0
    last_pose = gt_poses[frame_id - 1]
    curr_pose = gt_poses[frame_id]
    scale = np.linalg.norm(curr_pose[0:3, 3] - last_pose[0:3, 3])
    return scale

def process_frame(prev_img, curr_img, K, prev_R, prev_t):
    orb = cv2.ORB_create(3000)
    kp1, des1 = orb.detectAndCompute(prev_img, None)
    kp2, des2 = orb.detectAndCompute(curr_img, None)
    if des1 is None or des2 is None:
        return prev_R, prev_t, None, None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 8:
        return prev_R, prev_t, None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(pts2, pts1, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None:
        return prev_R, prev_t, pts1, pts2

    _, R, t, mask = cv2.recoverPose(E, pts2, pts1, K)
    t = t / np.linalg.norm(t)
    return R, t, pts1, pts2

def main(args):
    seq_path = args.data
    seq_id = os.path.basename(seq_path.rstrip('/\\'))
    calib_path = os.path.join("dataset", "calib", seq_id, "calib.txt")
    pose_path = os.path.join("dataset", "poses", f"{seq_id}.txt")
    print(f"Loading calibration from: {os.path.abspath(calib_path)}")
    print(f"Loading ground truth poses from: {os.path.abspath(pose_path)}")
    K = load_calib(calib_path)
    images = load_images(seq_path)
    gt_poses = load_poses(pose_path)
    traj = np.zeros((800, 800, 3), dtype=np.uint8)
    cur_t = np.zeros((3, 1))
    cur_R = np.eye(3)

    start_frame = args.start
    end_frame = min(args.end, len(images) - 1)
    prev_img = cv2.imread(images[start_frame], cv2.IMREAD_GRAYSCALE)
    prev_t = np.zeros((3, 1))

    fps = 10.0  
    fast = cv2.FastFeatureDetector_create(threshold=25, nonmaxSuppression=True)

    for frame_id in range(start_frame + 1, end_frame):
        curr_img = cv2.imread(images[frame_id], cv2.IMREAD_GRAYSCALE)
        
        curr_img_blur = cv2.GaussianBlur(curr_img, (5, 5), 0)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        background = cv2.morphologyEx(curr_img_blur, cv2.MORPH_OPEN, kernel)
        diff_img = cv2.subtract(curr_img_blur, background)
        curr_img = cv2.normalize(diff_img, None, 0, 255, cv2.NORM_MINMAX)
        curr_img = curr_img.astype(np.uint8)

        R, t, pts1, pts2 = process_frame(prev_img, curr_img, K, cur_R, cur_t)
        scale = get_absolute_scale(gt_poses, frame_id)
        if scale > 0.1:
            cur_t += cur_R.dot(t) * scale
            cur_R = R.dot(cur_R)
        distance = np.linalg.norm(cur_t - prev_t)
        speed = distance * fps
        prev_t = cur_t.copy()
        draw_scale = 5
        offset_x, offset_z = 100, 1000
        x = int(cur_t[0][0] * draw_scale) + offset_x
        z = int(-cur_t[2][0] * draw_scale) + offset_z
        y = int(-cur_t[2][0] * draw_scale) + offset_z  


        if frame_id < len(gt_poses):
            gt_pose = gt_poses[frame_id]
            gt_x = int(gt_pose[0, 3] * draw_scale) + offset_x
            gt_z = int(-gt_pose[2, 3] * draw_scale) + offset_z

            if 'prev_gt_x' in locals():
                dx = gt_x - prev_gt_x
                dz = gt_z - prev_gt_z
                dist_px = np.sqrt(dx**2 + dz**2)
                if 0.5 < dist_px < 200:
                    num_steps = max(int(dist_px / 0.8), 1)
                    for i in range(num_steps + 1):
                        inter_x = int(prev_gt_x + (gt_x - prev_gt_x) * i / num_steps)
                        inter_z = int(prev_gt_z + (gt_z - prev_gt_z) * i / num_steps)
                        if 0 <= inter_x < traj.shape[1] and 0 <= inter_z < traj.shape[0]:
                            cv2.circle(traj, (inter_x, inter_z), 1, (255, 0, 0), -1)  # blue
            prev_gt_x, prev_gt_z = gt_x, gt_z


        cv2.rectangle(traj, (10, 20), (280, 100), (0, 0, 0), -1)
        cv2.putText(traj, f"Frame: {frame_id}/{end_frame}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(traj, f"Scale: {scale:.3f}", (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(traj, f"Speed: {speed:.2f} m/s", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        vis_img = cv2.cvtColor(curr_img, cv2.COLOR_GRAY2BGR)
        fast_kp = fast.detect(curr_img)
        for kp in fast_kp:
            x, y = map(int, kp.pt)
            cv2.circle(vis_img, (x, y), 2, (0, 255, 255), -1)
        if pts1 is not None and pts2 is not None:
            for i in range(len(pts1)):
                pt1 = tuple(map(int, pts1[i]))
                pt2 = tuple(map(int, pts2[i]))
                cv2.line(vis_img, pt1, pt2, (0, 255, 0), 1)
                cv2.circle(vis_img, pt2, 2, (0, 255, 0), -1)

        cv2.imshow('Camera (FAST + Tracks)', vis_img)
        cv2.imshow('Trajectory', traj)

        if cv2.waitKey(1) & 0xFF == 27:
            break
        #if frame_id > start_frame + 1:
            #cv2.line(traj, (prev_x, prev_z), (x, z), (0, 255, 0), 2)
        prev_x, prev_z = x, z

        prev_img = curr_img.copy()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True, help='Path to sequence folder, e.g., dataset/sequences/00')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=800)
    args = parser.parse_args()
    gt_poses = load_ground_truth('dataset/poses/00.txt')  # adjust path if needed

    main(args)
