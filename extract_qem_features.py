import os
import sys
os.environ['GLOG_minloglevel'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TFLITE_LOG_SEVERITY'] = '3'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '1'

import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
import argparse
from multiprocessing import Pool, cpu_count
from collections import defaultdict

def silence_this_process():
    sys.stderr.flush()
    f = open(os.devnull, 'w')
    os.dup2(f.fileno(), 2)

class QEMExtractor:
    def __init__(self, target_size, motion_mode, blur_kernel, blur_sigma):
        self.target_size = target_size
        self.motion_mode = motion_mode
        self.blur_kernel = blur_kernel
        self.blur_sigma = blur_sigma
        
        # Mediapipe initialize

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        # MediaPipe key index
        self.LANDMARK_GROUPS = {
            'lips': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 61],
            'left_eye': [33, 7, 163, 144, 145, 153, 154, 155, 133, 33],
            'right_eye': [362, 382, 381, 380, 374, 373, 390, 249, 263, 362],
            'eyebrows': [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
        }

    def _get_motion(self, curr_gray, prev_gray):
        if self.motion_mode == 'diff':
            diff = cv2.absdiff(curr_gray, prev_gray)
            motion = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        elif self.motion_mode == 'flow':
            flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            motion = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return motion.astype(np.uint8)

    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return None
        rois, priors, motions = [], [], []
        prev_gray = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # resize to 224*224 size
            frame_224 = cv2.resize(frame, (224, 224))
            frame_rgb = cv2.cvtColor(frame_224, cv2.COLOR_BGR2RGB)
            gray_224 = cv2.cvtColor(frame_224, cv2.COLOR_BGR2GRAY)
            h, w = 224, 224

            roi_map = np.zeros((h, w), dtype=np.uint8)
            prior_map = np.zeros((h, w), dtype=np.float32)
            
            # Facial Features
            results = self.face_mesh.process(frame_rgb)
                
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                
                # ROI 
                for group in self.LANDMARK_GROUPS.values():
                    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in group], np.int32)
                    cv2.fillPoly(roi_map, [pts], 255)
                
                # prior 
                for lm in landmarks:
                    lx, ly = int(lm.x * w), int(lm.y * h)
                    if 0 <= lx < w and 0 <= ly < h:
                        prior_map[ly, lx] = 1.0
                        
                prior_map = cv2.GaussianBlur(prior_map, (self.blur_kernel, self.blur_kernel), self.blur_sigma)
                prior_map = cv2.normalize(prior_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            else:
                prior_map = prior_map.astype(np.uint8)

            # motion features
            if prev_gray is not None:
                motion_map = self._get_motion(gray_224, prev_gray)
            else:
                motion_map = np.zeros((h, w), dtype=np.uint8)
            
            prev_gray = gray_224.copy()

            # downsample to target resolution
            rois.append(cv2.resize(roi_map, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST))
            priors.append(cv2.resize(prior_map, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR))
            motions.append(cv2.resize(motion_map, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR))

        cap.release()
        if not rois: return None
        return np.stack(rois), np.stack(priors), np.stack(motions)

def worker(task):
    silence_this_process()
    os.environ['GLOG_minloglevel'] = '3'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    # os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
    vid_id, video_list, output_dir, motion_mode, target_size, blur_kernel, blur_sigma = task

    extractor = QEMExtractor(target_size=target_size, 
                            motion_mode=motion_mode,
                            blur_kernel=blur_kernel,
                            blur_sigma=blur_sigma)
    save_dict = {}
    
    for v_path in video_list:
        parts = v_path.split('/')
        rel_key = f"{parts[-2]}/{os.path.splitext(parts[-1])[0]}"
        
        features = extractor.process_video(v_path)
        if features:
            roi, prior, motion = features
            save_dict[f"{rel_key}_roi"] = roi.astype(np.bool_) # bool for ROI
            save_dict[f"{rel_key}_prior"] = prior # uint8
            save_dict[f"{rel_key}_motion"] = motion # uint8
            
    if save_dict:
        out_path = os.path.join(output_dir, f"{vid_id}.npz")
        np.savez_compressed(out_path, **save_dict)
    return vid_id

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='./saved/data/voxceleb2/info_clean.csv', help='Path to info_clean.csv')
    parser.add_argument('--output', type=str, default='/home/jy4a59/jy/ssd_nvme_1.6tb/dataset/VoxCeleb2/saliency_map', help='Output directory')
    parser.add_argument('--motion', type=str, default='diff', choices=['diff', 'flow'])

    parser.add_argument('--target_size', type=int, default=28, choices=[28, 56, 112, 224], help='Resolution of the output saliency maps')
    parser.add_argument('--blur_kernel', type=int, default=5, help='Gaussian blur kernel size')
    parser.add_argument('--blur_sigma', type=float, default=2.0, help='Gaussian blur sigma for facial prior')
    
    parser.add_argument('--num_workers', type=int, default=cpu_count())
    args = parser.parse_args()
    
    if args.blur_kernel % 2 == 0:
        raise ValueError("blur kernel must be an odd integer")

    os.makedirs(args.output, exist_ok=True)

    print("Grouping videos by ID...")
    id_groups = defaultdict(list)
    with open(args.csv, 'r') as f:
        for line in f:
            v_path = line.strip().split(' ')[0]
            if not os.path.exists(v_path): continue
            vid_id = v_path.split('/')[-3] 
            id_groups[vid_id].append(v_path)

    # skip exist npz id
    # tasks = [(vid, vlist, args.output, args.motion, args.target_size, args.blur_kernel, args.blur_sigma) 
    #          for vid, vlist in id_groups.items()]
    tasks = []
    skipped_count = 0
    for vid, vlist in id_groups.items():
        if os.path.exists(os.path.join(args.output, f"{vid}.npz")):
            skipped_count += 1
            continue
        tasks.append((vid, vlist, args.output, args.motion, args.target_size, args.blur_kernel, args.blur_sigma) )
        
    if skipped_count > 0:
        print(f"Skipped {skipped_count} already processed IDs. Resuming from remaining {len(tasks)} tasks.")
    print(f"Processing {len(tasks)} IDs using {args.num_workers} workers...")
    print(f"Configuration: Target Size={args.target_size}, Blur Kernel={args.blur_kernel}, Sigma={args.blur_sigma}")
    
    with Pool(args.num_workers, maxtasksperchild=10) as p:
        for _ in tqdm(p.imap_unordered(worker, tasks), total=len(tasks)):
            pass

if __name__ == "__main__":
    main()