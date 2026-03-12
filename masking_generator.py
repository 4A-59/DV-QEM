import numpy as np


def enforce_mask_count(mask, target_num_masks):
    """
    Adjust a binary mask so that it contains exactly `target_num_masks` ones.
    This prevents shape mismatches during batch concatenation in dual-pipeline training.
    
    Args:
        mask: 1D numpy array of 0s and 1s
        target_num_masks: exact number of 1s required
    Returns:
        mask with exactly target_num_masks ones
    """
    mask = mask.copy().astype(np.float64)
    curr = int(mask.sum())
    diff = target_num_masks - curr
    if diff > 0:
        zero_indices = np.where(mask == 0)[0]
        if len(zero_indices) >= diff:
            flip = np.random.choice(zero_indices, size=diff, replace=False)
            mask[flip] = 1
    elif diff < 0:
        one_indices = np.where(mask == 1)[0]
        if len(one_indices) >= abs(diff):
            flip = np.random.choice(one_indices, size=abs(diff), replace=False)
            mask[flip] = 0
    return mask


class RandomMaskingGenerator:
    """Simple random masking (non-tube) with exact mask count enforcement."""
    def __init__(self, input_size, mask_ratio):
        self.frames, self.height, self.width = input_size
        self.total_patches = self.frames * self.height * self.width
        self.num_masks = int(mask_ratio * self.total_patches)
    
    def __repr__(self):
        return "RandomMask: total patches {}, mask patches {}".format(
            self.total_patches, self.num_masks)
    
    def __call__(self, saliency=None):
        mask = np.hstack([
            np.zeros(self.total_patches - self.num_masks),
            np.ones(self.num_masks),
        ])
        np.random.shuffle(mask)
        return mask


class RandomMaskingGenerator2D:
    def __init__(self, input_size, mask_ratio):
        self.height, self.width = input_size
        self.num_patches =  self.height * self.width
        self.num_masks = int(mask_ratio * self.num_patches)

    def __repr__(self):
        repr_str = "Mask: total patches {}, mask patches {}".format(
            self.num_patches, self.num_masks
        )
        return repr_str

    def __call__(self):
        mask = np.hstack([
            np.zeros(self.num_patches - self.num_masks), # 0: for unmasked
            np.ones(self.num_masks), # 1: for masked
        ])
        np.random.shuffle(mask) # in-place
        return mask


class TubeMaskingGenerator:
    def __init__(self, input_size, mask_ratio):
        self.frames, self.height, self.width = input_size
        self.num_patches_per_frame =  self.height * self.width
        self.total_patches = self.frames * self.num_patches_per_frame 
        self.num_masks_per_frame = int(mask_ratio * self.num_patches_per_frame)
        self.total_masks = self.frames * self.num_masks_per_frame

    def __repr__(self):
        repr_str = "Maks: total patches {}, mask patches {}".format(
            self.total_patches, self.total_masks
        )
        return repr_str

    def __call__(self):
        mask_per_frame = np.hstack([
            np.zeros(self.num_patches_per_frame - self.num_masks_per_frame),
            np.ones(self.num_masks_per_frame),
        ])
        np.random.shuffle(mask_per_frame)
        mask = np.tile(mask_per_frame, (self.frames,1)).flatten()
        return mask


class TubeWindowMaskingGenerator:
    def __init__(self, input_size, mask_ratio, win_size, apply_symmetry=None):
        self.frames, self.height, self.width = input_size
        self.num_patches_per_frame =  self.height * self.width
        self.total_patches = self.frames * self.num_patches_per_frame
        self.num_masks_per_frame = int(mask_ratio * self.num_patches_per_frame)
        self.total_masks = self.frames * self.num_masks_per_frame

        assert self.width == win_size[1] and win_size[1] % 2 == 0, "Error: window width must be equal to input width and be even if apply windown attn and face symmetrical masking."

        assert self.height % win_size[0] == 0 and self.width % win_size[1] == 0
        self.spatial_part_size = (self.height // win_size[0], self.width // win_size[1])
        self.num_wins_per_frame = self.spatial_part_size[0] * self.spatial_part_size[1]
        self.num_patches_per_win = win_size[0] * win_size[1]
        self.num_masks_per_win = int(mask_ratio * self.num_patches_per_win)
        self.num_unmasks_per_win = self.num_patches_per_win - self.num_masks_per_win
        self.apply_symmetry = apply_symmetry
        if apply_symmetry is not None:
            assert apply_symmetry in ['global', 'local']
            assert mask_ratio > 0.5
            self.win_width_half = (win_size[1] // 2)
            self.num_patches_per_win_half = win_size[0] * self.win_width_half
            self.win_size_half = (win_size[0], self.win_width_half)

    def __repr__(self):
        repr_str = "Maks: total patches {}, mask patches {}".format(
            self.total_patches, self.total_masks
        )
        return repr_str

    def __call__(self):
        mask_per_frame = []
        if self.apply_symmetry is None:
            for i in range(self.num_wins_per_frame):
                mask_per_win = [0] * (self.num_patches_per_win - self.num_masks_per_win) + [1] * self.num_masks_per_win
                np.random.shuffle(mask_per_win)
                mask_per_frame.extend(mask_per_win)
        elif self.apply_symmetry == 'global':
            left = np.random.rand() < 0.5
            mask_per_frame = []
            for i in range(self.num_wins_per_frame):
                mask_per_win_half = [0] * self.num_unmasks_per_win + [1] * (self.num_patches_per_win_half - self.num_unmasks_per_win)
                np.random.shuffle(mask_per_win_half)
                mask_per_win = []
                for i in range(self.win_size_half[0]):
                    if left:
                        mask_per_win.extend([mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]] + [1] * self.win_size_half[1]])
                    else:
                        mask_per_win.extend([[1] * self.win_size_half[1] + mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]]])
                # if left:
                #     # mask_per_win = np.hstack([np.array(mask_per_win_half).reshape(self.win_size_half), np.ones(self.win_size_half)])
                #     mask_per_win = [mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]] + [1] * self.win_size_half[1] for i in self.win_size_half[0]]
                # else:
                #     # mask_per_win = np.hstack([np.ones(self.win_size_half), np.array(mask_per_win_half).reshape(self.win_size_half)])
                #     mask_per_win = [[1] * self.win_size_half[1] + mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]] for i in self.win_size_half[0]]
                # mask_per_frame.append(mask_per_win.flatten())
                mask_per_frame.extend(mask_per_win)
            # mask_per_frame = np.hstack(mask_per_frame)
        else: # local
            mask_per_frame = []
            for i in range(self.num_wins_per_frame):
                mask_per_win_half = [0] * self.num_unmasks_per_win + [1] * (self.num_patches_per_win_half - self.num_unmasks_per_win)
                np.random.shuffle(mask_per_win_half)
                left = np.random.rand() < 0.5
                mask_per_win = []
                for i in range(self.win_size_half[0]):
                    if left:
                        mask_per_win.extend([mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]] + [1] * self.win_size_half[1]])
                    else:
                        mask_per_win.extend([[1] * self.win_size_half[1] + mask_per_win_half[i*self.win_size_half[1]:(i+1)*self.win_size_half[1]]])
                mask_per_frame.extend(mask_per_win)
        mask = np.tile(mask_per_frame, (self.frames,1)).flatten()
        return mask
    
class QuotaDrivenExpressionAwareMaskingGenerator:
    def __init__(self, input_size, mask_ratio, rho=0.5, tau=0.1, alpha=1.0, beta=1.0, gamma=1.0):
        self.frames, self.height, self.width = input_size # (16, 14, 14)
        self.num_patches_per_frame = self.height * self.width
        self.total_patches = self.frames * self.num_patches_per_frame
        
        self.num_masks_per_frame = int(mask_ratio * self.num_patches_per_frame)
        
        self.num_masks = int(mask_ratio * self.total_patches)
        self.num_visible = self.total_patches - self.num_masks
        
        self.rho = rho
        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.mask_ratio = mask_ratio
        
    # def _get_tube_mask(self):
    #     mask_per_frame = np.hstack([
    #             np.zeros(self.num_patches_per_frame - self.num_masks_per_frame),
    #             np.ones(self.num_masks_per_frame),
    #         ])
    #     np.random.shuffle(mask_per_frame)
    #     mask = np.tile(mask_per_frame, (self.frames,1)).flatten()
    #     return mask
    
    def _get_random_mask(self):
        mask = np.hstack([
                np.zeros(self.num_visible),
                np.ones(self.num_masks),
            ])
        np.random.shuffle(mask)
        return mask
    
    def _get_tube_mask(self):
        mask_per_frame = np.hstack([
            np.zeros(self.num_patches_per_frame - self.num_masks_per_frame),
            np.ones(self.num_masks_per_frame),
        ])
        np.random.shuffle(mask_per_frame)
        mask = np.tile(mask_per_frame, (self.frames, 1)).flatten()

        curr_masks = int(mask.sum())
        diff = self.num_masks - curr_masks
        
        if diff > 0:
            zero_indices = np.where(mask == 0)[0]
            flip_indices = np.random.choice(zero_indices, size=diff, replace=False)
            mask[flip_indices] = 1
            
        elif diff < 0:
            one_indices = np.where(mask == 1)[0]
            flip_indices = np.random.choice(one_indices, size=abs(diff), replace=False)
            mask[flip_indices] = 0
            
        return mask

    def __call__(self, saliency):
        """
        saliency: dict containing 'roi', 'prior', 'motion', each (T, 14, 14)
        """
        if saliency is None:
            return self._get_tube_mask()
        roi = saliency['roi'].astype(np.float32) # bool to float 0/1
        prior = saliency['prior'].astype(np.float32) / 255.0
        motion = saliency['motion'].astype(np.float32) / 255.0
        
        T, H, W = roi.shape
        T_actual, H, W = roi.shape 
        if T_actual > self.frames:
            stride = T_actual // self.frames
            roi = roi.reshape(self.frames, stride, H, W).mean(axis=1)
            prior = prior.reshape(self.frames, stride, H, W).mean(axis=1)
            motion = motion.reshape(self.frames, stride, H, W).mean(axis=1)
        T = self.frames

        # Frame-level Saliency s_t = sum((0.5*motion + 0.5*prior) * roi) / (sum(roi) + eps)
        energy = 0.5 * motion + 0.5 * prior
        s_t = (energy * roi).sum(axis=(1, 2)) / (roi.sum(axis=(1, 2)) + 1e-6)

        # Quota Allocation with Temperature Softmax
        exp_s = np.exp((s_t - np.max(s_t)) / self.tau)
        p_saliency = exp_s / np.sum(exp_s)
        p_t = (1 - self.rho) * (1.0 / T) + self.rho * p_saliency
        
        # Largest Remainder Method assure fixed num_visible
        k_float = p_t * self.num_visible
        k_t = np.floor(k_float).astype(int)
        remainder = self.num_visible - k_t.sum()
        if remainder > 0:
            indices = np.argsort(k_float - k_t)[::-1]
            k_t[indices[:remainder]] += 1

        # Inter frame Top-Kt selection xi = alpha*ROI + beta*Motion + gamma*Prior + eps*rand
        xi = (self.alpha * roi + self.beta * motion + self.gamma * prior + 
              np.random.randn(T, H, W) * 1e-4)
        
        mask = np.ones((T, H, W), dtype=np.float32)
        for t in range(T):
            if k_t[t] > 0:
                vals = xi[t].flatten()
                num_patches = H * W
                num_to_unmask = min(k_t[t], num_patches)
                
                idx = np.argpartition(vals, -num_to_unmask)[-num_to_unmask:]
                mask_t = mask[t].flatten()
                mask_t[idx] = 0
                mask[t] = mask_t.reshape(H, W)
        
        return mask.flatten()
    
    def __repr__(self):
        repr_str = "Maks: total patches {}, mask patches {}".format(
            self.total_patches, self.num_masks
        )
        return repr_str