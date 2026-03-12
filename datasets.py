import os
import atexit
import signal
from torchvision import transforms
from transforms import *
from masking_generator import (
    TubeMaskingGenerator, TubeWindowMaskingGenerator, 
    QuotaDrivenExpressionAwareMaskingGenerator, RandomMaskingGenerator,
    enforce_mask_count
)
from kinetics import VideoClsDataset, VideoMAE, VideoClsDatasetFrame, SharedIndexManager
from ssv2 import SSVideoClsDataset
import utils

def _build_mask_generator(mask_type, args):
    """Factory function to build a masking generator by type string."""
    if mask_type == 'tube':
        print(f"  -> Building 'tube' masking generator")
        return TubeMaskingGenerator(args.window_size, args.mask_ratio)
    elif mask_type == 'random':
        print(f"  -> Building 'random' masking generator")
        return RandomMaskingGenerator(args.window_size, args.mask_ratio)
    elif mask_type == 'part_window':
        print(f"  -> Building 'part_window' masking generator "
              f"(window_size={args.part_win_size[1:]}, apply_symmetry={args.part_apply_symmetry})")
        return TubeWindowMaskingGenerator(
            args.window_size, args.mask_ratio,
            win_size=args.part_win_size[1:],
            apply_symmetry=args.part_apply_symmetry
        )
    elif mask_type == 'qem':
        print(f"  -> Building 'qem' masking generator")
        return QuotaDrivenExpressionAwareMaskingGenerator(
            args.window_size, args.mask_ratio,
            rho=args.qem_rho, tau=args.qem_tau,
            alpha=args.qem_alpha, beta=args.qem_beta, gamma=args.qem_gamma
        )
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")


class DataAugmentationForVideoMAE(object):
    def __init__(self, args):
        self.args = args
        self.input_mean = [0.485, 0.456, 0.406]  # IMAGENET_DEFAULT_MEAN
        self.input_std = [0.229, 0.224, 0.225]  # IMAGENET_DEFAULT_STD
        normalize = GroupNormalize(self.input_mean, self.input_std)
        # me: new added
        if not args.no_augmentation:
            self.train_augmentation = GroupMultiScaleCrop(args.input_size, args.patch_size, [1, .875, .75, .66])
        else:
            print(f"==> Note: do not use 'GroupMultiScaleCrop' augmentation during pre-training!!!")
            self.train_augmentation = IdentityTransform()

        self.post_transform = transforms.Compose([
            Stack(roll=False),
            ToTorchFormatTensor(div=True),
            normalize,
        ])

        # --- Dual Pipeline Masking ---
        self.dual_pipeline = getattr(args, 'dual_pipeline', False)

        # Compute the canonical target number of masks for boundary enforcement
        frames, h, w = args.window_size
        total_patches = frames * h * w
        self.target_num_masks = int(args.mask_ratio * total_patches)

        if self.dual_pipeline:
            mask_type_1 = getattr(args, 'mask_type_1', args.mask_type)
            mask_type_2 = getattr(args, 'mask_type_2', 'tube')
            print(f"==> Note: Dual-pipeline masking enabled: pipeline_1='{mask_type_1}', pipeline_2='{mask_type_2}'")
            self.masked_position_generator_1 = _build_mask_generator(mask_type_1, args)
            self.masked_position_generator_2 = _build_mask_generator(mask_type_2, args)
            self.mask_type_1 = mask_type_1
            self.mask_type_2 = mask_type_2
        else:
            # Single pipeline (original behavior)
            print(f"==> Note: Single-pipeline masking: type='{args.mask_type}'")
            self.masked_position_generator = _build_mask_generator(args.mask_type, args)

    def _generate_mask(self, generator, mask_type, saliency=None):
        """Generate a mask and enforce exact mask count."""
        if mask_type == 'qem':
            mask = generator(saliency)
        else:
            mask = generator() if not hasattr(generator, '__code__') else generator()
            # Handle generators that accept saliency arg vs those that don't
            try:
                mask = generator()
            except TypeError:
                mask = generator(saliency)
        # Enforce exact mask count for consistency across pipelines
        mask = enforce_mask_count(mask, self.target_num_masks)
        return mask

    def __call__(self, img_tuple):
        images, second_item = img_tuple

        # --- Augmentation and saliency handling ---
        saliency_transformed = None
        if self.args.mask_type == 'qem' or (self.dual_pipeline and 
                (getattr(self, 'mask_type_1', '') == 'qem' or getattr(self, 'mask_type_2', '') == 'qem')):
            res = self.train_augmentation(images, second_item)
            if len(res) == 3:
                images_trans, label, saliency_transformed = res
            else:
                images_trans, label = res
                saliency_transformed = None
        else:
            images_trans, label = self.train_augmentation(img_tuple)

        process_data, _ = self.post_transform((images_trans, label))

        if self.dual_pipeline:
            # Generate two masks with enforced identical mask counts
            mask_1 = self._generate_mask(
                self.masked_position_generator_1, self.mask_type_1, saliency_transformed)
            mask_2 = self._generate_mask(
                self.masked_position_generator_2, self.mask_type_2, saliency_transformed)
            return process_data, mask_1, mask_2
        else:
            # Single pipeline (original behavior)
            if self.args.mask_type == 'qem':
                mask = self.masked_position_generator(saliency_transformed)
            else:
                mask = self.masked_position_generator()
            mask = enforce_mask_count(mask, self.target_num_masks)
            return process_data, mask

    def __repr__(self):
        repr = "(DataAugmentationForVideoMAE,\n"
        repr += "  train_augmentation = %s,\n" % str(self.train_augmentation)
        repr += "  post_transform = %s,\n" % str(self.post_transform)
        if self.dual_pipeline:
            repr += "  Masked position generator 1 = %s,\n" % str(self.masked_position_generator_1)
            repr += "  Masked position generator 2 = %s,\n" % str(self.masked_position_generator_2)
        else:
            repr += "  Masked position generator = %s,\n" % str(self.masked_position_generator)
        repr += ")"
        return repr


def build_pretraining_dataset(args):

    shm_manager = SharedIndexManager(args.data_path)
    num_samples = 0
    path_dtype_str = 'S256' # 固定长度字节码

    # 1. 主进程负责创建内存块
    if utils.is_main_process():
        shm_manager.cleanup() # 启动前清理残余
        num_samples, _ = shm_manager.create_and_load()
        print(f"==> Rank 0: Shared memory created with {num_samples} samples.")
        
        # 注册全局清理钩子
        atexit.register(shm_manager.cleanup)
        def signal_handler(sig, frame):
            shm_manager.cleanup()
            exit(0)
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    # 2. 同步样本总数到所有 Rank
    if args.distributed:
        meta = torch.tensor([num_samples], device='cuda')
        torch.distributed.broadcast(meta, src=0)
        num_samples = int(meta.item())
        torch.distributed.barrier() # 确保创建完成后再继续
    
    transform = DataAugmentationForVideoMAE(args)
    dataset = VideoMAE(
        root=None,
        setting=args.data_path,
        video_ext='mp4',
        is_color=True,
        modality='rgb',
        new_length=args.num_frames,
        new_step=args.sampling_rate,
        transform=transform,
        temporal_jitter=False,
        video_loader=True,
        use_decord=True,
        lazy_init=False,
        # me: new added for VoxCeleb2
        model=args.model,
        num_segments=args.num_samples,
        # 共享内存相关参数
        use_shm=True,
        num_samples=num_samples,
        path_dtype=path_dtype_str,
        qem_dir=args.qem_dir
    )
    print("Data Aug = %s" % str(transform))
    return dataset


def build_dataset(is_train, test_mode, args):
    if args.data_set == 'Kinetics-400':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv') 
        else:  
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv') 

        dataset = VideoClsDataset(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256,
            new_width=320,
            args=args)
        nb_classes = 400
    
    elif args.data_set == 'SSV2':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv') 
        else:  
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv') 

        dataset = SSVideoClsDataset(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=1,
            num_segment=args.num_frames,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256,
            new_width=320,
            args=args)
        nb_classes = 174

    elif args.data_set == 'UCF101':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv') 
        else:  
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv') 

        dataset = VideoClsDataset(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256,
            new_width=320,
            args=args)
        nb_classes = 101
    
    elif args.data_set == 'HMDB51':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv') 
        else:  
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv') 

        dataset = VideoClsDataset(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256,
            new_width=320,
            args=args)
        nb_classes = 51

    # me: new added
    elif args.data_set == 'DFEW':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args)
        nb_classes = 7

    elif args.data_set == 'FERV39k':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'val.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args)
        nb_classes = 7

    elif args.data_set == 'MAFW':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'test.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args,
            file_ext='png' # me: new added for MAFW dataset
        )
        nb_classes = 11

    elif args.data_set == 'RAVDESS':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'test.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args)
        nb_classes = 8


    elif args.data_set == 'CREMA-D':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'test.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args,
        )
        nb_classes = 6


    elif args.data_set == 'ENTERFACE':
        mode = None
        anno_path = None
        if is_train is True:
            mode = 'train'
            anno_path = os.path.join(args.data_path, 'train.csv')
        elif test_mode is True:
            mode = 'test'
            anno_path = os.path.join(args.data_path, 'test.csv')
        else:
            mode = 'validation'
            anno_path = os.path.join(args.data_path, 'test.csv')

        dataset = VideoClsDatasetFrame(
            anno_path=anno_path,
            data_path='/',
            mode=mode,
            clip_len=args.num_frames,
            frame_sample_rate=args.sampling_rate,
            num_segment=1,
            test_num_segment=args.test_num_segment,
            test_num_crop=args.test_num_crop,
            num_crop=1 if not test_mode else 3,
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256, # me: actually no use
            new_width=320, # me: actually no use
            args=args,
        )
        nb_classes = 6

    else:
        raise NotImplementedError()
    assert nb_classes == args.nb_classes
    print("Number of the class = %d" % args.nb_classes)

    return dataset, nb_classes
