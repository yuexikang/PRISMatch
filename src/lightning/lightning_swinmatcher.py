from loguru import logger
from pathlib import Path
import cv2
import numpy as np
import torch
import pytorch_lightning as pl

from src.swinmatcher import SwinMatcher
from src.swinmatcher.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from src.losses.swinmatcher_loss import SwinMatcherLoss
from src.optimizers import build_optimizer, build_scheduler
from src.utils.misc import lower_config, flattenList
from src.utils.profiler import PassThroughProfiler


def _tensor_image_to_bgr(image):
    image = image.detach().float().cpu()
    if image.ndim == 3:
        image = image[0]
    image = image.clamp(0, 1).numpy()
    image = (image * 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _feature_to_heatmap(feature, out_hw):
    feature = feature.detach().float().cpu()
    feature = torch.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0)
    heat = torch.linalg.vector_norm(feature, ord=2, dim=0)
    heat = heat - heat.min()
    heat = heat / heat.max().clamp(min=1e-6)
    heat = (heat.numpy() * 255).astype(np.uint8)
    heat = cv2.resize(heat, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_CUBIC)
    return cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)


def _short_path(path, max_chars=86):
    if isinstance(path, (list, tuple)):
        path = path[0]
    path = str(path)
    if len(path) <= max_chars:
        return path
    parts = Path(path).parts
    tail = str(Path(*parts[-4:])) if len(parts) >= 4 else path[-max_chars:]
    text = f".../{tail}"
    return text if len(text) <= max_chars else "..." + text[-max_chars + 3:]


def _put_label(image, text):
    out = image.copy()
    lines = text if isinstance(text, (list, tuple)) else [text]
    height = 8 + 22 * len(lines)
    cv2.rectangle(out, (0, 0), (out.shape[1], height), (0, 0, 0), -1)
    for idx, line in enumerate(lines):
        cv2.putText(out, str(line), (8, 21 + 22 * idx), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _loss_scalars_to_text(loss_scalars):
    items = []
    for key, value in loss_scalars.items():
        if torch.is_tensor(value):
            value = value.detach().float().cpu()
            if value.numel() == 1:
                value = value.item()
            else:
                value = value.flatten()[:4].tolist()
        items.append(f"{key}={value}")
    return ", ".join(items)


@torch.no_grad()
def _coarse_diagnostics(batch, coarse_thr=0.3):
    diagnostics = {}

    # Counts are written before GT padding and before fine matching overwrites
    # ``m_bids``.  They are therefore genuine coarse/fine control-flow signals.
    for key in (
        'coarse_raw_pred_match_count',
        'coarse_gt_padded_for_fine_count',
        'coarse_fine_input_match_count',
    ):
        value = batch.get(key)
        if torch.is_tensor(value):
            diagnostics[f'coarse/{key.removeprefix("coarse_")}'] = value.detach()

    mconf = batch.get('mconf')
    if torch.is_tensor(mconf):
        mconf = mconf.detach()
        diagnostics.update({
            'coarse/pred_mconf_mean': mconf.mean() if mconf.numel() else mconf.new_tensor(0.0),
            'coarse/pred_mconf_max': mconf.max() if mconf.numel() else mconf.new_tensor(0.0),
        })

    if 'm_bids' in batch and torch.is_tensor(batch['m_bids']):
        diagnostics['fine/output_matches'] = batch['m_bids'].detach().numel()
    if 'fine_fallback_used' in batch and torch.is_tensor(batch['fine_fallback_used']):
        diagnostics['fine/fallback_used'] = batch['fine_fallback_used'].detach().float()

    if 'fine_spv_b_ids' in batch and torch.is_tensor(batch['fine_spv_b_ids']):
        diagnostics['coarse/fine_supervision_union_matches'] = batch['fine_spv_b_ids'].detach().numel()

    valid_0to1 = batch.get('valid_0to1')
    valid_1to0 = batch.get('valid_1to0')
    if torch.is_tensor(valid_0to1) and torch.is_tensor(valid_1to0):
        valid_0to1 = valid_0to1.detach()
        valid_1to0 = valid_1to0.detach()
        diagnostics.update({
            'coarse/gt_0to1_count': valid_0to1.sum(),
            'coarse/gt_1to0_count': valid_1to0.sum(),
        })

        target_0to1 = batch.get('target_0to1')
        target_1to0 = batch.get('target_1to0')
        if torch.is_tensor(target_0to1) and torch.is_tensor(target_1to0):
            b0, i0 = valid_0to1.nonzero(as_tuple=True)
            if b0.numel():
                j0 = target_0to1.detach()[b0, i0].long()
                mutual = valid_1to0[b0, j0] & (target_1to0.detach()[b0, j0] == i0)
                mutual_ratio = mutual.float().mean()
            else:
                mutual_ratio = valid_0to1.new_tensor(0.0, dtype=torch.float)
            diagnostics.update({
                'coarse/gt_mutual_ratio': mutual_ratio,
                'coarse/gt_direction_conflict_ratio': 1.0 - mutual_ratio,
            })

    conf0 = batch.get('conf_matrix_0_to_1')
    conf1 = batch.get('conf_matrix_1_to_0')
    if torch.is_tensor(conf0) and torch.is_tensor(conf1):
        conf0 = conf0.detach()
        conf1 = conf1.detach()
        diagnostics.update({
            'coarse/conf0_max': conf0.max(),
            'coarse/conf1_max': conf1.max(),
            'coarse/conf0_over_thr_ratio': (conf0 > coarse_thr).float().mean(),
            'coarse/conf1_over_thr_ratio': (conf1 > coarse_thr).float().mean(),
        })

        target_0to1 = batch.get('target_0to1')
        target_1to0 = batch.get('target_1to0')
        valid_0to1 = batch.get('valid_0to1')
        valid_1to0 = batch.get('valid_1to0')
        if all(torch.is_tensor(x) for x in (target_0to1, target_1to0, valid_0to1, valid_1to0)):
            b0, i0 = valid_0to1.detach().nonzero(as_tuple=True)
            b1, j1 = valid_1to0.detach().nonzero(as_tuple=True)
            if not b0.numel() or not b1.numel():
                return diagnostics
            j0 = target_0to1.detach()[b0, i0].long()
            i1 = target_1to0.detach()[b1, j1].long()
            gt0 = conf0[b0, i0, j0]
            gt1 = conf1[b1, i1, j1]

            # Ties are common near uniform confidence. Report their complete
            # interval and strict top-1 rather than optimistic best rank alone.
            rank0_best, rank0_worst, strict_top1_0, margins0 = [], [], [], []
            rank1_best, rank1_worst, strict_top1_1, margins1 = [], [], [], []
            for start in range(0, len(b0), 256):
                stop = start + 256
                b, i, j, score = b0[start:stop], i0[start:stop], j0[start:stop], gt0[start:stop]
                scores = conf0[b, i, :]
                max_negative = scores.clone()
                max_negative[torch.arange(len(scores), device=scores.device), j] = -torch.inf
                max_negative = max_negative.max(dim=1).values
                rank0_best.append((scores > score[:, None]).sum(dim=1) + 1)
                rank0_worst.append((scores >= score[:, None]).sum(dim=1))
                strict_top1_0.append(score > max_negative)
                margins0.append(score - max_negative)
            for start in range(0, len(b1), 256):
                stop = start + 256
                b, i, j, score = b1[start:stop], i1[start:stop], j1[start:stop], gt1[start:stop]
                scores = conf1[b, :, j]
                max_negative = scores.clone()
                max_negative[torch.arange(len(scores), device=scores.device), i] = -torch.inf
                max_negative = max_negative.max(dim=1).values
                rank1_best.append((scores > score[:, None]).sum(dim=1) + 1)
                rank1_worst.append((scores >= score[:, None]).sum(dim=1))
                strict_top1_1.append(score > max_negative)
                margins1.append(score - max_negative)
            rank0_best, rank0_worst = torch.cat(rank0_best), torch.cat(rank0_worst)
            rank1_best, rank1_worst = torch.cat(rank1_best), torch.cat(rank1_worst)
            rank0_avg = (rank0_best.float() + rank0_worst.float()) / 2
            rank1_avg = (rank1_best.float() + rank1_worst.float()) / 2
            strict_top1_0, strict_top1_1 = torch.cat(strict_top1_0), torch.cat(strict_top1_1)
            margins0, margins1 = torch.cat(margins0), torch.cat(margins1)

            diagnostics.update({
                'coarse/gt_conf0_mean': gt0.mean(),
                'coarse/gt_conf1_mean': gt1.mean(),
                'coarse/gt_conf0_median': gt0.median(),
                'coarse/gt_conf1_median': gt1.median(),
                'coarse/gt_conf0_over_thr_ratio': (gt0 > coarse_thr).float().mean(),
                'coarse/gt_conf1_over_thr_ratio': (gt1 > coarse_thr).float().mean(),
                'coarse/gt_rank0_mean': rank0_avg.mean(),
                'coarse/gt_rank1_mean': rank1_avg.mean(),
                'coarse/gt_rank0_median': rank0_avg.median(),
                'coarse/gt_rank1_median': rank1_avg.median(),
                'coarse/gt_rank0_avg_mean': rank0_avg.mean(),
                'coarse/gt_rank1_avg_mean': rank1_avg.mean(),
                'coarse/gt_rank0_avg_median': rank0_avg.median(),
                'coarse/gt_rank1_avg_median': rank1_avg.median(),
                'coarse/gt_rank0_best_mean': rank0_best.float().mean(),
                'coarse/gt_rank1_best_mean': rank1_best.float().mean(),
                'coarse/gt_rank0_worst_mean': rank0_worst.float().mean(),
                'coarse/gt_rank1_worst_mean': rank1_worst.float().mean(),
                'coarse/gt_top1_0_ratio': strict_top1_0.float().mean(),
                'coarse/gt_top1_1_ratio': strict_top1_1.float().mean(),
                'coarse/gt_margin0_mean': margins0.mean(),
                'coarse/gt_margin1_mean': margins1.mean(),
            })

    return diagnostics


def _make_feature_panel(batch, sample_idx=0):
    image0 = _tensor_image_to_bgr(batch['image0'][sample_idx])
    image1 = _tensor_image_to_bgr(batch['image1'][sample_idx])
    h, w = image0.shape[:2]
    image0_label = ['image0', _short_path(batch.get('image0_path', ''))]
    image1_label = ['image1', _short_path(batch.get('image1_path', ''))]

    panels0 = [
        _put_label(image0, image0_label),
        _put_label(_feature_to_heatmap(batch['feat_f0_vis'][sample_idx], (h, w)), 'image0 1/2 feature'),
        _put_label(_feature_to_heatmap(batch['feat_c0_vis'][sample_idx], (h, w)), 'image0 1/8 feature'),
    ]
    panels1 = [
        _put_label(image1, image1_label),
        _put_label(_feature_to_heatmap(batch['feat_f1_vis'][sample_idx], (h, w)), 'image1 1/2 feature'),
        _put_label(_feature_to_heatmap(batch['feat_c1_vis'][sample_idx], (h, w)), 'image1 1/8 feature'),
    ]
    top = cv2.hconcat(panels0)
    bottom = cv2.hconcat(panels1)
    return cv2.vconcat([top, bottom])


def _scale_matches_to_tensor_coords(points, scale):
    if len(points) == 0:
        return points
    scale = scale.detach().float().cpu().numpy()
    points = points.copy()
    points[:, 0] /= max(float(scale[0]), 1e-6)
    points[:, 1] /= max(float(scale[1]), 1e-6)
    return points


def _compute_match_metrics(batch, mkpts0, mkpts1, sample_idx=0, correct_thr=5.0, success_ncm=20, failed_rmse=10.0):
    if len(mkpts0) == 0:
        return 0, 0.0, failed_rmse

    scale0 = batch['scale0'][sample_idx].detach().float().cpu().numpy()
    scale1 = batch['scale1'][sample_idx].detach().float().cpu().numpy()
    mkpts0_orig = mkpts0.copy()
    mkpts1_orig = mkpts1.copy()
    mkpts0_orig[:, 0] *= float(scale0[0])
    mkpts0_orig[:, 1] *= float(scale0[1])
    mkpts1_orig[:, 0] *= float(scale1[0])
    mkpts1_orig[:, 1] *= float(scale1[1])

    matrix = batch['T_0to1'][sample_idx].detach().float().cpu().numpy()
    pts_h = np.concatenate([mkpts0_orig, np.ones((len(mkpts0_orig), 1), dtype=np.float32)], axis=1)
    warped_h = pts_h @ matrix.T
    valid = np.abs(warped_h[:, 2]) > 1e-8
    warped = np.full((len(mkpts0_orig), 2), np.nan, dtype=np.float32)
    warped[valid] = warped_h[valid, :2] / warped_h[valid, 2:3]

    errors = np.linalg.norm(warped - mkpts1_orig, axis=1)
    errors[~np.isfinite(errors)] = np.inf
    correct = errors <= correct_thr
    ncm = int(correct.sum())
    pre = float(ncm / len(errors)) if len(errors) else 0.0
    rmse = float(np.sqrt(np.mean(errors[correct] ** 2))) if ncm >= success_ncm else failed_rmse
    return ncm, pre, rmse


def _sample_matches(batch, sample_idx=0):
    if 'mkpts0_f' not in batch or 'mkpts1_f' not in batch:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty

    mkpts0 = batch['mkpts0_f'].detach().float().cpu().numpy()
    mkpts1 = batch['mkpts1_f'].detach().float().cpu().numpy()
    if 'm_bids' in batch:
        mask = batch['m_bids'].detach().cpu().numpy() == sample_idx
        mkpts0, mkpts1 = mkpts0[mask], mkpts1[mask]

    mkpts0 = _scale_matches_to_tensor_coords(mkpts0, batch['scale0'][sample_idx])
    mkpts1 = _scale_matches_to_tensor_coords(mkpts1, batch['scale1'][sample_idx])
    return mkpts0, mkpts1


def _compute_paper_metric_row(batch, mkpts0, mkpts1, sample_idx=0, correct_thr=5.0, success_ncm=20, failed_rmse=10.0):
    num_matches = len(mkpts0)
    if num_matches == 0:
        return {
            'pairs': 1.0,
            'ncm': 0.0,
            'pre': 0.0,
            'sr': 0.0,
            'rmse': failed_rmse,
            'matches': 0.0,
        }

    scale0 = batch['scale0'][sample_idx].detach().float().cpu().numpy()
    scale1 = batch['scale1'][sample_idx].detach().float().cpu().numpy()
    mkpts0_orig = mkpts0.copy()
    mkpts1_orig = mkpts1.copy()
    mkpts0_orig[:, 0] *= float(scale0[0])
    mkpts0_orig[:, 1] *= float(scale0[1])
    mkpts1_orig[:, 0] *= float(scale1[0])
    mkpts1_orig[:, 1] *= float(scale1[1])

    matrix = batch['T_0to1'][sample_idx].detach().float().cpu().numpy()
    pts_h = np.concatenate([mkpts0_orig, np.ones((len(mkpts0_orig), 1), dtype=np.float32)], axis=1)
    warped_h = pts_h @ matrix.T
    valid = np.abs(warped_h[:, 2]) > 1e-8
    warped = np.full((len(mkpts0_orig), 2), np.nan, dtype=np.float32)
    warped[valid] = warped_h[valid, :2] / warped_h[valid, 2:3]

    errors = np.linalg.norm(warped - mkpts1_orig, axis=1)
    errors[~np.isfinite(errors)] = np.inf
    correct = errors <= correct_thr
    ncm = float(correct.sum())
    success = ncm >= success_ncm
    rmse = float(np.sqrt(np.mean(errors[correct] ** 2))) if success else failed_rmse
    return {
        'pairs': 1.0,
        'ncm': ncm,
        'pre': float(ncm / num_matches),
        'sr': 1.0 if success else 0.0,
        'rmse': rmse,
        'matches': float(num_matches),
    }


def _make_matches_panel(batch, sample_idx=0, max_matches=200, mode_label=None):
    image0 = _tensor_image_to_bgr(batch['image0'][sample_idx])
    image1 = _tensor_image_to_bgr(batch['image1'][sample_idx])
    image0 = _put_label(image0, ['image0', _short_path(batch.get('image0_path', ''))])
    image1 = _put_label(image1, ['image1', _short_path(batch.get('image1_path', ''))])
    h = max(image0.shape[0], image1.shape[0])
    if image0.shape[0] < h:
        image0 = cv2.copyMakeBorder(image0, 0, h - image0.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    if image1.shape[0] < h:
        image1 = cv2.copyMakeBorder(image1, 0, h - image1.shape[0], 0, 0, cv2.BORDER_CONSTANT)

    canvas = cv2.hconcat([image0, image1])
    x_offset = image0.shape[1]

    mkpts0, mkpts1 = _sample_matches(batch, sample_idx=sample_idx)
    ncm, pre, rmse = _compute_match_metrics(batch, mkpts0, mkpts1, sample_idx=sample_idx)

    if len(mkpts0) > max_matches:
        indices = np.linspace(0, len(mkpts0) - 1, max_matches).astype(np.int64)
        mkpts0, mkpts1 = mkpts0[indices], mkpts1[indices]

    rng = np.random.default_rng(0)
    for p0, p1 in zip(mkpts0, mkpts1):
        if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
            continue
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        pt0 = tuple(np.round(p0).astype(int))
        pt1 = tuple(np.round([p1[0] + x_offset, p1[1]]).astype(int))
        cv2.circle(canvas, pt0, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, pt1, 2, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, pt0, pt1, color, 1, lineType=cv2.LINE_AA)

    label = []
    if mode_label:
        label.append(mode_label)
    label.extend([
        f'final matches: {len(mkpts0)} shown',
        f'NCM={ncm}  Pre={pre:.3f}  RMSE={rmse:.3f}px'
    ])
    return _put_label(canvas, label)


class PL_SwinMatcher(pl.LightningModule):
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        """
        TODO:
            - use the new version of PL logging API.
        """
        super().__init__()
        # Misc
        self.config = config  # full config
        _config = lower_config(self.config)
        self.swinmatcher_cfg = lower_config(_config['swinmatcher'])
        self.profiler = profiler or PassThroughProfiler()
        self.n_vals_plot = max(config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1)
        self.pcgrad_coarse = bool(config.TRAINER.PCGRAD_COARSE)
        self.automatic_optimization = not self.pcgrad_coarse

        # Matcher
        self.matcher = SwinMatcher(config=_config['swinmatcher'])
        self.loss = SwinMatcherLoss(_config)

        # Pretrained weights
        if pretrained_ckpt:
            checkpoint = torch.load(pretrained_ckpt, map_location='cpu')
            state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
            if any(key.startswith('matcher.') for key in state_dict):
                state_dict = {
                    key[len('matcher.'):]: value
                    for key, value in state_dict.items()
                    if key.startswith('matcher.')
                }
            self.matcher.load_state_dict(state_dict, strict=True)
            logger.info(f"Load \'{pretrained_ckpt}\' as pretrained checkpoint")
        
        # Testing
        self.dump_dir = dump_dir
        
    def configure_optimizers(self):
        # FIXME: The scheduler did not work properly when `--resume_from_checkpoint`
        optimizer = build_optimizer(self, self.config)
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]

    def lr_scheduler_step(self, scheduler, optimizer_idx, metric):
        if metric is None:
            scheduler.step()
        else:
            scheduler.step(metric)

    def _apply_warmup_lr(self, optimizer):
        """Apply the configured warm-up to a raw torch optimizer."""
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step >= warmup_step:
            return
        if self.config.TRAINER.WARMUP_TYPE == 'linear':
            base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
            lr = base_lr + (self.trainer.global_step / warmup_step) * abs(
                self.config.TRAINER.TRUE_LR - base_lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        elif self.config.TRAINER.WARMUP_TYPE != 'constant':
            raise ValueError(f'Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}')
    
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_idx,
                       optimizer_closure, on_tpu, using_native_amp, using_lbfgs):
        self._apply_warmup_lr(optimizer)
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()

    def _trainval_inference(self, batch):
        with self.profiler.profile("Compute coarse supervision"):
            compute_supervision_coarse(batch, self.config)

        with self.profiler.profile("SwinMatcher"):
            self.matcher(batch)

        with self.profiler.profile("Compute fine supervision"):
            compute_supervision_fine(batch, self.config)

        with self.profiler.profile("Compute losses"):
            self.loss(batch)

    def on_fit_start(self):
        if not self.pcgrad_coarse:
            return
        if self.trainer.world_size != 1:
            raise RuntimeError("Coarse PCGrad currently supports one GPU only.")
        if int(self.trainer.precision) != 32:
            raise RuntimeError("Coarse PCGrad requires --precision 32 so task gradients are not AMP-scaled.")

    def on_train_epoch_start(self):
        data_module = getattr(self.trainer, 'datamodule', None)
        if data_module is not None and hasattr(data_module, 'set_train_epoch'):
            data_module.set_train_epoch(self.current_epoch)

    def _pcgrad_task_gradients(self, batch):
        self._trainval_inference(batch)
        if not torch.isfinite(batch['loss']):
            scalars = _loss_scalars_to_text(batch.get('loss_scalars', {}))
            raise FloatingPointError(f"Non-finite PCGrad loss: {scalars}")

        parameters = [parameter for parameter in self.matcher.parameters() if parameter.requires_grad]
        coarse_gradients = torch.autograd.grad(
            batch['loss_c'], parameters, retain_graph=True, allow_unused=True)
        remaining_gradients = torch.autograd.grad(
            batch['loss_f'] + batch['loss_sub'], parameters, allow_unused=True)
        return parameters, coarse_gradients, remaining_gradients

    @staticmethod
    def _project_hard_coarse_gradients(easy_gradients, hard_gradients):
        dot_product = None
        easy_norm_sq = None
        for easy_gradient, hard_gradient in zip(easy_gradients, hard_gradients):
            if easy_gradient is None or hard_gradient is None:
                continue
            dot = (easy_gradient.detach() * hard_gradient.detach()).sum()
            norm_sq = easy_gradient.detach().square().sum()
            dot_product = dot if dot_product is None else dot_product + dot
            easy_norm_sq = norm_sq if easy_norm_sq is None else easy_norm_sq + norm_sq

        if dot_product is None or easy_norm_sq is None:
            device = next(gradient.device for gradient in hard_gradients if gradient is not None)
            dot_product = torch.zeros((), device=device)
            easy_norm_sq = torch.zeros((), device=device)
        conflict = dot_product < 0
        coefficient = torch.where(conflict, dot_product / easy_norm_sq.clamp(min=1e-12), torch.zeros_like(dot_product))
        projected = tuple(
            hard_gradient if easy_gradient is None or hard_gradient is None else hard_gradient - coefficient * easy_gradient
            for easy_gradient, hard_gradient in zip(easy_gradients, hard_gradients))
        return projected, dot_product.detach(), easy_norm_sq.detach(), conflict.detach()

    def _pcgrad_training_step(self, batch, batch_idx):
        if not isinstance(batch, dict) or 'easy' not in batch or 'hard' not in batch:
            raise ValueError("Coarse PCGrad expects paired {'easy': h30_batch, 'hard': h180_batch} data.")

        optimizer = self.optimizers()
        raw_optimizer = getattr(optimizer, 'optimizer', optimizer)
        optimizer.zero_grad()

        easy_batch, hard_batch = batch['easy'], batch['hard']
        parameters, easy_coarse, easy_remaining = self._pcgrad_task_gradients(easy_batch)
        hard_parameters, hard_coarse, hard_remaining = self._pcgrad_task_gradients(hard_batch)
        if len(parameters) != len(hard_parameters) or any(
                easy_parameter is not hard_parameter
                for easy_parameter, hard_parameter in zip(parameters, hard_parameters)):
            raise RuntimeError("PCGrad parameter sets differ between paired tasks.")

        projected_hard_coarse, coarse_dot, easy_norm_sq, conflict = self._project_hard_coarse_gradients(
            easy_coarse, hard_coarse)
        for parameter, g_easy_c, g_hard_c, g_easy_rest, g_hard_rest in zip(
                parameters, easy_coarse, projected_hard_coarse, easy_remaining, hard_remaining):
            gradients = [gradient for gradient in (g_easy_c, g_hard_c, g_easy_rest, g_hard_rest)
                         if gradient is not None]
            parameter.grad = None if not gradients else sum(gradients) * 0.5

        torch.nn.utils.clip_grad_norm_(parameters, self.config.TRAINER.GRADIENT_CLIPPING)
        self._apply_warmup_lr(raw_optimizer)
        optimizer.step()
        optimizer.zero_grad()

        mean_losses = {
            key: (easy_batch[key].detach() + hard_batch[key].detach()) * 0.5
            for key in ('loss', 'loss_c', 'loss_f', 'loss_sub')
        }
        for key, value in mean_losses.items():
            self.log(f'train/{key}', value, on_step=True, on_epoch=False, logger=True, sync_dist=False)
        self.log('train/pcgrad/coarse_dot', coarse_dot, on_step=True, on_epoch=False, logger=True)
        self.log('train/pcgrad/coarse_conflict', conflict.float(), on_step=True, on_epoch=False, logger=True)
        self.log('train/pcgrad/easy_coarse_norm', easy_norm_sq.sqrt(), on_step=True, on_epoch=False, logger=True)
        self.log('lr-AdamW', raw_optimizer.param_groups[0]['lr'], on_step=True, on_epoch=False, logger=True)

        self._log_coarse_diagnostics(easy_batch)
        self._save_training_visuals(easy_batch)
        return mean_losses

    def training_step(self, batch, batch_idx):
        if self.pcgrad_coarse:
            return self._pcgrad_training_step(batch, batch_idx)
        self._trainval_inference(batch)
        self._log_coarse_diagnostics(batch)
        if not torch.isfinite(batch['loss']):
            scalars = _loss_scalars_to_text(batch.get('loss_scalars', {}))
            raise FloatingPointError(
                f"Non-finite training loss at epoch={self.current_epoch}, "
                f"global_step={self.global_step}, batch_idx={batch_idx}. "
                f"Loss scalars: {scalars}"
            )
        self._save_training_visuals(batch)
        
        # logging
        for key, value in batch['loss_scalars'].items():
            self.log(f'train/{key}', value, on_step=True, on_epoch=False, logger=True, sync_dist=False)

        return {'loss': batch['loss'],
                'loss_c': batch['loss_c'],
                'loss_f': batch['loss_f'],
                'loss_sub': batch['loss_sub']}

    def _log_coarse_diagnostics(self, batch):
        log_every = max(int(getattr(self.trainer, 'log_every_n_steps', 50)), 1)
        if self.global_step % log_every != 0:
            return

        coarse_thr = float(self.swinmatcher_cfg['match_coarse']['thr'])
        diagnostics = _coarse_diagnostics(batch, coarse_thr=coarse_thr)
        for key, value in diagnostics.items():
            if not torch.is_tensor(value):
                value = torch.tensor(float(value), device=self.device)
            else:
                value = value.to(self.device).float()
            self.log(f'train/{key}', value, on_step=True, on_epoch=False, logger=True, sync_dist=False)

        if self.trainer.global_rank == 0:
            def _value(name):
                value = diagnostics.get(name, torch.tensor(0.0))
                return float(value.detach().float().cpu()) if torch.is_tensor(value) else float(value)

            logger.info(
                f"Coarse diagnostic step={self.global_step} "
                f"raw_pred={int(_value('coarse/raw_pred_match_count'))} "
                f"gt_pad={int(_value('coarse/gt_padded_for_fine_count'))} "
                f"fine_input={int(_value('coarse/fine_input_match_count'))} "
                f"mutual={_value('coarse/gt_mutual_ratio'):.3f} "
                f"conflict={_value('coarse/gt_direction_conflict_ratio'):.3f} "
                f"gt_conf=({_value('coarse/gt_conf0_mean'):.6f}, "
                f"{_value('coarse/gt_conf1_mean'):.6f}) "
                f"gt_rank=({_value('coarse/gt_rank0_mean'):.1f}, "
                f"{_value('coarse/gt_rank1_mean'):.1f}) "
                f"top1=({_value('coarse/gt_top1_0_ratio'):.3f}, "
                f"{_value('coarse/gt_top1_1_ratio'):.3f}) "
                f"coarse_max=({_value('coarse/conf0_max'):.4f}, "
                f"{_value('coarse/conf1_max'):.4f}) "
                f"fine_fallback={int(_value('fine/fallback_used'))}"
            )

    @torch.no_grad()
    def _save_training_visuals(self, batch):
        vis_interval = int(getattr(self.config.TRAINER, 'VIS_INTERVAL', 0))
        if vis_interval <= 0 or self.trainer.global_rank != 0:
            return
        if self.global_step % vis_interval != 0:
            return

        log_dir = None
        loggers = []
        if getattr(self, 'trainer', None) is not None:
            loggers = list(getattr(self.trainer, 'loggers', []) or [])
        loggers = loggers or list(getattr(self, 'loggers', []) or [])

        for exp_logger in loggers:
            log_dir = getattr(exp_logger, 'log_dir', None)
            if log_dir is not None:
                break

        for exp_logger in loggers:
            if log_dir is not None:
                break
            save_dir = getattr(exp_logger, 'save_dir', None)
            name = getattr(exp_logger, 'name', None)
            version = getattr(exp_logger, 'version', None)
            if save_dir is not None and name is not None:
                log_dir = Path(save_dir) / str(name)
                if version is not None:
                    log_dir = log_dir / str(version)
                break

        if log_dir is None:
            log_dir = Path(self.config.TRAINER.LOG_DIR)
        vis_dir = Path(log_dir) / 'visualizations'
        vis_dir.mkdir(parents=True, exist_ok=True)

        max_matches = int(getattr(self.config.TRAINER, 'VIS_MAX_MATCHES', 200))
        prediction_batch = self._eval_pure_prediction_batch(batch)
        feature_panel = _make_feature_panel(prediction_batch, sample_idx=0)
        matches_panel = _make_matches_panel(
            prediction_batch,
            sample_idx=0,
            max_matches=max_matches,
            mode_label='eval_pure_prediction',
        )
        cv2.imwrite(str(vis_dir / 'latest_features.jpg'), feature_panel)
        cv2.imwrite(str(vis_dir / 'latest_matches.jpg'), matches_panel)
        self._log_wandb_visuals(loggers, feature_panel, matches_panel)

    @torch.no_grad()
    def _eval_pure_prediction_batch(self, batch):
        keys = [
            'image0', 'image1', 'mask0', 'mask1',
            'scale0', 'scale1', 'T_0to1', 'T_1to0',
            'image0_path', 'image1_path', 'dataset_name', 'pair_id',
        ]
        pred_batch = {}
        for key in keys:
            if key not in batch:
                continue
            value = batch[key]
            pred_batch[key] = value.detach() if torch.is_tensor(value) else value

        was_training = self.matcher.training
        self.matcher.eval()
        try:
            self.matcher(pred_batch)
        finally:
            self.matcher.train(was_training)
        return pred_batch

    def _log_wandb_visuals(self, loggers, feature_panel, matches_panel):
        try:
            import wandb
        except ImportError:
            return

        for exp_logger in loggers:
            if exp_logger.__class__.__name__ != 'WandbLogger':
                continue
            try:
                exp_logger.experiment.log(
                    {
                        'visualizations/latest_features': wandb.Image(
                            cv2.cvtColor(feature_panel, cv2.COLOR_BGR2RGB),
                            caption='eval_pure_prediction/latest_features',
                        ),
                        'visualizations/latest_matches': wandb.Image(
                            cv2.cvtColor(matches_panel, cv2.COLOR_BGR2RGB),
                            caption='eval_pure_prediction/latest_matches',
                        ),
                    },
                    step=int(self.global_step),
                )
            except Exception as exc:
                logger.warning(f"Skip W&B visual logging: {exc}")
            break

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        avg_loss_c = torch.stack([x['loss_c'] for x in outputs]).mean()
        avg_loss_f = torch.stack([x['loss_f'] for x in outputs]).mean()
        avg_loss_sub = torch.stack([x['loss_sub'] for x in outputs]).mean()

        self.log('train/epoch_avg_loss', avg_loss, on_step=False, on_epoch=True, logger=True, sync_dist=True)
        self.log('train/epoch_avg_loss_c', avg_loss_c, on_step=False, on_epoch=True, logger=True, sync_dist=True)
        self.log('train/epoch_avg_loss_f', avg_loss_f, on_step=False, on_epoch=True, logger=True, sync_dist=True)
        self.log('train/epoch_avg_loss_sub', avg_loss_sub, on_step=False, on_epoch=True, logger=True, sync_dist=True)

        if self.trainer.global_rank == 0:
            print(f"Epoch {self.current_epoch}: the average loss is "
                  f"{avg_loss_c.item():.4f} + {avg_loss_f.item():.4f} + {avg_loss_sub.item():.4f} = {avg_loss.item():.4f}")

    def on_train_epoch_end(self):
        if not self.pcgrad_coarse:
            return
        scheduler = self.lr_schedulers()
        if isinstance(scheduler, (list, tuple)):
            for item in scheduler:
                item.step()
        elif scheduler is not None:
            scheduler.step()

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        self.matcher(batch)
        metrics = {
            'pairs': 0.0,
            'ncm': 0.0,
            'pre': 0.0,
            'sr': 0.0,
            'rmse': 0.0,
            'matches': 0.0,
        }
        batch_size = int(batch['image0'].shape[0])
        for sample_idx in range(batch_size):
            mkpts0, mkpts1 = _sample_matches(batch, sample_idx=sample_idx)
            row = _compute_paper_metric_row(batch, mkpts0, mkpts1, sample_idx=sample_idx)
            for key, value in row.items():
                metrics[key] += value

        return {
            key: torch.tensor(value, dtype=torch.float32, device=self.device)
            for key, value in metrics.items()
        }

    def validation_epoch_end(self, outputs):
        if not outputs:
            return

        totals = {
            key: torch.stack([out[key] for out in outputs]).sum()
            for key in outputs[0]
        }
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            for value in totals.values():
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)

        num_pairs = totals['pairs'].clamp(min=1.0)
        metrics = {
            'val/NCM': totals['ncm'] / num_pairs,
            'val/Pre': totals['pre'] / num_pairs,
            'val/SR': totals['sr'] / num_pairs,
            'val/RMSE': totals['rmse'] / num_pairs,
            'val/mean_matches': totals['matches'] / num_pairs,
        }
        for key, value in metrics.items():
            self.log(key, value, on_step=False, on_epoch=True, logger=True, sync_dist=False)

        if self.trainer.global_rank == 0:
            print(
                f"Validation epoch {self.current_epoch}: "
                f"NCM={metrics['val/NCM'].item():.3f}, "
                f"Pre={metrics['val/Pre'].item():.4f}, "
                f"SR={metrics['val/SR'].item():.4f}, "
                f"RMSE={metrics['val/RMSE'].item():.4f}, "
                f"matches={metrics['val/mean_matches'].item():.1f}"
            )
