# Copyright (c) OpenMMLab. All rights reserved.
"""RGB-T PF-RPN: dual-modality detector for the RGB-T refactor (CODE_RGBT_DEV).

RGBTPFRPN keeps every existing parameter name of PFRPN untouched (backbone,
neck, encoder, decoder, head, vis_proj/router/meta_net/learnable_text_embedding)
so an A0 checkpoint loads with ZERO unexpected keys. All NEW trainable
parameters are prefixed with ``cmm_`` and are zero-initialized where the spec
requires identity-at-step-0 behavior.

Fusion modes:
  - rgb_only / tir_only / avg: baselines (no new params).
  - cm_sia (v1): level gates (1024 -> 128 -> 2) + dense comp-fuse residual
    (768 -> 256 -> 256 conv) + router ctx injection.
  - cm_sia_v2: physical-illumination-aware level gates (518 -> 64 -> 2) +
    lightweight spatial gates (4 -> 16 -> 2 conv) + router ctx injection.
    Total added params ~149k (< 0.25M). Strict convex fusion:
    W = softmax(g_lvl + g_spa), f_fuse = W_rgb*f_rgb + W_tir*f_tir.

TG-CGQS (use_tg_cgqs=True, independent switch):
  sensor-agnostic local thermal contrast c_tir = f_tir - AvgPool5x5(f_tir),
  through a shared light head (256 -> 32 -> 1, last conv zero-init), the
  flattened 4-level residual delta_t_ctr [B, sumHW, 1] is ADDED to the raw
  encoder centerness logit BEFORE sigmoid, so it affects both the training
  loss_ctr supervision (topk-gathered conf) and the top-900 query selection.
"""
from contextlib import nullcontext
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmdet.models.detectors.pf_rpn import PFRPN
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList


@MODELS.register_module()
class RGBTPFRPN(PFRPN):
    """Prompt-Free RPN with paired RGB-TIR input and cross-modal fusion.

    Args:
        fusion_mode (str): 'rgb_only' | 'tir_only' | 'avg' | 'cm_sia' |
            'cm_sia_v2'. 'avg' is exactly the step-0 behavior of both
            'cm_sia' and 'cm_sia_v2' (0.5*rgb + 0.5*tir).
        freeze_backbone_neck (bool): Run backbone+neck under torch.no_grad()
            (the RGBTFreezeHook additionally hard-freezes their params).
            Default True.
        modality_drop_prob (float): Training-only per-sample modality dropout
            for 'cm_sia'/'cm_sia_v2' (never drops both modalities of one
            sample). The physical input descriptors are computed AFTER the
            dropout zeroing, so they reflect the dropped state. Default 0.15.
        use_tg_cgqs (bool): Enable the TG-CGQS thermal-centerness residual
            injected into the encoder conf logit. Default False.
    """

    def __init__(self,
                 fusion_mode: str = 'cm_sia',
                 freeze_backbone_neck: bool = True,
                 modality_drop_prob: float = 0.15,
                 use_tg_cgqs: bool = False,
                 csp_mode: str = 'orig',
                 csp_alpha: float = 1.0,
                 use_phys_stats: bool = True,
                 use_spatial_gate: bool = True,
                 use_sia_ctx: bool = True,
                 *args,
                 **kwargs) -> None:
        assert fusion_mode in ('rgb_only', 'tir_only', 'avg', 'cm_sia',
                               'cm_sia_v2'), f'Unknown fusion_mode: {fusion_mode}'
        assert csp_mode in ('orig', 'cm_dual_sim', 'cm_dual_pool', 'cm_topk'), \
            f'Unknown csp_mode: {csp_mode}'
        self.fusion_mode = fusion_mode
        self.freeze_backbone_neck = freeze_backbone_neck
        self.modality_drop_prob = modality_drop_prob
        self.use_tg_cgqs = use_tg_cgqs
        self.csp_mode = csp_mode
        self.csp_alpha = csp_alpha
        # cm_sia_v2 component ablation switches (default all True = Run C)
        self.use_phys_stats = use_phys_stats
        self.use_spatial_gate = use_spatial_gate
        self.use_sia_ctx = use_sia_ctx
        # per-level modal-difference descriptors, filled by extract_feat and
        # consumed by _build_sparse_moe_pseudo_text (cm_sia / cm_sia_v2)
        self._cmm_ctx_descs: Optional[list] = None
        # per-level gate weights, cached by extract_feat for interpretability:
        # (B, 2) per level for cm_sia, (B, 2, H, W) for cm_sia_v2
        self._cmm_gate_weights: Optional[list] = None
        # TG-CGQS thermal-centerness residual [B, sumHW, 1] (use_tg_cgqs)
        self._cmm_tg_delta: Optional[Tensor] = None
        # per-modality feature tuples, cached for the CM-CSP probes
        # (csp_mode != 'orig'; zero additional parameters)
        self._cmm_feats_rgb: Optional[Tuple[Tensor]] = None
        self._cmm_feats_tir: Optional[Tuple[Tensor]] = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # layer construction
    # ------------------------------------------------------------------ #
    def _init_layers(self) -> None:
        super()._init_layers()
        if self.fusion_mode == 'cm_sia':
            self.cmm_level_gate = nn.ModuleList(
                [self._build_level_gate()
                 for _ in range(self.num_feature_levels)])
            self.cmm_comp_fuse = nn.ModuleList(
                [self._build_comp_fuse()
                 for _ in range(self.num_feature_levels)])
            self.cmm_sia_ctx = nn.Linear(self.embed_dims, 1, bias=True)
            nn.init.zeros_(self.cmm_sia_ctx.weight)
            nn.init.zeros_(self.cmm_sia_ctx.bias)
        elif self.fusion_mode == 'cm_sia_v2':
            if self.use_phys_stats:
                self.cmm_illum_gate = nn.ModuleList(
                    [self._build_illum_gate()
                     for _ in range(self.num_feature_levels)])
            else:
                self.cmm_illum_gate = nn.ModuleList(
                    [self._build_illum_gate_no_phys()
                     for _ in range(self.num_feature_levels)])
            if self.use_spatial_gate:
                self.cmm_spatial_gate = nn.ModuleList(
                    [self._build_spatial_gate()
                     for _ in range(self.num_feature_levels)])
            if self.use_sia_ctx:
                self.cmm_sia_ctx = nn.Linear(self.embed_dims, 1, bias=True)
                nn.init.zeros_(self.cmm_sia_ctx.weight)
                nn.init.zeros_(self.cmm_sia_ctx.bias)
        if self.use_tg_cgqs:
            self.cmm_tg_head = self._build_tg_head()

    @staticmethod
    def _build_level_gate() -> nn.Module:
        """v1 gate: 1024 -> 128 -> 2 MLP, last linear zero-init."""
        mlp = nn.Sequential(
            nn.Linear(1024, 128), nn.GELU(), nn.Linear(128, 2))
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        return mlp

    @staticmethod
    def _build_comp_fuse() -> nn.Module:
        """v1 comp fuse: 768 -> 256 -> GN(32) -> GELU -> 256, zero-init last."""
        conv1 = nn.Conv2d(768, 256, 1)
        gn = nn.GroupNorm(32, 256)
        act = nn.GELU()
        conv2 = nn.Conv2d(256, 256, 1)
        nn.init.zeros_(conv2.weight)
        nn.init.zeros_(conv2.bias)
        return nn.Sequential(conv1, gn, act, conv2)

    @staticmethod
    def _build_illum_gate() -> nn.Module:
        """v2 illumination-aware level gate:
        LN(518) -> Linear(518->64) -> GELU -> Linear(64->2) zero-init."""
        mlp = nn.Sequential(
            nn.LayerNorm(518),
            nn.Linear(518, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        return mlp

    @staticmethod
    def _build_illum_gate_no_phys() -> nn.Module:
        """v2 illumination gate WITHOUT the 6-dim physical descriptors
        (use_phys_stats=False):
        LN(512) -> Linear(512->64) -> GELU -> Linear(64->2) zero-init."""
        mlp = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        return mlp

    @staticmethod
    def _build_spatial_gate() -> nn.Module:
        """v2 lightweight spatial gate:
        Conv3x3(4->16, p1) -> GN(4) -> GELU -> Conv1x1(16->2) zero-init."""
        conv1 = nn.Conv2d(4, 16, 3, padding=1)
        gn = nn.GroupNorm(4, 16)
        act = nn.GELU()
        conv2 = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(conv2.weight)
        nn.init.zeros_(conv2.bias)
        return nn.Sequential(conv1, gn, act, conv2)

    @staticmethod
    def _build_tg_head() -> nn.Module:
        """TG-CGQS shared head: Conv1x1(256->32) -> GELU -> Conv1x1(32->1)
        with the last conv zero-initialized (delta = 0 at step 0)."""
        conv1 = nn.Conv2d(256, 32, 1)
        act = nn.GELU()
        conv2 = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(conv2.weight)
        nn.init.zeros_(conv2.bias)
        return nn.Sequential(conv1, act, conv2)

    # ------------------------------------------------------------------ #
    # entry points: pass batch_data_samples so extract_feat can exclude
    # the padded region when computing physical input descriptors
    # ------------------------------------------------------------------ #
    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Dict[str, Tensor]:
        text_dict = {}
        visual_features = self.extract_feat(batch_inputs, batch_data_samples)
        head_inputs_dict = self.forward_transformer(visual_features, text_dict,
                                                    batch_data_samples)

        num_tokens = text_dict['text_token_mask'].shape[1]
        positive_idx = 1 if num_tokens > 1 else 0
        for i, data_samples in enumerate(batch_data_samples):
            text_token_mask = text_dict['text_token_mask'][i]
            num_gt = data_samples.gt_instances.labels.shape[0]
            positive_map = torch.zeros(
                (num_gt, num_tokens),
                dtype=torch.float32,
                device=batch_inputs.device)
            if num_gt > 0:
                positive_map[:, positive_idx] = 1
            data_samples.gt_instances.positive_maps = positive_map
            data_samples.gt_instances.text_token_mask = text_token_mask.unsqueeze(
                0).repeat(num_gt, 1)

        losses = self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        visual_feats = self.extract_feat(batch_inputs, batch_data_samples)

        text_dict = {}
        entities = (['object'],) * batch_inputs.shape[0]
        for data_samples in batch_data_samples:
            data_samples.token_positive_map = [1]

        head_inputs_dict = self.forward_transformer(visual_feats, text_dict,
                                                    batch_data_samples)
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=batch_data_samples)

        for data_sample, pred_instances, entity in zip(batch_data_samples,
                                                       results_list, entities):
            if len(pred_instances) > 0:
                label_names = []
                for label in pred_instances.labels:
                    label_idx = int(label)
                    if label_idx >= len(entity):
                        import warnings
                        warnings.warn(
                            'Unexpected label index; fallback to "unobject".')
                        label_names.append('unobject')
                    else:
                        label_names.append(entity[label_idx])
                pred_instances.label_names = label_names
            data_sample.pred_instances = pred_instances
        return batch_data_samples

    # ------------------------------------------------------------------ #
    # forward_transformer: dispatch the CSP step per csp_mode
    # ------------------------------------------------------------------ #
    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        text_dict: Dict,
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """PFRPN.forward_transformer copied verbatim, with the CSP call
        dispatched to the original enhancement (csp_mode='orig') or to the
        zero-parameter cross-modal probes ('cm_dual_sim' / 'cm_dual_pool').
        """
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)
        spatial_shapes = encoder_inputs_dict['spatial_shapes']
        memory = encoder_inputs_dict['feat']

        pseudo_text_embeds, router_weights = self._build_sparse_moe_pseudo_text(
            memory, spatial_shapes)
        text_probe = pseudo_text_embeds[:, 1:2, :]
        if self.csp_mode == 'orig':
            enhanced = self.cascade_self_prompt_enhancement(
                vis_embedding=memory,
                text_embedding=text_probe,
                spatial_shapes=spatial_shapes.tolist(),
                thr=self.sp_thr,
                iter_num=self.sp_iter_num)
        else:
            enhanced = self._cm_csp_enhancement(
                memory=memory,
                spatial_shapes=spatial_shapes.tolist(),
                text_embedding=text_probe)
        text_embeddings = pseudo_text_embeds.clone()
        text_embeddings[:, 1:2, :] = enhanced
        self._init_text_dict(text_dict, text_embeddings)

        encoder_outputs_dict = self.forward_encoder(
            **encoder_inputs_dict, text_dict=text_dict)
        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        head_inputs_dict['router_weights'] = router_weights
        return head_inputs_dict

    def _cm_csp_enhancement(self, memory: Tensor, spatial_shapes: list,
                            text_embedding: Tensor) -> Tensor:
        """Zero-parameter cross-modal cascade self-prompt probes.

        cm_dual_sim: per-pixel cosine similarity gated by the learned v2
        spatial gate weights, W_rgb*cos(t, f_rgb) + W_tir*cos(t, f_tir);
        masked average pooling applied on the FUSED features.
        cm_dual_pool: decoupled per-modality similarity masks and masked
        average pooling on each modality, aggregated with the spatially
        averaged gate weights; an empty mask falls back to the other
        modality's pooled feature.
        """
        thr = self.sp_thr
        fr_flat = [f.flatten(2).permute(0, 2, 1)
                   for f in self._cmm_feats_rgb]  # (B, HW_l, C)
        ft_flat = [f.flatten(2).permute(0, 2, 1)
                   for f in self._cmm_feats_tir]
        gates = self._cmm_gate_weights  # per level (B, 2) or (B, 2, H, W)

        def _cos(feat, text):
            return F.normalize(feat, dim=-1) @ F.normalize(
                text, dim=-1).permute(0, 2, 1).contiguous()

        for _ in range(self.sp_iter_num):
            offset = 0
            for l, (height, width) in enumerate(spatial_shapes):
                n = height * width
                fr = fr_flat[l]
                ft = ft_flat[l]
                ff = memory[:, offset:offset + n, :]
                offset += n
                b = fr.shape[0]
                w = gates[l]
                if w.dim() == 4:
                    w = w.permute(0, 2, 3, 1).reshape(b, -1, 2)  # (B,HW,2)
                else:
                    w = w.unsqueeze(1).expand(b, n, 2)  # (B,2)->(B,HW,2)
                if self.csp_mode == 'cm_dual_sim':
                    sim = (w[..., 0:1] * _cos(fr, text_embedding)
                           + w[..., 1:2] * _cos(ft, text_embedding))
                    mask = (sim.clamp(0, 1) > thr).float()
                    pooled = (ff * mask).sum(dim=1, keepdim=True) / mask.sum(
                        dim=1, keepdim=True).clamp(min=1e-6)
                elif self.csp_mode == 'cm_topk':
                    # adaptive Top-5% ranking mask per image per level
                    s = (w[..., 0:1] * _cos(fr, text_embedding)
                         + w[..., 1:2] * _cos(ft, text_embedding))
                    k = max(1, int(0.05 * n))
                    _, idx = s.topk(k, dim=1)  # (B, k, 1)
                    mask = torch.zeros_like(s)
                    mask.scatter_(1, idx, 1.0)
                    pooled = (ff * mask).sum(dim=1, keepdim=True) / k
                    text_embedding = text_embedding + \
                        self.csp_alpha * pooled
                    continue
                else:  # cm_dual_pool
                    mr = (_cos(fr, text_embedding).clamp(0, 1) > thr).float()
                    mt = (_cos(ft, text_embedding).clamp(0, 1) > thr).float()
                    sr = mr.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    st = mt.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    pr0 = (fr * mr).sum(dim=1, keepdim=True) / sr
                    pt0 = (ft * mt).sum(dim=1, keepdim=True) / st
                    # empty mask -> fall back to the other modality's pool
                    pr = torch.where(mr.sum(dim=1, keepdim=True) > 0, pr0, pt0)
                    pt = torch.where(mt.sum(dim=1, keepdim=True) > 0, pt0, pr)
                    wmean = w.mean(dim=1)  # (B, 2)
                    pooled = (wmean[:, 0:1, None] * pr
                              + wmean[:, 1:2, None] * pt)
                text_embedding = text_embedding + pooled
        return text_embedding

    # ------------------------------------------------------------------ #
    # feature extraction & fusion
    # ------------------------------------------------------------------ #
    def extract_feat(self,
                     batch_inputs: Tensor,
                     batch_data_samples: OptSampleList = None) -> Tuple[Tensor]:
        """Split (B, 6, H, W) into RGB/TIR, run the shared frozen trunk per
        fusion_mode (single-modal modes run exactly one trunk forward),
        fuse per fusion_mode. Returns the same tuple-of-4-layers contract
        as the original extract_feat."""
        x_rgb = batch_inputs[:, :3]
        x_tir = batch_inputs[:, 3:]

        if (self.fusion_mode in ('cm_sia', 'cm_sia_v2') and self.training
                and self.modality_drop_prob > 0):
            x_rgb, x_tir = self._modality_dropout(x_rgb, x_tir)

        # physical input descriptors are computed AFTER dropout zeroing, so
        # a dropped modality shows up as near-zero statistics
        descs = None
        if self.fusion_mode == 'cm_sia_v2' and self.use_phys_stats:
            descs = self._physical_descriptors(x_rgb, x_tir,
                                               batch_data_samples)

        ctx = torch.no_grad() if self.freeze_backbone_neck else nullcontext()
        with ctx:
            # Single-modal modes run the shared frozen trunk ONCE, on the
            # selected modality only. TG-CGQS and the CM-CSP probes consume
            # per-modality features, so they force both trunks even in a
            # single-modal mode.
            need_rgb = self.fusion_mode != 'tir_only'
            need_tir = self.fusion_mode != 'rgb_only'
            if self.use_tg_cgqs:
                need_tir = True
            if self.csp_mode != 'orig':
                need_rgb = True
                need_tir = True
            feats_rgb = self.backbone(x_rgb) if need_rgb else None
            if feats_rgb is not None and self.with_neck:
                feats_rgb = self.neck(feats_rgb)
            feats_tir = self.backbone(x_tir) if need_tir else None
            if feats_tir is not None and self.with_neck:
                feats_tir = self.neck(feats_tir)

        # CM-CSP probes need the per-modality features (zero extra params)
        if self.csp_mode != 'orig':
            self._cmm_feats_rgb = feats_rgb
            self._cmm_feats_tir = feats_tir

        # TG-CGQS: local thermal contrast residual, built from f_tir (works
        # with any fusion_mode, injected only in pre_decoder)
        if self.use_tg_cgqs:
            tg = []
            for ft in feats_tir:
                c = ft - F.avg_pool2d(ft, 5, stride=1, padding=2)
                tg.append(self.cmm_tg_head(c).flatten(2).permute(0, 2, 1))
            self._cmm_tg_delta = torch.cat(tg, dim=1)  # (B, sumHW, 1)
        else:
            self._cmm_tg_delta = None

        if self.fusion_mode == 'rgb_only':
            self._cmm_ctx_descs = None
            self._cmm_gate_weights = None
            return feats_rgb
        if self.fusion_mode == 'tir_only':
            self._cmm_ctx_descs = None
            self._cmm_gate_weights = None
            return feats_tir
        if self.fusion_mode == 'avg':
            self._cmm_ctx_descs = None
            self._cmm_gate_weights = None
            return tuple(0.5 * (fr + ft) for fr, ft in zip(feats_rgb, feats_tir))
        if self.fusion_mode == 'cm_sia':
            return self._fuse_cm_sia_v1(feats_rgb, feats_tir)
        return self._fuse_cm_sia_v2(feats_rgb, feats_tir, descs)

    def _physical_descriptors(self, x_rgb: Tensor, x_tir: Tensor,
                              batch_data_samples) -> Tensor:
        """Per-sample 6-dim physical statistics computed on the VALID region
        (img_shape, pad excluded): [mean_rgb, std_rgb, mean|grad_rgb|,
        mean_tir, std_tir, mean|grad_tir|]. Gradient via finite differences.
        Falls back to the full tensor when no data samples are given."""
        B = x_rgb.shape[0]
        if batch_data_samples is None:
            shapes = [(x_rgb.shape[2], x_rgb.shape[3])] * B
        else:
            shapes = [tuple(s.img_shape) for s in batch_data_samples]
        out = []
        for b in range(B):
            h, w = shapes[b]
            r = x_rgb[b][:, :h, :w]
            t = x_tir[b][:, :h, :w]
            grad_r = ((r[:, 1:, :] - r[:, :-1, :]).abs().mean()
                      + (r[:, :, 1:] - r[:, :, :-1]).abs().mean()) * 0.5
            grad_t = ((t[:, 1:, :] - t[:, :-1, :]).abs().mean()
                      + (t[:, :, 1:] - t[:, :, :-1]).abs().mean()) * 0.5
            out.append(
                torch.stack(
                    [r.mean(), r.std(), grad_r, t.mean(), t.std(), grad_t]))
        return torch.stack(out, dim=0)  # (B, 6)

    def _fuse_cm_sia_v1(self, feats_rgb, feats_tir) -> Tuple[Tensor]:
        fused = []
        descs = []
        gates = []
        for l, (fr, ft) in enumerate(zip(feats_rgb, feats_tir)):
            gap_r = fr.mean(dim=(2, 3))
            gmp_r = fr.amax(dim=(2, 3))
            gap_t = ft.mean(dim=(2, 3))
            gmp_t = ft.amax(dim=(2, 3))
            stat = torch.cat([gap_r, gmp_r, gap_t, gmp_t], dim=1)  # (B,1024)
            w = self.cmm_level_gate[l](stat).softmax(dim=1)  # (B,2)
            delta = self.cmm_comp_fuse[l](
                torch.cat([fr, ft, (fr - ft).abs()], dim=1))  # (B,256,H,W)
            fused.append(w[:, 0, None, None, None] * fr
                         + w[:, 1, None, None, None] * ft + delta)
            descs.append((fr - ft).abs().mean(dim=(2, 3)))  # (B,256)
            gates.append(w.detach())
        self._cmm_ctx_descs = descs
        self._cmm_gate_weights = gates
        return tuple(fused)

    def _fuse_cm_sia_v2(self, feats_rgb, feats_tir, descs) -> Tuple[Tensor]:
        fused = []
        ctx_descs = []
        gates = []
        for l, (fr, ft) in enumerate(zip(feats_rgb, feats_tir)):
            gap_r = fr.mean(dim=(2, 3))  # (B,256)
            gap_t = ft.mean(dim=(2, 3))  # (B,256)
            if descs is not None:
                stat = torch.cat([gap_r, gap_t, descs], dim=1)  # (B,518)
            else:
                stat = torch.cat([gap_r, gap_t], dim=1)  # (B,512)
            g_lvl = self.cmm_illum_gate[l](stat)  # (B,2)
            if self.use_spatial_gate:
                spa = torch.cat(
                    [fr.mean(dim=1, keepdim=True),
                     fr.amax(dim=1, keepdim=True),
                     ft.mean(dim=1, keepdim=True),
                     ft.amax(dim=1, keepdim=True)],
                    dim=1)  # (B,4,H,W)
                g_spa = self.cmm_spatial_gate[l](spa)  # (B,2,H,W)
                w = (g_lvl.unsqueeze(-1).unsqueeze(-1)
                     + g_spa).softmax(dim=1)
            else:
                w = g_lvl.softmax(dim=1).unsqueeze(-1).unsqueeze(-1)
            fused.append(w[:, 0:1] * fr + w[:, 1:2] * ft)
            ctx_descs.append((fr - ft).abs().mean(dim=(2, 3)))
            gates.append(w.detach())
        self._cmm_ctx_descs = ctx_descs
        self._cmm_gate_weights = gates
        return tuple(fused)

    def _modality_dropout(self, x_rgb: Tensor,
                          x_tir: Tensor) -> Tuple[Tensor, Tensor]:
        """Zero one modality per sample with prob modality_drop_prob each;
        never both for the same sample."""
        b = x_rgb.size(0)
        drop_rgb = torch.rand(
            b, device=x_rgb.device) < self.modality_drop_prob
        drop_tir = torch.rand(
            b, device=x_rgb.device) < self.modality_drop_prob
        drop_tir[drop_rgb & drop_tir] = False
        x_rgb = x_rgb.clone()
        x_tir = x_tir.clone()
        x_rgb[drop_rgb] = 0
        x_tir[drop_tir] = 0
        return x_rgb, x_tir

    # ------------------------------------------------------------------ #
    # cross-modal context injection into the SIA router
    # ------------------------------------------------------------------ #
    def _build_sparse_moe_pseudo_text(
            self, memory: Tensor,
            spatial_shapes: Tensor) -> Tuple[Tensor, Tensor]:
        """Base implementation copied verbatim from PFRPN, with ONE
        insertion point: the per-level modal-difference descriptors are
        projected (zero-init) and added to the router logits BEFORE the
        expert top-k selection, so the residual can steer expert routing
        (at step 0 the projection is exactly 0 and behavior matches avg).
        """
        batch_size = memory.shape[0]
        multi_level_global_vis_feats = []
        expert_feats = []

        offset = 0
        for height, width in spatial_shapes.tolist():
            num_points = height * width
            vis_feat_l = memory[:, offset:offset + num_points, :]
            vis_feat_l = vis_feat_l.reshape(batch_size, height, width,
                                            -1).permute(0, 3, 1,
                                                        2).contiguous()
            vis_global_l, vis_local_l = self.vis_proj(vis_feat_l)
            multi_level_global_vis_feats.append(vis_global_l)
            vis_feat = torch.cat([vis_global_l[:, :, None],
                                  vis_local_l.flatten(2)],
                                 dim=2).permute(0, 2, 1).contiguous()
            expert_feats.append(vis_feat)
            offset += num_points

        expert_feat = torch.stack(multi_level_global_vis_feats, dim=1)
        router_weights = self.router(expert_feat)

        # --- cm_sia / cm_sia_v2 injection: BEFORE top-k expert selection ---
        descs = getattr(self, '_cmm_ctx_descs', None)
        if (self.use_sia_ctx and descs is not None
                and self.fusion_mode in ('cm_sia', 'cm_sia_v2')
                and len(descs) > 0 and descs[0].shape[0] == batch_size):
            ctx_logits = self.cmm_sia_ctx(
                torch.stack(descs, dim=1))  # (B, L, 1), zero at step 0
            router_weights = router_weights + ctx_logits
        # -------------------------------------------------------

        text_feat = self.learnable_text_embedding.expand(batch_size, -1,
                                                         -1).to(memory.device)
        k = min(self.topk, router_weights.size(1))
        idx_selected = torch.topk(router_weights, k=k,
                                  dim=1).indices.squeeze(-1)
        self.router._last_idx_selected = idx_selected.detach()

        router_weights_selected = nn.Softmax(dim=1)(
            router_weights.gather(1, idx_selected.unsqueeze(-1))).squeeze(-1)
        meta_out = torch.zeros(
            batch_size,
            idx_selected.size(1),
            text_feat.size(1),
            text_feat.size(2),
            device=text_feat.device,
            dtype=text_feat.dtype)

        for expert_id, expert_feat in enumerate(expert_feats):
            selected = idx_selected == expert_id
            if not selected.any():
                continue
            b_idx, k_idx = selected.nonzero(as_tuple=True)
            meta_out[b_idx, k_idx] = self.meta_net(text_feat[b_idx],
                                                   expert_feat[b_idx])

        pseudo_text_embeds = (router_weights_selected[:, :, None, None] *
                              meta_out).sum(dim=1)
        return pseudo_text_embeds, router_weights

    # ------------------------------------------------------------------ #
    # TG-CGQS: residual injection into the encoder centerness logit
    # ------------------------------------------------------------------ #
    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        memory_text: Tensor,
        text_token_mask: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """PFRPN.pre_decoder copied verbatim with ONE insertion: the
        TG-CGQS residual is added to the RAW encoder conf logit BEFORE the
        sigmoid, so it steers both the top-900 query selection and the
        loss_ctr supervision (which consumes the topk-gathered sigmoid)."""
        batch_size = memory.shape[0]
        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)

        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](output_memory, memory_text,
                                     text_token_mask)
        if getattr(self.bbox_head, 'use_mpeb', False):
            # encoder-stage MPEB residual (layer index = num_layers)
            enc_outputs_class = self.bbox_head._apply_mpeb(
                enc_outputs_class, output_memory, self.decoder.num_layers)
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].max_text_len
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals
        cls_score = enc_outputs_class.max(-1)[0].sigmoid()

        enc_outputs_conf = self.bbox_head.conf_branches[
            self.decoder.num_layers](output_memory)  # raw logit (B, sumHW, 1)
        # --- TG-CGQS injection: BEFORE sigmoid ---
        # (batch-size guard: never inject a stale cached delta from a
        #  previous forward with a different batch)
        tg_delta = getattr(self, '_cmm_tg_delta', None)
        if (self.use_tg_cgqs and tg_delta is not None
                and tg_delta.shape[0] == batch_size):
            enc_outputs_conf = enc_outputs_conf + tg_delta
        # ------------------------------------------
        enc_outputs_conf = enc_outputs_conf.squeeze(-1).sigmoid()

        topk_indices = self._select_score_guided_queries(enc_outputs_conf,
                                                         cls_score)
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()
        topk_conf_score = torch.gather(enc_outputs_conf.unsqueeze(-1), 1,
                                       topk_indices.unsqueeze(-1))

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, batch_size, 1).transpose(0, 1)
        if self.training:
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            memory_text=memory_text,
            text_attention_mask=~text_token_mask)

        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            enc_outputs_conf=topk_conf_score,
            dn_meta=dn_meta) if self.training else dict()
        head_inputs_dict['memory_text'] = memory_text
        head_inputs_dict['text_token_mask'] = text_token_mask
        return decoder_inputs_dict, head_inputs_dict
