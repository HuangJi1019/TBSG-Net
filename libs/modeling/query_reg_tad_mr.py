import os
import sys
import torch
import math
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _single, _pair, _triple, _reverse_repeat_tuple
from torch.nn.common_types import _size_1_t, _size_2_t, _size_3_t
from torch.nn.modules.conv import _ConvNd
from typing import Optional, List, Tuple, Union

import numpy as np
from .blocks import MaskedConv1D, Scale, LayerNorm




class QueryRegClsWiseConv1d(_ConvNd):
    """1d conv with input kernel"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: _size_1_t,
            stride: _size_1_t = 1,
            padding: Union[str, _size_1_t] = 0,
            dilation: _size_1_t = 1,
            groups: int = 1,
            bias: bool = True,
            padding_mode: str = 'zeros',
            device=None,
            dtype=None
    ) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}

        # we create new variables below to make mypy happy since kernel_size has
        # type Union[int, Tuple[int]] and kernel_size_ has type Tuple[int]
        kernel_size_ = _single(kernel_size)
        stride_ = _single(stride)
        padding_ = padding if isinstance(padding, str) else _single(padding)
        dilation_ = _single(dilation)
        super(QueryRegClsWiseConv1d, self).__init__(
            in_channels, out_channels, kernel_size_, stride_, padding_, dilation_,
            False, _single(0), groups, bias, padding_mode, **factory_kwargs)

        # element must be aligned
        assert (kernel_size % 2 == 1) and (kernel_size // 2 == padding)
        # conv setting
        self.s = stride
        self.ks = kernel_size
        self.in_dims = in_channels
        self.out_dims = out_channels

        # if using bn/ln, no need to set bias
        self.use_bias = bias  # default no use
        # overwrite weights + bias
        self.weight = None
        self.bias = None

    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]):
        if self.padding_mode != 'zeros':
            return F.conv1d(F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode),
                            weight, bias, self.stride,
                            _single(0), self.dilation, self.groups)
        return F.conv1d(input, weight, bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward(self, input, mask, conv_weight, conv_bias=None, task=None, cls_wise=False):
        # input: batch size, feature channel, sequence length,
        # mask: batch size, 1, sequence length (bool)

        B, C, T = input.size()
        # input length must be divisible by stride
        assert T % self.s == 0
        device = input.device

        if task == "mr":
            # B x (#n_query, ind_cw, outd_cw , ks_cw)
            B_cw = len(conv_weight)
            assert B_cw == B
            out_feats = []  # B x (#n_query, out_dim, T)
            for i, one_conv_weight in enumerate(conv_weight):
                n_query, ind_cw, outd_cw, ks_cw = one_conv_weight.size()
                assert ind_cw == self.in_dims
                assert outd_cw == self.out_dims
                assert ks_cw == self.ks

                one_conv_weight = one_conv_weight.permute(0, 2, 1, 3)  # n_query, out, in, k
                one_conv_weight = one_conv_weight.reshape(n_query * outd_cw, ind_cw, ks_cw)  # n_query*out, in, k
                if self.use_bias:
                    one_conv_bias = conv_bias[i].reshape(n_query * outd_cw)
                else:
                    one_conv_bias = None
                one_feat = input[i][None, ...]
                one_out_feat = self._conv_forward(one_feat, one_conv_weight, one_conv_bias)
                one_out_feat = one_out_feat.view(n_query, outd_cw, one_out_feat.size(-1))
                out_feats.append(one_out_feat)

        elif task == "tad" and not cls_wise:  # tad + not_cls_wise
            one, ind_cw, outd_cw, ks_cw = conv_weight.size()
            assert one == 1
            assert ind_cw == self.in_dims
            assert outd_cw == self.out_dims
            assert ks_cw == self.ks
            conv_weight = conv_weight.permute(0, 2, 1, 3)  # b, out, in, k
            # output
            out_feats = torch.zeros((B, outd_cw, T), dtype=torch.float32, device=device)
            for b_i in range(B):
                one_feat = input[b_i][None, :]
                one_weight = conv_weight[0]
                if self.use_bias:
                    one_bias = conv_bias[0]
                else:
                    one_bias = None
                out_feats[b_i] = self._conv_forward(one_feat, one_weight, one_bias)
            # output (b, 1, out_dim, T)
            out_feats = out_feats[:, None, :, :]

        elif task == "tad" and cls_wise:  # tad + cls_wise
            # ensure conv_weights
            ncls_cw, ind_cw, outd_cw, ks_cw = conv_weight.size()
            assert ind_cw == self.in_dims
            assert outd_cw == self.out_dims
            assert ks_cw == self.ks
            conv_weight = conv_weight.permute(0, 2, 1, 3)  # n_cls, out, in, k
            # output (b, #n_cls, out_dim, T)
            out_feats = torch.zeros((B, ncls_cw, outd_cw, T), dtype=torch.float32, device=device)

            # per-batch
            for batch_i in range(B):
                # per-cls
                for cls_i in range(ncls_cw):
                    one_feat = input[batch_i][None, :]
                    one_weight = conv_weight[cls_i]
                    if self.use_bias:
                        one_bias = conv_bias[cls_i]
                    else:
                        one_bias = None
                    out_feats[batch_i, cls_i, :, :] = self._conv_forward(one_feat, one_weight, one_bias)
        else:
            raise NotImplementedError

        if isinstance(out_feats, list):
            t = out_feats[0].size(-1)
            if self.s > 1:
                # downsample the mask using nearest neighbor
                out_mask = F.interpolate(
                    mask.to(input.dtype), size=t, mode='nearest'
                )
            else:
                # masking out the features
                out_mask = mask.to(input.dtype)
            # masking the output, stop grad to mask ()
            out_feats_new = []
            for k, one_out_feat in enumerate(out_feats):
                one_out_feat = one_out_feat * out_mask[k][None, :, :].detach()  # (n_query, out_dim , T)
                out_feats_new.append(one_out_feat)
            out_feats = out_feats_new  # B x (n_query, out_dim, T)
            out_mask = out_mask.bool()
        else:
            # compute mask
            if self.s > 1:
                # downsample the mask using nearest neighbor
                out_mask = F.interpolate(
                    mask.to(input.dtype), size=out_feats.size(-1), mode='nearest'
                )
            else:
                # masking out the features
                out_mask = mask.to(input.dtype)
            # masking the output, stop grad to mask ()
            out_feats = out_feats * out_mask[:, None, :, :].detach()  # (b, n_cls, out_dim, T)
            if (not cls_wise) or task == "mr":  # (b, out_dim, t)
                # eliminate n_cls
                out_feats = torch.squeeze(out_feats, dim=1)

            out_mask = out_mask.bool()

        return out_feats, out_mask


class QueryRegressionLast_NEW(nn.Module):
    """query independent regression head"""

    def __init__(
            self,
            input_dim,
            feat_dim,
            fpn_levels,
            query_dim,
            final_out_dim=2,  # default 2 for query_reg
            num_layers=3,
            kernel_size=3,
            act_layer=nn.ReLU,
            with_ln=False,
            pooling="max",  # avg / max
            prepooling=False,  # true: first avg pooling
            head_bias=True,  #
            num_query_layer=3,  # fc layers
            dropout=0.1,  # default 0.5
            class_wise=True,
            dfl=False,  # using dfl or not
            query_fc_chanel=512,
    ):
        super(QueryRegressionLast_NEW, self).__init__()
        self.fpn_levels = fpn_levels
        self.prepooling = prepooling
        self.pooling = pooling
        self.act = act_layer()
        self.input_dim = input_dim
        self.feat_dim = feat_dim
        self.query_dim = query_dim
        self.ks = kernel_size
        self.final_out_dim = final_out_dim
        self.num_q_layers = num_query_layer
        self.class_wise = class_wise
        self.dfl = dfl

        ### main brach
        self.head = nn.ModuleList()
        self.norm = nn.ModuleList()
        for idx in range(num_layers - 1):  # except for last layer
            if idx == 0:
                in_dim = input_dim
                out_dim = feat_dim
            else:
                in_dim = feat_dim
                out_dim = feat_dim
            self.head.append(
                MaskedConv1D(
                    in_dim, out_dim, kernel_size,
                    stride=1,
                    padding=kernel_size // 2,
                    bias=(not with_ln)
                ))
            if with_ln:
                self.norm.append(LayerNorm(out_dim))
            else:
                self.norm.append(nn.Identity())

        self.scale = nn.ModuleList()  # according to fpn_scale
        for idx in range(fpn_levels):
            self.scale.append(Scale())

        # segment regression
        self.offset_ks = kernel_size
        self.offset_head = QueryRegClsWiseConv1d(
            feat_dim, final_out_dim, self.offset_ks, stride=1, padding=self.offset_ks // 2,
            bias=head_bias,
        )  # final_out_dim=2

        ### query branch
        self.query_fcs = nn.ModuleList()
        self.query_norm = nn.ModuleList()

        if num_query_layer > 1:
            print("### query regress using %d fc layers" % num_query_layer)
        in_fc = query_dim  # query_dim
        for i in range(num_query_layer):
            # out_fc = in_fc
            out_fc = query_fc_chanel
            if i == num_query_layer - 1:
                out_fc = (final_out_dim * (feat_dim * self.offset_ks + 1))
            print("%d layer, in: %d, out: %d" % (i, in_fc, out_fc))
            self.query_fcs.append(nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_fc, out_fc, bias=True)
            ))
            self.query_norm.append(nn.LayerNorm(out_fc))
            in_fc = out_fc

    def _draw_query_weights(self, query_feats, device, task):
        # query_feats:
        # tad: (#n_cls, 512)
        # mr: B x (#n_query, 512)

        assert task in ["tad", "mr"]
        if task == "tad" and not self.class_wise:
            # (#n_cls, 512) -> (1, 512)
            query_feats = torch.mean(query_feats, dim=0, keepdim=True)
        else:
            pass

        if isinstance(query_feats, list):
            query_pool_res = []
            for batch_i, query_i in enumerate(query_feats):
                query_i = query_i.to(device)
                for i in range(self.num_q_layers):
                    if i == self.num_q_layers - 1:
                        query_i = self.query_fcs[i](query_i)
                        query_i = self.act(query_i)
                        continue
                    query_i = self.query_fcs[i](query_i)
                    query_i = self.query_norm[i](query_i)
                    query_i = self.act(query_i)
                query_pool_res.append(query_i[:, :, None])
            return query_pool_res
        else:
            query_pool_res = query_feats.to(device)
            for i in range(self.num_q_layers):
                if i == self.num_q_layers - 1:
                    query_pool_res = self.query_fcs[i](query_pool_res)
                    query_pool_res = self.act(query_pool_res)
                    continue
                query_pool_res = self.query_fcs[i](query_pool_res)
                query_pool_res = self.query_norm[i](query_pool_res)
                query_pool_res = self.act(query_pool_res)
            return query_pool_res[:, :, None]

    def forward(self, fpn_feats, fpn_masks, query_feats, task=None):
        """

        Args:
            fpn_feats:
            fpn_masks:
            query_feats:  tad: (#n_cls, 512); mr: (b, 512)  /B x [#n_query, 512]
            task: tad, mr

        Returns:

        """
        # - qvhigh: 1query/vid， (b, 512)
        # - charades: multi query/vid, B x [#n_query, 512]
        if task == "mr":
            # B x [#n_query, 512]
            if isinstance(query_feats, list):
                pass
            else:  # -> List
                query_feats_new = []
                for i in range(query_feats.size(0)):
                    query_feats_new.append(query_feats[i][None])
                query_feats = query_feats_new

        # query_weights,
        # tad: (n_cls, final_out_dim *feat_dim * (ks+1), 1)
        # mr: B x (n_query, final_out_dim *feat_dim * (ks+1), 1)
        query_weights = self._draw_query_weights(query_feats, device=fpn_feats[0].device, task=task)

        if isinstance(query_weights, list):  # new
            # query_weights -> B x (#n_query, c, 2, k)
            query_weights_new = []
            query_bias_new = []
            for one_query_weight in query_weights:
                assert one_query_weight.size(1) == self.final_out_dim * (self.feat_dim * self.offset_ks + 1)
                one_query_weight, one_query_bias = torch.split(
                    one_query_weight,
                    [self.final_out_dim * self.feat_dim * self.offset_ks, self.final_out_dim * 1],
                    dim=1
                )
                one_query_weight = one_query_weight.reshape(-1, self.feat_dim, self.final_out_dim, self.offset_ks)
                one_query_bias = one_query_bias.reshape(-1, self.final_out_dim)
                query_weights_new.append(one_query_weight)
                query_bias_new.append(one_query_bias)
            query_weights = query_weights_new
            query_bias = query_bias_new
        else:  # old
            assert query_weights.size(1) == self.final_out_dim * (self.feat_dim * self.offset_ks + 1)
            # B*2C*1 -> B*C*2*k  (k为offset的kernel_size)
            query_weights, query_bias = torch.split(
                query_weights,
                [self.final_out_dim * self.feat_dim * self.offset_ks, self.final_out_dim * 1],
                dim=1
            )
            query_weights = query_weights.reshape(-1, self.feat_dim, self.final_out_dim, self.offset_ks)
            # assert query_weights.size(0) == len(query_feats)
            query_bias = query_bias.reshape(-1, self.final_out_dim)

        assert len(fpn_feats) == len(fpn_masks)
        assert len(fpn_feats) == self.fpn_levels
        # per stage of fpn
        out_offsets = tuple()
        for l, (cur_feat, cur_mask) in enumerate(zip(fpn_feats, fpn_masks)):
            cur_out = cur_feat
            # head conv
            for idx in range(len(self.head)):
                cur_out, _ = self.head[idx](cur_out, cur_mask)
                if idx != len(self.head) - 1:  # last layer without LN
                    cur_out = self.act(self.norm[idx](cur_out))
                else:  # last layer
                    cur_out = self.act(self.norm[idx](cur_out))
                    # cur_out = self.act(cur_out)
                    # cur_out = self.norm[idx](cur_out)
            # regress 1d conv
            cur_offsets, _ = self.offset_head(cur_out, cur_mask, query_weights, query_bias,
                                              task=task, cls_wise=self.class_wise)
            # no relu
            if self.dfl:
                if isinstance(cur_offsets, list):
                    cur_out_offsets = []
                    for batch_i in range(len(cur_offsets)):  # dim-0: b
                        cur_out_offsets.append(self.scale[l](cur_offsets[batch_i]))
                        # cur_out_offsets += self.scale[l]
                    out_offsets += (cur_out_offsets,)
                    # out_offsets[batch_i] += (self.scale[l](cur_offsets[batch_i]), )
                else:
                    out_offsets += (self.scale[l](cur_offsets),)
            else:
                if isinstance(cur_offsets, list):
                    cur_out_offsets = []
                    for batch_i in range(len(cur_offsets)):  # dim-0: b
                        cur_out_offsets.append(
                            F.relu(self.scale[l](cur_offsets[batch_i])))
                    out_offsets += (cur_out_offsets,)
                else:
                    out_offsets += (F.relu(self.scale[l](cur_offsets)),)

        return out_offsets


class QueryRegressionTransformer(nn.Module):
    """Query regression head using Transformer architecture"""

    def __init__(
            self,
            input_dim,
            feat_dim,
            fpn_levels,
            query_dim,
            final_out_dim=2,  # default 2 for query_reg
            num_encoder_layers=3,
            num_heads=8,
            dropout=0.1,
            with_ln=True,
            pooling="max",  # avg / max
            prepooling=False,  # true: first avg pooling
            head_bias=True,
            num_query_layer=3,  # fc layers for query processing
            class_wise=True,
            dfl=False,  # using dfl or not
            query_fc_chanel=512,
            dim_feedforward=2048,
    ):
        super(QueryRegressionTransformer, self).__init__()
        self.fpn_levels = fpn_levels
        self.prepooling = prepooling
        self.pooling = pooling
        self.input_dim = input_dim
        self.feat_dim = feat_dim
        self.query_dim = query_dim
        self.final_out_dim = final_out_dim
        self.num_q_layers = num_query_layer
        self.class_wise = class_wise
        self.dfl = dfl

        # Input projection to transformer dim
        self.input_proj = nn.Sequential(
            MaskedConv1D(input_dim, feat_dim, kernel_size=1, stride=1, padding=0, bias=(not with_ln)),
            nn.Identity() if not with_ln else LayerNorm(feat_dim)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Scales for FPN levels - 使用自定义的稳定版Scale
        self.scale = nn.ModuleList()
        for idx in range(fpn_levels):
            self.scale.append(StableScale())
            
        # Final regression head
        self.regression_head = nn.Linear(feat_dim, final_out_dim, bias=head_bias)
        
        # Query branch - processes query embeddings
        self.query_fcs = nn.ModuleList()
        self.query_norm = nn.ModuleList()
        
        if num_query_layer > 1:
            print(f"### query regress using {num_query_layer} fc layers")
            
        in_fc = query_dim
        for i in range(num_query_layer):
            out_fc = query_fc_chanel
            if i == num_query_layer - 1:
                # Output dimensionality for query attention weights
                out_fc = feat_dim  # Output query embeddings will have same dim as features
            print(f"{i} layer, in: {in_fc}, out: {out_fc}")
            
            self.query_fcs.append(nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_fc, out_fc, bias=True)
            ))
            self.query_norm.append(nn.LayerNorm(out_fc))
            in_fc = out_fc
        
        # Cross-attention layer for query-feature interaction
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 初始化参数以提高稳定性
        self._init_weights()

    def _init_weights(self):
        """初始化权重以提高数值稳定性"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _process_query(self, query_feats, device, task):
        """Process query features through FC layers"""
        assert task in ["tad", "mr"]
        if task == "tad" and not self.class_wise:
            # (#n_cls, 512) -> (1, 512)
            query_feats = torch.mean(query_feats, dim=0, keepdim=True)
        
        if isinstance(query_feats, list):
            processed_queries = []
            for batch_i, query_i in enumerate(query_feats):
                query_i = query_i.to(device)
                # 添加值范围检查
                query_i = torch.clamp(query_i, -1e6, 1e6)
                for i in range(self.num_q_layers):
                    query_i = self.query_fcs[i](query_i)
                    if i < self.num_q_layers - 1:
                        query_i = self.query_norm[i](query_i)
                    query_i = F.relu(query_i)
                    # 在每一步后添加检查，防止NaN传播
                    if torch.isnan(query_i).any():
                        print(f"NaN detected in query processing layer {i}")
                        # 将NaN替换为0
                        query_i = torch.where(torch.isnan(query_i), torch.zeros_like(query_i), query_i)
                processed_queries.append(query_i)
            return processed_queries
        else:
            query_i = query_feats.to(device)
            # 添加值范围检查
            query_i = torch.clamp(query_i, -1e6, 1e6)
            for i in range(self.num_q_layers):
                query_i = self.query_fcs[i](query_i)
                if i < self.num_q_layers - 1:
                    query_i = self.query_norm[i](query_i)
                query_i = F.relu(query_i)
                # 在每一步后添加检查，防止NaN传播
                if torch.isnan(query_i).any():
                    print(f"NaN detected in query processing layer {i}")
                    # 将NaN替换为0
                    query_i = torch.where(torch.isnan(query_i), torch.zeros_like(query_i), query_i)
            return query_i

    def _apply_transformer(self, features, mask):
        """Apply transformer encoder with proper masking"""
        # 首先检查输入
        if torch.isnan(features).any():
            print("NaN detected in transformer input")
            features = torch.where(torch.isnan(features), torch.zeros_like(features), features)
        
        # 限制特征值范围，提高数值稳定性
        features = torch.clamp(features, -1e6, 1e6)
        
        # Convert mask to proper attention mask for transformer
        # Original mask: 1 for valid positions, 0 for padding
        # Transformer mask: 0 for valid positions, -inf for padding
        if mask is not None:
            if mask.dim() == 3:  # If mask is [batch_size, 1, seq_len]
                mask = mask.squeeze(1)  # Convert to [batch_size, seq_len]
            attn_mask = (mask == 0) 
        else:
            attn_mask = None

        # Apply transformer encoder
        output = self.transformer_encoder(features, src_key_padding_mask=attn_mask)
        
        # 检查输出
        if torch.isnan(output).any():
            print("NaN detected in transformer output")
            output = torch.where(torch.isnan(output), torch.zeros_like(output), output)
            
        return output

    def _apply_cross_attention(self, features, query, mask=None):
        """Apply cross-attention between features and query"""
        # 检查输入
        if torch.isnan(features).any():
            print("NaN detected in cross-attention features")
            features = torch.where(torch.isnan(features), torch.zeros_like(features), features)
            
        # 限制特征值范围
        features = torch.clamp(features, -1e6, 1e6)
        
        # If we have multiple queries per batch
        if isinstance(query, list):
            outputs = []
            for batch_idx, q in enumerate(query):
                # 检查查询
                if torch.isnan(q).any():
                    print(f"NaN detected in query batch {batch_idx}")
                    q = torch.where(torch.isnan(q), torch.zeros_like(q), q)
                
                # 限制查询值范围
                q = torch.clamp(q, -1e6, 1e6)
                
                # Extract this batch's features if in batch mode
                if features.dim() > 2:  # If batched features
                    batch_features = features[batch_idx].unsqueeze(0)  # Add batch dim back
                    batch_mask = None if mask is None else mask[batch_idx].unsqueeze(0)
                else:
                    batch_features = features
                    batch_mask = mask
                
                # Apply cross-attention: q as query, features as key/value
                try:
                    attn_output, _ = self.cross_attention(
                        q.unsqueeze(0),  # Add batch dim
                        batch_features,
                        batch_features,
                        key_padding_mask=batch_mask
                    )
                    
                    # 检查输出
                    if torch.isnan(attn_output).any():
                        print(f"NaN detected in attention output batch {batch_idx}")
                        attn_output = torch.where(torch.isnan(attn_output), 
                                                 torch.zeros_like(attn_output), 
                                                 attn_output)
                    
                    outputs.append(attn_output.squeeze(0))  # Remove batch dim
                except Exception as e:
                    print(f"Error in cross-attention: {e}")
                    # 回退到简单的平均
                    outputs.append(batch_features.mean(dim=1))
            return outputs
        else:
            # 检查查询
            if torch.isnan(query).any():
                print("NaN detected in query")
                query = torch.where(torch.isnan(query), torch.zeros_like(query), query)
            
            # 限制查询值范围
            query = torch.clamp(query, -1e6, 1e6)
            
            # Single query for all batches
            try:
                attn_output, _ = self.cross_attention(
                    query.unsqueeze(0).expand(features.size(0), -1, -1),  # Expand to batch size
                    features,
                    features,
                    key_padding_mask=mask.squeeze(1) if mask is not None else None
                )
                
                # 检查输出
                if torch.isnan(attn_output).any():
                    print("NaN detected in attention output")
                    attn_output = torch.where(torch.isnan(attn_output), 
                                             torch.zeros_like(attn_output), 
                                             attn_output)
                return attn_output
            except Exception as e:
                print(f"Error in cross-attention: {e}")
                # 回退到简单的平均
                return features.mean(dim=1, keepdim=True).expand(-1, features.size(1), -1)

    def forward(self, fpn_feats, fpn_masks, query_feats, task=None):
        """
        Forward pass of the transformer-based regression head

        Args:
            fpn_feats: List of FPN features [tensor(B,C,T)]
            fpn_masks: List of FPN masks [tensor(B,T)]
            query_feats: 
                tad: (#n_cls, 512)
                mr: (B, 512) or B x [#n_query, 512]
            task: tad or mr

        Returns:
            List of regression outputs for each FPN level
        """
        # Process mr tasks with multiple queries per video
        if task == "mr" and not isinstance(query_feats, list) and query_feats.dim() > 2:
            query_feats_new = []
            for i in range(query_feats.size(0)):
                query_feats_new.append(query_feats[i])
            query_feats = query_feats_new

        # Process query features
        processed_queries = self._process_query(query_feats, device=fpn_feats[0].device, task=task)

        # Process each FPN level
        out_offsets = tuple()
        for l, (cur_feat, cur_mask) in enumerate(zip(fpn_feats, fpn_masks)):
            # Project input to model dimension
            proj_feat, _ = self.input_proj[0](cur_feat, cur_mask)
            if self.input_proj[1] is not None:
                proj_feat = self.input_proj[1](proj_feat)
            
            # 检查投影后的特征
            if torch.isnan(proj_feat).any():
                print(f"NaN detected in projected features at level {l}")
                proj_feat = torch.where(torch.isnan(proj_feat), torch.zeros_like(proj_feat), proj_feat)
            
            # Prepare for transformer
            B, C, T = proj_feat.shape
            # Reshape from (B, C, T) to (B, T, C) for transformer input
            proj_feat = proj_feat.permute(0, 2, 1)
            
            # Apply transformer encoder
            transformed_feat = self._apply_transformer(proj_feat, cur_mask)
            
            # Apply cross-attention with query
            if isinstance(processed_queries, list):
                attended_feat = []
                for batch_idx, query in enumerate(processed_queries):
                    # Apply attention between this batch's query and features
                    batch_attended = self._apply_cross_attention(
                        transformed_feat[batch_idx:batch_idx+1],  # Single batch
                        query,
                        None if cur_mask is None else cur_mask[batch_idx:batch_idx+1]
                    )
                    attended_feat.append(batch_attended.squeeze(0))  # Remove batch dim
            else:
                attended_feat = self._apply_cross_attention(transformed_feat, processed_queries, cur_mask)
            
            # Apply regression head
            if isinstance(attended_feat, list):
                cur_offsets = []
                for batch_feat in attended_feat:
                    # 检查特征
                    if torch.isnan(batch_feat).any():
                        print(f"NaN detected in attended feature at level {l}")
                        batch_feat = torch.where(torch.isnan(batch_feat), torch.zeros_like(batch_feat), batch_feat)
                    
                    # 限制特征值范围
                    batch_feat = torch.clamp(batch_feat, -1e6, 1e6)
                    
                    # Apply regression head to attended features
                    offsets = self.regression_head(batch_feat)
                    
                    # 检查偏移量
                    if torch.isnan(offsets).any():
                        print(f"NaN detected in offsets at level {l}")
                        offsets = torch.where(torch.isnan(offsets), torch.zeros_like(offsets), offsets)
                    
                    # Apply scaling with safety checks
                    if self.dfl:
                        offsets = self.scale[l](offsets)
                    else:
                        # 添加安全的ReLU激活
                        scaled_offsets = self.scale[l](offsets)
                        # 检查缩放后的值
                        if torch.isnan(scaled_offsets).any():
                            print(f"NaN detected after scaling at level {l}")
                            scaled_offsets = torch.where(torch.isnan(scaled_offsets), 
                                                       torch.zeros_like(scaled_offsets), 
                                                       scaled_offsets)
                        # 应用ReLU并限制最大值
                        offsets = torch.clamp(F.relu(scaled_offsets), 0, 1e6)
                    
                    cur_offsets.append(offsets)
            else:
                # 检查特征
                if torch.isnan(attended_feat).any():
                    print(f"NaN detected in attended feature at level {l}")
                    attended_feat = torch.where(torch.isnan(attended_feat), 
                                              torch.zeros_like(attended_feat), 
                                              attended_feat)
                
                # 限制特征值范围
                attended_feat = torch.clamp(attended_feat, -1e6, 1e6)
                
                # Apply regression head to attended features
                cur_offsets = self.regression_head(attended_feat)
                
                # 检查偏移量
                if torch.isnan(cur_offsets).any():
                    print(f"NaN detected in offsets at level {l}")
                    cur_offsets = torch.where(torch.isnan(cur_offsets), 
                                            torch.zeros_like(cur_offsets), 
                                            cur_offsets)
                
                # Apply scaling with safety checks
                if self.dfl:
                    cur_offsets = self.scale[l](cur_offsets)
                else:
                    # 添加安全的ReLU激活
                    scaled_offsets = self.scale[l](cur_offsets)
                    # 检查缩放后的值
                    if torch.isnan(scaled_offsets).any():
                        print(f"NaN detected after scaling at level {l}")
                        scaled_offsets = torch.where(torch.isnan(scaled_offsets), 
                                                   torch.zeros_like(scaled_offsets), 
                                                   scaled_offsets)
                    # 应用ReLU并限制最大值
                    cur_offsets = torch.clamp(F.relu(scaled_offsets), 0, 1e6)
            
            out_offsets += (cur_offsets,)

        return out_offsets


# 新增一个更稳定的Scale类
class StableScale(nn.Module):
    """A more numerically stable version of the Scale module"""
    def __init__(self, init_value=1.0):
        super(StableScale, self).__init__()
        self.scale = nn.Parameter(torch.FloatTensor([init_value]))
        self.eps = 1e-8  # 防止除以零

    def forward(self, x):
        # 限制scale参数的范围，防止过大或过小的值
        clamped_scale = torch.clamp(self.scale, 0.01, 100.0)
        
        # 应用缩放
        scaled_x = x * clamped_scale
        
        # 检查并处理NaN
        if torch.isnan(scaled_x).any():
            print("NaN detected in StableScale output")
            scaled_x = torch.where(torch.isnan(scaled_x), torch.zeros_like(scaled_x), scaled_x)
            
        return scaled_x