from typing import Optional, Tuple
from enum import Enum

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# from assignment1 implementations
from .norm import GroupRMSNorm


class AttnQKVPackFormat(Enum):
    QKV = "qkv_packed"
    Q_KV = "q_kv_packed"
    Q_K_V = "q_k_v_packed"


class AttnQKVLayout(Enum):
    BSHD = "bshd"
    SBHD = "sbhd"
    THD = "thd"


class OfflineSlidingWindowAttn(nn.Module):
    """Offline Sliding-Window Attention module
    This is a generalized variant of standard self-attention equipped with the sliding-window trick \
        to make use of spatial locality in language for computational efficiency, \
        with applying other methods to improve stability.
    """
    def __init__(
        self,
        head_dim: int,
        num_q_head: int,
        num_kv_head: int,
        qkv_pack_format: AttnQKVPackFormat = AttnQKVPackFormat.Q_K_V,
        qkv_layout: AttnQKVLayout = AttnQKVLayout.BSHD,
        window_size: Optional[int] = None,
        causal: bool = False,
        softmax_dropout_rate: float = 0.0,
        softmax_dropout_seed: int = 42,
        softmax_scale: Optional[float] = None,
        softmax_cap: Optional[float] = None,
        softmax_temp: float = 1.0,
        softmax_clip_range: Tuple[float, float] = (0., 1.),
        apply_qk_norm: bool = False,
        group_size: Optional[int] = None,
        eps: float = 1e-5,
        init_range: tuple = (-1.0, 1.0),
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        """Initialize Offline Sliding-Window Attention module

        Args:
            head_dim(int): head dimension size
            num_q_head(int): number of query heads
            num_kv_head(int): number of key/value heads
            qkv_pack_format(AttnQKVPackFormat, default = "q_k_v_packed"): qkv packed format
            qkv_layout(AttnQKVLayout, default = "bshd"): qkv shape layout
            window_size(int, default = None): window size
            causal(bool, default = False): if True, then apply causal masking as a prior to only allow unidirectional self-attention, otherwise bidirectional
            softmax_dropout_rate(float, default = 0.0): dropout probability for the softmax probs
            softmax_dropout_seed(int, default = 42): random seed for softmax drooput
            softmax_scale(float, default = None): softmax scale factor, if None, then applying the standard value: 1/鈭歞
            softmax_cap(float, default = None): softmax capping to control the magnitude of the logits, if None, then NO capping is applied
            softmax_temp(float, default = 1.0): softmax temperature to control the sharpness of the distribution, only apply when softmax_cap is None
            softmax_clip_range(float, default = (0.0, 1.0): the range for softmax clipping to prevent the outliers from growing further
            apply_qk_norm(bool, default = False): if True, then apply qk norm
            group_size(int, optional, default = None): group size to split hidden size of query / key for GroupRMSNorm, if None, then set it to `head_dim`, if applying qk norm
            eps(float, default = 1e-5): epsilon for GroupRMSNorm, if applying qk norm
            init_range(tuple, default = (-1.0, 1.0)): the range of the initialization uniform distribution for GroupRMSNorm, if applying qk norm
            init_seed(int, default = 42): initialization seed for GroupRMSNorm, if applying qk norm
            dtype(torch.dtype, default = torch.float32): parameter dtype for GroupRMSNorm, if applying qk norm
            device(str, default = "cpu"): parameter device for GroupRMSNorm, if applying qk norm
        """
        super().__init__()
        self.head_dim = head_dim
        self.num_q_head = num_q_head
        self.num_kv_head = num_kv_head
        self.qkv_pack_format = qkv_pack_format
        self.qkv_layout = qkv_layout
        self.window_size = window_size
        self.causal = causal
        self.softmax_dropout_rate = softmax_dropout_rate
        self.softmax_dropout_seed = softmax_dropout_seed
        self.softmax_scale = softmax_scale
        self.softmax_cap = softmax_cap
        self.softmax_temp = softmax_temp
        self.softmax_clip_range = softmax_clip_range
        self.apply_qk_norm = apply_qk_norm
        self.eps = eps
        self.init_range = init_range
        self.init_seed = init_seed
        self.dtype = dtype
        self.device = device

        if apply_qk_norm:
            self.group_size = group_size if group_size is not None else head_dim
            self.q_gnorm = GroupRMSNorm(
                hidden_size=self.num_q_head * self.head_dim,
                group_size=self.group_size,
                eps=self.eps,
                init_range=self.init_range,
                init_seed=self.init_seed,
                dtype=self.dtype,
                device=self.device
            )
            self.k_gnorm = GroupRMSNorm(
                hidden_size=self.num_kv_head * self.head_dim,
                group_size=self.group_size,
                eps=self.eps,
                init_range=self.init_range,
                init_seed=self.init_seed,
                dtype=self.dtype,
                device=self.device
            )
        else:
            self.group_size = head_dim
            self.q_gnorm = None
            self.k_gnorm = None
        self.reset_parameters()

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """The forward pass of Offline Sliding-Window Attention module

        Args:
            q(torch.Tensor): query tensor, or query-key-value packed tensor if the qkv_pack_format is "qkv_packed"
            k(Optional[torch.Tensor], default = None): key tensor, or key-value packed tensor if the qkv_pack_format is "q_kv_packed", or None if qkv_pack_format is "qkv_packed"
            v(Optional[torch.Tensor], default = None): value tensor if the qkv_pack_format is "q_k_v_packed", otherwise None
            cu_seqlens_q(Optional[torch.Tensor], default = None): cumulative sequence lengths for query tensor, with shape: [batch_size + 1, ]
            cu_seqlens_k(Optional[torch.Tensor], default = None): cumulative sequence lengths for key tensor, with shape: [batch_size + 1, ]
        Returns:
            torch.Tensor: output tensor o, with the same shape as q
        """
        q_unpack,k_unpack,v_unpack = self.unpack(q,k,v)


        if self.qkv_layout == AttnQKVLayout.BSHD:
            q_bshd, k_bshd, v_bshd = q_unpack, k_unpack, v_unpack
        elif self.qkv_layout == AttnQKVLayout.SBHD:
            q_bshd = q_unpack.transpose(0, 1)
            k_bshd = k_unpack.transpose(0, 1)
            v_bshd = v_unpack.transpose(0, 1)
        elif self.qkv_layout == AttnQKVLayout.THD:
            q_bshd = self.pad_thd_to_bshd(q_unpack, cu_seqlens_q)
            k_bshd = self.pad_thd_to_bshd(k_unpack, cu_seqlens_k)
            v_bshd = self.pad_thd_to_bshd(v_unpack, cu_seqlens_k)
        else:
            raise ValueError(f"Unsupported layout: {self.qkv_layout}")


        if self.apply_qk_norm and self.q_gnorm is not None:
            B, S_q, H_q, D = q_bshd.shape
            _, S_k, H_k, _ = k_bshd.shape
            # Reshape 鎴?[B, S, H*D] 浼犲叆 GroupRMSNorm
            q_norm = self.q_gnorm(q_bshd.reshape(B, S_q, H_q * D)).reshape(B, S_q, H_q, D)
            k_norm = self.k_gnorm(k_bshd.reshape(B, S_k, H_k * D)).reshape(B, S_k, H_k, D)
        else:
            q_norm = q_bshd
            k_norm = k_bshd


        q_attn = q_norm.transpose(1, 2)  # [B, H_q, S_q, D]
        k_attn = k_norm.transpose(1, 2)  # [B, H_kv, S_k, D]
        v_attn = v_bshd.transpose(1, 2)  # [B, H_kv, S_k, D]
        #GQA / MQA 閲嶅瀵归綈 K, V 鐨?Head 鏁?(鍦?dim=1 鐨?Head 缁村害閲嶅)
        if self.num_q_head != self.num_kv_head:
            repeat_factor = self.num_q_head // self.num_kv_head
            k_attn = k_attn.repeat_interleave(repeat_factor, dim=1)
            v_attn = v_attn.repeat_interleave(repeat_factor, dim=1)
        scale = self.softmax_scale if self.softmax_scale is not None else (self.head_dim ** -0.5)
        qk_scores = scale * torch.matmul(q_attn, k_attn.transpose(-2, -1))
        if self.softmax_cap is None:
            qk_scores = qk_scores / self.softmax_temp
        else:
            qk_scores = self.softmax_cap * torch.tanh(qk_scores / self.softmax_cap)

        attn_mask = self.build_attn_mask(
            qk_scores.shape[-2],
            qk_scores.shape[-1],
            qk_scores.device,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
        )
        min_value = torch.finfo(qk_scores.dtype).min
        qk_scores = qk_scores.masked_fill(~attn_mask, min_value)

        attn_weights = torch.softmax(qk_scores, dim=-1)
        attn_weights = attn_weights.masked_fill(~attn_mask, 0.0)
        clip_min, clip_max = self.softmax_clip_range
        attn_weights = torch.clamp(
            (clip_max - clip_min) * attn_weights + clip_min,
            min=0.0,
            max=1.0,
        )
        attn_weights = attn_weights.masked_fill(~attn_mask, 0.0)
        if self.softmax_dropout_rate > 0.0:
            torch.manual_seed(self.softmax_dropout_seed)
            attn_weights = F.dropout(
                attn_weights,
                p=self.softmax_dropout_rate,
                training=True,
            )
            attn_weights = attn_weights.masked_fill(~attn_mask, 0.0)

        output_bshd = torch.matmul(attn_weights, v_attn).transpose(1, 2)

        # 杩斿洖鍓嶈繕鍘熻緭鍏?
        if self.qkv_layout == AttnQKVLayout.BSHD:
            return output_bshd
        elif self.qkv_layout == AttnQKVLayout.SBHD:
            return output_bshd.transpose(0, 1)  # [S_q, B, H_q, D]
        elif self.qkv_layout == AttnQKVLayout.THD:
            return self.unpad_bshd_to_thd(output_bshd, cu_seqlens_q)  # [total_seq_len_q, H_q, D]


    def reset_parameters(self):
        """Initialize the optional q, k norm parameters of Offline Sliding-Window Attention module"""
        if self.apply_qk_norm:
            if self.q_gnorm is not None:
                self.q_gnorm.reset_parameters()
            if self.k_gnorm is not None:
                self.k_gnorm.reset_parameters()

    def unpack(self, q: torch.Tensor, k: Optional[torch.Tensor], v: Optional[torch.Tensor]):
        head_dim_idx = 2 if self.qkv_layout in (AttnQKVLayout.BSHD, AttnQKVLayout.SBHD) else 1

        if self.qkv_pack_format == AttnQKVPackFormat.Q_K_V:
            return q, k, v

        elif self.qkv_pack_format == AttnQKVPackFormat.Q_KV:
            # 鎸?[num_kv_head, num_kv_head] 鍒囧垎 k
            k_real, v_real = torch.split(
                k,
                [self.num_kv_head, self.num_kv_head],
                dim=head_dim_idx
            )
            return q, k_real, v_real

        elif self.qkv_pack_format == AttnQKVPackFormat.QKV:
            # 鎸?[num_q_head, num_kv_head, num_kv_head] 鍒囧垎 q
            q_real, k_real, v_real = torch.split(
                q,
                [self.num_q_head, self.num_kv_head, self.num_kv_head],
                dim=head_dim_idx
            )
            return q_real, k_real, v_real

        else:
            raise ValueError(f"Unknown pack format: {self.qkv_pack_format}")

    def build_attn_mask(
        self,
        max_seqlen_q: int,
        max_seqlen_k: int,
        device: torch.device,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build a bottom-right aligned causal/sliding-window mask.

        Returns a boolean tensor with shape [B, 1, Sq, Skv].
        True means the query position can attend to the key position.
        """
        if self.qkv_layout == AttnQKVLayout.THD:
            if cu_seqlens_q is None or cu_seqlens_k is None:
                raise ValueError("THD layout requires cu_seqlens_q and cu_seqlens_k")
            seqlens_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
            seqlens_k = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
        else:
            seqlens_q = torch.full((1,), max_seqlen_q, dtype=torch.long, device=device)
            seqlens_k = torch.full((1,), max_seqlen_k, dtype=torch.long, device=device)

        q_idx = torch.arange(max_seqlen_q, device=device).view(1, max_seqlen_q, 1)
        k_idx = torch.arange(max_seqlen_k, device=device).view(1, 1, max_seqlen_k)

        q_len = seqlens_q.to(device=device).view(-1, 1, 1)
        k_len = seqlens_k.to(device=device).view(-1, 1, 1)

        valid_q = q_idx < q_len
        valid_k = k_idx < k_len

        q_pos = q_idx + torch.clamp(k_len - q_len, min=0)
        k_pos = k_idx + torch.clamp(q_len - k_len, min=0)

        mask = valid_q & valid_k
        if self.causal:
            mask = mask & (k_pos <= q_pos)
        if self.window_size is not None:
            mask = mask & ((q_pos - k_pos).abs() <= self.window_size)

        return mask.unsqueeze(1)

    def pad_thd_to_bshd(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """灏?THD [total_seq_len, H, D] 鎸?cu_seqlens 琛ラ綈濉厖涓?BSHD [B, max_S, H, D]"""
        batch_size = cu_seqlens.shape[0] - 1
        seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seq_len = int(seqlens.max().item())
        _, num_heads, head_dim = x.shape

        bshd = torch.zeros(
            (batch_size, max_seq_len, num_heads, head_dim),
            dtype=x.dtype,
            device=x.device
        )
        for i in range(batch_size):
            start, end = cu_seqlens[i], cu_seqlens[i + 1]
            seq_len = end - start
            if seq_len > 0:
                bshd[i, :seq_len] = x[start:end]
        return bshd

    def unpad_bshd_to_thd(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        """灏?BSHD [B, max_S, H, D] 鍘嬬缉杩樺師涓?THD [total_seq_len, H, D]"""
        batch_size = cu_seqlens.shape[0] - 1
        total_seq_len = int(cu_seqlens[-1].item())
        _, _, num_heads, head_dim = x.shape

        thd = torch.empty(
            (total_seq_len, num_heads, head_dim),
            dtype=x.dtype,
            device=x.device
        )
        for i in range(batch_size):
            start, end = cu_seqlens[i], cu_seqlens[i + 1]
            seq_len = end - start
            if seq_len > 0:
                thd[start:end] = x[i, :seq_len]
        return thd


class OnlineSlidingWindowAttn(OfflineSlidingWindowAttn):
    """Online Sliding-Window Attention module
    This is a online version of Offline Sliding-Window Attention module \
        which only apply attention on a block of q, k, v in "bshd" layout and "q_k_v_packed" format \
            and update the global o with the local block of o using lse
    """
    def __init__(
        self,
        seqlen_q: int,
        seqlen_kv: int,
        block_size_q: int,
        block_size_kv: int,
        head_dim: int,
        num_q_head: int,
        num_kv_head: int,
        window_size: Optional[int] = None,
        causal: bool = False,
        softmax_scale: Optional[float] = None,
        softmax_cap: Optional[float] = None,
        softmax_temp: float = 1.0,
        apply_qk_norm: bool = False,
        group_size: Optional[int] = None,
        eps: float = 1e-5,
        init_range: tuple = (-1.0, 1.0),
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        """Initialize Online Sliding-Window Attention module

        Args:
            seqlen_q(int): the sequence length of q
            seqlen_kv(int): the sequence length of kv
            block_size_q(int): the block size of q
            block_size_kv(int): the block size of kv
            head_dim(int): head dimension size
            num_q_head(int): number of query heads
            num_kv_head(int): number of key/value heads
            window_size(int, default = None): window size
            causal(bool, default = False): if True, then apply causal masking as a prior to only allow unidirectional self-attention, otherwise bidirectional
            softmax_scale(float, default = None): softmax scale factor, if None, then applying the standard value: 1/鈭歞
            softmax_cap(float, default = None): softmax capping to control the magnitude of the logits, if None, then NO capping is applied
            softmax_temp(float, default = 1.0): softmax temperature to control the sharpness of the distribution, only apply when softmax_cap is None
            apply_qk_norm(bool, default = False): if True, then apply qk norm
            group_size(int, optional, default = None): group size to split hidden size of query / key for GroupRMSNorm, if None, then set it to `head_dim`, if applying qk norm
            eps(float, default = 1e-5): epsilon for GroupRMSNorm, if applying qk norm
            init_range(tuple, default = (-1.0, 1.0)): the range of the initialization uniform distribution for GroupRMSNorm, if applying qk norm
            init_seed(int, default = 42): initialization seed for GroupRMSNorm, if applying qk norm
            dtype(torch.dtype, default = torch.float32): parameter dtype for GroupRMSNorm, if applying qk norm
            device(str, default = "cpu"): parameter device for GroupRMSNorm, if applying qk norm
        """
        super().__init__(
            head_dim=head_dim,
            num_q_head=num_q_head,
            num_kv_head=num_kv_head,
            qkv_pack_format=AttnQKVPackFormat.Q_K_V,
            qkv_layout=AttnQKVLayout.BSHD,
            window_size=window_size,
            causal=causal,
            softmax_scale=softmax_scale,
            softmax_cap=softmax_cap,
            softmax_temp=softmax_temp,
            apply_qk_norm=apply_qk_norm,
            group_size=group_size,
            eps=eps,
            init_range=init_range,
            init_seed=init_seed,
            dtype=dtype,
            device=device,
        )
        self.seqlen_q = seqlen_q
        self.seqlen_kv = seqlen_kv
        self.block_size_q = block_size_q
        self.block_size_kv = block_size_kv
        self.num_q_block = (seqlen_q + block_size_q - 1) // block_size_q
        self.num_kv_block = (seqlen_kv + block_size_kv - 1) // block_size_kv

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        global_o: torch.Tensor,
        global_lse: torch.Tensor,
        block_idx_q: int,
        block_idx_kv: int,
    ) -> None:
        """The forward pass of Offline Sliding-Window Attention module

        Args:
            q(torch.Tensor): query tensor, with shape: [batch_size, block_size_q, num_q_head, head_dim]
            k(torch.Tensor): key tensor, with shape: [batch_size, block_size_kv, num_kv_head, head_dim]
            v(torch.Tensor): value tensor, with shape: [batch_size, block_size_kv, num_kv_head, head_dim]
            global_o(torch.Tensor): global output tensor to be updated inplace, with shape: [batch_size, seqlen_q, num_q_head, head_dim]
            global_lse(torch.Tensor): global lse tensor to be updated inplace, with shape: [batch_size, num_q_head, seqlen_q]
            block_idx_q(int): the block index of q
            block_idx_kv(int): the block index of kv
        """
        q_bshd, k_bshd, v_bshd = q, k, v

        if self.apply_qk_norm and self.q_gnorm is not None:
            B, S_q, H_q, D = q_bshd.shape
            _, S_k, H_k, _ = k_bshd.shape
            q_norm = self.q_gnorm(q_bshd.reshape(B, S_q, H_q * D)).reshape(B, S_q, H_q, D)
            k_norm = self.k_gnorm(k_bshd.reshape(B, S_k, H_k * D)).reshape(B, S_k, H_k, D)
        else:
            q_norm = q_bshd
            k_norm = k_bshd

        q_attn = q_norm.transpose(1, 2)
        k_attn = k_norm.transpose(1, 2)
        v_attn = v_bshd.transpose(1, 2)
        if self.num_q_head != self.num_kv_head:
            repeat_factor = self.num_q_head // self.num_kv_head
            k_attn = k_attn.repeat_interleave(repeat_factor, dim=1)
            v_attn = v_attn.repeat_interleave(repeat_factor, dim=1)

        scale = self.softmax_scale if self.softmax_scale is not None else (self.head_dim ** -0.5)
        qk_scores = scale * torch.matmul(
            q_attn.to(torch.float32),
            k_attn.transpose(-2, -1).to(torch.float32),
        )
        if self.softmax_cap is None:
            qk_scores = qk_scores / self.softmax_temp
        else:
            qk_scores = self.softmax_cap * torch.tanh(qk_scores / self.softmax_cap)

        attn_mask = self.build_online_attn_mask(block_idx_q, block_idx_kv, qk_scores.device)
        qk_scores = qk_scores.masked_fill(~attn_mask, float("-inf"))

        local_lse = torch.logsumexp(qk_scores, dim=-1)
        local_weights = torch.exp(qk_scores - local_lse.unsqueeze(-1))
        local_weights = torch.where(
            torch.isfinite(local_lse).unsqueeze(-1),
            local_weights,
            torch.zeros_like(local_weights),
        )
        local_o = torch.matmul(local_weights, v_attn.to(torch.float32))

        q_start = block_idx_q * self.block_size_q
        q_end = min(q_start + self.block_size_q, self.seqlen_q)
        valid_q_len = q_end - q_start
        if valid_q_len <= 0:
            return None

        local_lse = local_lse[..., :valid_q_len]
        local_o = local_o[..., :valid_q_len, :]
        old_lse = global_lse[..., q_start:q_end]
        old_o = global_o[:, q_start:q_end, :, :].transpose(1, 2).to(torch.float32)

        new_lse = torch.logaddexp(old_lse, local_lse)
        old_scale = torch.where(
            torch.isfinite(new_lse),
            torch.exp(old_lse - new_lse),
            torch.ones_like(new_lse),
        )
        local_scale = torch.where(
            torch.isfinite(new_lse),
            torch.exp(local_lse - new_lse),
            torch.zeros_like(new_lse),
        )
        new_o = old_scale.unsqueeze(-1) * old_o + local_scale.unsqueeze(-1) * local_o

        global_lse[..., q_start:q_end].copy_(new_lse)
        global_o[:, q_start:q_end, :, :].copy_(new_o.transpose(1, 2).to(global_o.dtype))
        return None

    def build_online_attn_mask(
        self,
        block_idx_q: int,
        block_idx_kv: int,
        device: torch.device,
    ) -> torch.Tensor:
        q_start = block_idx_q * self.block_size_q
        k_start = block_idx_kv * self.block_size_kv
        q_idx = q_start + torch.arange(self.block_size_q, device=device).view(1, self.block_size_q, 1)
        k_idx = k_start + torch.arange(self.block_size_kv, device=device).view(1, 1, self.block_size_kv)

        valid_q = q_idx < self.seqlen_q
        valid_k = k_idx < self.seqlen_kv
        q_pos = q_idx + max(self.seqlen_kv - self.seqlen_q, 0)
        k_pos = k_idx + max(self.seqlen_q - self.seqlen_kv, 0)

        mask = valid_q & valid_k
        if self.causal:
            mask = mask & (k_pos <= q_pos)
        if self.window_size is not None:
            mask = mask & ((q_pos - k_pos).abs() <= self.window_size)

        return mask.unsqueeze(1)
