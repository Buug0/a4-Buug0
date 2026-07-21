import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupRMSNorm(nn.Module):
    """Group RMS Norm module
    This is a variant of RMS Norm that \
        evenly splits the hidden dimension into groups, and \
        applies root-mean-square normalization with \
            learnable scaling transformation on each i-th group individually.
    """
    
    def __init__(self, 
        hidden_size: int, 
        group_size: int,
        eps: float = 1e-5,
        init_range: tuple = (-1.0, 1.0),
        init_seed: int = 42,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        """Initialize Group RMS Norm module
        
        Args:
            hidden_size(int): hidden dimension size
            group_size(int): group size
            eps(float, default = 1e-5): epsilon
            init_range(tuple, default = (-1.0, 1.0)): the range of the uniform distribution to initialize learnable scaling parameters
            init_seed(int, default = 42): seed for the initialization
            dtype(torch.dtype, default = torch.float32): parameter dtype
            device(str, default = "cpu"): parameter device
        """
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})")
        
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.eps = eps
        self.init_seed = init_seed
        self.init_range = init_range  
        self.dtype = dtype  
        self.device = device  
        #print("in init function",init_range)

        self.weight = torch.nn.Parameter(
            torch.empty(
                (1, 1, self.num_groups, self.group_size),
                dtype=self.dtype,
                device=self.device,
            )
        )

        self.reset_parameters()
        
        
        
    def forward(self, input : torch.Tensor) -> torch.Tensor:
        """The forward pass for Group RMS Norm module

        Args:
            input(torch.Tensor): input tensor, with shape: [batch_size, seq_len, hidden_size]
            
        Returns:
            output(torch.Tensor): normalized output tensor, with shape: [batch_size, seq_len, hidden_size]
        """
        # print("input is ",input)
        original_dtype = input.dtype
        original_device = input.device
        x = input.to(torch.float32)
        weight_f32 = self.weight.to(torch.float32)
        batch_size, seq_len, hidden_size = x.shape

        if hidden_size % self.group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({self.group_size})")
        
        #print(self.weight)
        #print(self.init_seed)
        #self.reset_parameters()
        #print(self.weight)

        x_reshaped = x.reshape(batch_size, seq_len, self.num_groups, self.group_size)
        # weight_f32 = weight_f32.reshape(1,1,self.num_groups,self.group_size)
        rms = torch.sqrt(torch.mean(x_reshaped ** 2, dim=-1, keepdim=True) + self.eps)
        x_normalized = x_reshaped / rms
        # x_normalized = x_normalized.reshape(batch_size, seq_len, hidden_size)
        x_scaled = x_normalized * weight_f32
        output = x_scaled.reshape(batch_size, seq_len, hidden_size)
        output = output.to(dtype=original_dtype, device=original_device)

        return output
        




    def reset_parameters(self) -> None:
        """Initialize learnable scaling parameters for Group RMS Norm from a uniform distribution"""
        torch.manual_seed(self.init_seed)
        nn.init.uniform_(
            self.weight,
            self.init_range[0],
            self.init_range[1]
        )

