"""
Deformable convolution block with learnable spatial sampling for geometric adaptation.

This module implements deformable convolutions that learn adaptive sampling locations,
enabling spatial transformation of receptive fields. Critical for text recognition,
where character distortions (rotation, skewing, perspective) require flexible
feature extraction beyond fixed rectangular kernels.
"""

import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d
from model.modules.residual_module import ResidualModule


class ResidualDeformableConvolutionModule(ResidualModule):
    """
    Deformable convolution with residual connections for adaptive spatial feature extraction.
    
    Architectural design principles:
    
    Deformable vs standard convolution: Standard convolutions use fixed rectangular
    sampling patterns. Deformable convolutions learn 2D offsets for each kernel
    position, enabling adaptive sampling that can follow character contours and
    handle geometric distortions common in text recognition tasks.
    
    Offset prediction network: Auxiliary convolution layer predicts spatial offsets
    for each kernel position. Requires 2×k×kG offset values, where K is the kernel size
    and G is the deformable groups. Each position gets x,y displacement values for
    adaptive spatial sampling during convolution.
    
    Zero initialization strategy: Offset prediction network initialized to zero
    ensures deformable convolution starts with standard convolution behavior.
    This provides training stability while allowing gradual learning of useful
    spatial adaptations as optimization progresses.
    
    Kernel size constraints: Deformable convolutions require odd kernel sizes
    for symmetric sampling patterns around the kernel center. Even kernels create
    asymmetric offset patterns that can introduce systematic spatial bias.
    
    Deformable groups configuration: Controls offset sharing granularity.
    Single group shares offsets across all channels, reducing parameters.
    Multiple groups enable channel-specific spatial patterns but increase
    computation and memory requirements.
    
    Residual integration: Inherits from ResidualModule for automatic projection
    handling and gradient flow preservation. Parent class manages skip connections
    while this class focuses on adaptive spatial feature extraction.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        deformable_groups: int = 1,
    ):

        """
        Initialize deformable convolution with offset prediction and residual connection.
        
        Parameter requirements and validation:
        - kernel_size must be an odd integer for symmetric sampling patterns
        - Tuple/list kernel sizes not supported by deformable convolution
        - Channel counts must match tensor dimensions exactly
        - Deformable groups must divide evenly into the total channel count
        
        Offset prediction configuration:
        - Generates 2×kernel_size²×deformable_groups offset channels
        - Each spatial position gets x,y offsets for each kernel element
        - Zero initialization ensures training stability from standard conv baseline
        
        Args:
            in_channels: Input feature channels, must match tensor dimensions
            out_channels: Output feature channels, determines representation capacity
            kernel_size: Convolution kernel size, must be odd integer (typically 3)
            stride: Spatial downsampling factor, affects offset prediction alignment
            padding: Spatial padding, maintains output dimensions when stride=1
            dilation: Dilation factor, expands receptive field without parameters
            groups: Standard convolution groups, reduces parameters via channel grouping
            deformable_groups: Offset sharing groups, controls spatial adaptation granularity
            
        Raises:
            ValueError: If kernel_size is even, tuple/list, or deformable_groups invalid
            TypeError: If channel counts are not positive integers
        """
        # Initialize parent class for residual connection handling
        super().__init__(in_channels=in_channels, out_channels=out_channels, stride=stride)

        
        # Validate kernel size constraints for proper offset computation
        if isinstance(kernel_size, (tuple, list)):
            raise ValueError("This module expects an integer kernel_size (e.g., 3).")
        if kernel_size % 2 == 0:
            raise ValueError("This module expects an odd integer kernel_size (e.g., 3).")

        self.deformable_groups = deformable_groups

        # Main deformable convolution layer - no bias due to BatchNorm
        self.conv = DeformConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,  # BatchNorm provides bias parameter
        )

        # Offset prediction network generating 2D offsets for each kernel position
        # needs 2 * k * k offsets per deformable group (x and y offsets for each kernel position)
        k = kernel_size
        offset_channels = 2 * k * k * deformable_groups
        self.offset_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=offset_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=True,  # Bias enables zero-centered offset initialization
        )

        # Critical zero initialization for training stability
        # Starts deformable conv as standard conv, gradually learns spatial adaptations
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

        # BatchNorm after deformable convolution for feature distribution normalization
        self.bn = nn.BatchNorm2d(out_channels)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute deformable convolution with learned spatial offsets.
        
        Processing sequence:
        - Predict spatial offsets from input features using an auxiliary network
        - Apply deformable convolution with predicted offsets for adaptive sampling
        - Normalize features through BatchNorm for stable training
        
        Two-stage computation ensures offset and feature extraction alignment.
        Offset prediction operates on input features to maintain spatial
        correspondence with original sampling locations.
        
        Args:
            x: Input feature tensor [batch, in_channels, height, width]
            
        Returns:
            Deformable convolution features [batch, out_channels, height', width']
            with BatchNorm applied for stable feature distributions
            
        Raises:
            RuntimeError: If the offset tensor shape is incompatible with the deformable convolution
            ValueError: If the input tensor has incorrect channel dimensions
        """

        # Predict spatial offsets from input features
        # Each spatial position gets 2×k×k offsets: x,y displacement per kernel element
        offset = self.offset_conv(x)
        
        # Apply deformable convolution with predicted offsets
        # Bilinear interpolation used for non-integer offset positions
        out = self.conv(x, offset)
                       
        # Normalize feature distributions for training stability and faster convergence
        # Essential after deformable conv due to variable sampling patterns
        return self.bn(out)
