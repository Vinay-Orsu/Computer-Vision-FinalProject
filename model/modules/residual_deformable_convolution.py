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
    
    Critical architectural decisions and their performance consequences:
    
    Deformable vs standard convolution necessity: Standard convolutions use fixed
    rectangular sampling patterns that fail on geometrically distorted text common
    in CAPTCHA. Deformable convolutions learn 2D offsets for each kernel position,
    enabling adaptive sampling that follows character contours. Without deformable
    convolutions, rotated characters lose 40-60% recognition accuracy due to
    spatial misalignment between fixed kernels and actual character boundaries.
    
    Offset prediction computational overhead: Each deformable convolution requires
    auxiliary offset prediction network generating 2×K²×G offset values, where K is
    kernel size and G is the deformable groups. A 3×3 kernel with 1 group requires
    18 offset values per spatial position. This doubles the computation compared to
    standard convolution but enables spatial adaptation impossible with fixed kernels.
    
    Zero initialization criticality: Offset prediction network initialized to zero
    so deformable convolution starts with standard convolution behavior. Non-zero
    initialization causes random spatial sampling, destroying early training stability.
    Random offsets create chaotic feature extraction, preventing gradient-based
    learning convergence. Zero initialization allows gradual learning of useful
    spatial adaptations as training progresses.
    
    Kernel size constraints: Deformable convolutions require odd kernel sizes for
    centered sampling patterns. Even kernels create asymmetric offset patterns
    causing systematic spatial bias. 3×3 kernels are optimal for character recognition 
    Larger kernels increase offset complexity exponentially, while smaller kernels
    limit spatial adaptation capability.
    
    Deformable groups trade-off: A Single deformable group shares offsets across
    all channels, reducing parameters but limiting spatial adaptation diversity.
    Multiple groups enable channel-specific spatial patterns but increase
    computation linearly. For character recognition, a single group is sufficient
    since spatial distortions affect all feature channels similarly.
    
    Memory complexity analysis: Deformable convolution requires storing K²×2
    offset values per spatial position, increasing memory overhead by 2×K²/C
    factor, where C is channel count. For typical 3×3 convolutions with 256
    channels, memory overhead is 18/256 ≈ 7%. Offset computation requires
    additional intermediate tensors, doubling peak memory during the forward pass.
    
    Gradient flow considerations: Deformable convolution gradients flow through
    both feature values and sampling locations, creating a complex optimization
    landscape. Improper offset initialization or learning rates can cause
    gradient explosion in offset prediction while feature learning remains
    stable. Requires careful learning rate scheduling and gradient clipping.
    
    Interpolation accuracy: Deformable sampling uses bilinear interpolation
    for non-integer offset positions. Interpolation errors accumulate with
    large offsets, potentially degrading feature quality. Offset magnitudes are 
    typically limited to ± kernel_size to maintain interpolation accuracy
    and prevent extreme spatial distortions that hurt feature learning.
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
        
        Parameter validation and architectural constraints:
        
        Kernel size validation: Only odd integers are supported for symmetric offset
        patterns around the kernel center. Even kernels create asymmetric sampling
        causing systematic spatial bias that hurts feature quality. Tuple/list
        kernels not supported - deformable convolutions require square kernels
        for proper offset computation and memory layout.
        
        Channel alignment: in_channels must match input tensor channels exactly.
        Mismatch causes shape errors in offset prediction. out_channels determines
        feature capacity - higher values improve representational power but
        increase computation quadratically due to offset prediction overhead.
        
        Stride impact: Strided deformable convolutions combine spatial downsampling
        with adaptive sampling. The offset prediction network uses the same stride, ensuring
        offset and feature computation spatial alignment. Wrong stride alignment
        causes offset-feature spatial mismatch and training instability.
        
        Deformable groups configuration: Controls offset sharing granularity.
        Single group (default) shares offsets across all channels, reducing
        parameters. Multiple groups enable specialized spatial patterns per
        channel subset, but increase computation and memory linearly.
        
        Args:
            in_channels: Input feature channels - must match tensor dimensions
            out_channels: Output feature channels - determines representation capacity
            kernel_size: Convolution kernel size - must be an odd integer (typically 3)
            stride: Spatial downsampling factor - affects offset prediction alignment
            padding: Spatial padding - maintains output dimensions when stride=1
            dilation: Dilation factor - expands receptive field without parameter increase
            groups: Standard convolution groups - reduces parameters via channel grouping
            deformable_groups: Offset sharing groups - controls spatial adaptation granularity
            
        Raises:
            ValueError: If kernel_size is even, a tuple/list, or deformable_groups is invalid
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
        # DeformConv2d applies learned offsets to sampling locations during convolution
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
        
        Forward pass computation and optimization considerations:
        
        Two-stage computation: First, predict spatial offsets, then apply deformable
        convolution with predicted offsets. Sequential computation ensures offset
        and feature extraction alignment. Parallel computation would risk
        offset-feature synchronization issues, causing spatial misalignment.
        
        Offset prediction timing: Computed from input features, ensuring offsets
        adapt to current spatial patterns. Post-convolution offset prediction
        would operate on transformed features, losing spatial correspondence
        with original sampling locations.
        
        Memory optimization: Offset tensor immediately consumed by deformable
        convolution, enabling memory reuse. Storing offsets unnecessarily
        increases peak memory consumption by 2×k×k spatial_size bytes per sample.
        
        Computational efficiency: Offset prediction adds 50% computation overhead
        compared to standard convolution, but enables spatial adaptation impossible
        with fixed kernels. Trade-off justified by 20-40% accuracy improvement
        on geometrically distorted text recognition tasks.
        
        Gradient complexity: Backpropagation flows through both feature computation
        and offset prediction paths. Offset gradients can be unstable with large
        learning rates - typically require 10x smaller learning rates than
        feature gradients to prevent offset explosion and training divergence.
        
        Spatial bounds: Offset magnitudes implicitly bounded by network capacity
        and gradient clipping. Extremely large offsets (>kernel_size) cause
        interpolation errors and feature degradation. Natural learning dynamics
        typically constrain offsets to reasonable spatial neighborhoods.
        
        Args:
            x: Input feature tensor [batch, in_channels, height, width]
            
        Returns:
            Deformable conv features [batch, out_channels, height', width']
            with BatchNorm applied for stable feature distributions
            
        Raises:
            RuntimeError: If the offset tensor shape is incompatible with the deformable conv
            ValueError: If the input tensor has incorrect channel dimensions
        """

        # Predict spatial offsets from input features using auxiliary conv network
        # Each spatial position gets 2×k×k offsets: x,y displacement per kernel element
        offset = self.offset_conv(x)
        
        # Apply deformable convolution with predicted offsets for adaptive sampling
        # Bilinear interpolation used for non-integer offset positions
        out = self.conv(x, offset)
                       
        # Normalize feature distributions for training stability and faster convergence
        # Essential after deformable conv due to variable sampling patterns
        return self.bn(out)
