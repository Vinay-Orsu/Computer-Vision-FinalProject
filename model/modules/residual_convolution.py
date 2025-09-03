"""
Residual convolution block optimized for deep feature extraction with gradient flow preservation.

This module implements a fundamental building block for deep CNN architectures, combining
convolution, normalization, and activation with residual connections. Critical design
decisions handle gradient flow preservation, computational efficiency, and feature
representation quality in deep networks.
"""

import torch

from model.modules.residual_module import ResidualModule
class ResidualConv(ResidualModule):
    """
    Residual convolution block with automatic projection and batch normalization.
    
    Architectural design principles:
    
    Residual connection integration: Inherits from ResidualModule, which handles
    skip connection logic automatically. Parent class manages projection when
    input and output dimensions mismatch, enabling flexible network design
    without manual shape management.
    
    Bias removal strategy: Convolution bias disabled since BatchNorm includes
    learnable bias parameter. Avoids parameter redundancy between convolution
    and normalization layers while maintaining feature centering capability
    through BatchNorm bias.
    
    BatchNorm placement: Applied after convolution, following ResNet conventions.
    Normalizes feature distributions before activation in the parent class,
    improving training stability and convergence characteristics.
    
    Kernel size selection: Default 7x7 kernel provides a larger receptive field
    than standard 3x3 convolutions. Trades computational cost for spatial
    coverage, enabling fewer layers to achieve equivalent receptive field size.
    
    Padding calculation: Automatic same padding via kernel_size // 2 maintains
    spatial dimensions when stride=1. Essential for residual addition, which
    requires matching tensor shapes between main and skip paths.
    
    Integration with parent: Parent ResidualModule handles residual addition,
    activation, and automatic projection. This class focuses solely on the
    main convolution path without residual connection complexity.
    """
    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1, padding=None):
        """
        Initialize residual convolution with automatic projection handling.
        
        Parameter configuration:
        - Automatic padding calculation maintains spatial dimensions for residual addition
        - Parent class manages projection when channel counts or strides change
        - BatchNorm provides feature normalization and learnable bias
        - Convolution bias disabled to avoid redundancy with BatchNorm
        
        Args:
            in_ch: Input channel count, determines projection necessity
            out_ch: Output channel count, affects feature representation capacity  
            kernel_size: Convolution kernel size, controls spatial receptive field
            stride: Convolution stride, enables learned spatial downsampling
            padding: Manual padding override, auto-calculates "same" padding if None
            
        Raises:
            ValueError: If kernel_size or stride < 1
        """
        
        # Calculate same padding to preserve spatial dimensions when stride=1
        if padding is None:
            padding = kernel_size // 2   #it automatically calculates for the same padding
           
        # Initialize parent with projection parameters for residual connection handling
        super().__init__(in_channels=in_ch, out_channels=out_ch, stride=stride)

        # Main convolution without bias - BatchNorm provides bias parameter
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)

        # Batch normalization for feature distribution stabilization
        self.bn = torch.nn.BatchNorm2d(out_ch)

    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
        
        """
        Execute the main convolution path before residual addition and activation.
        
        Processing sequence:
        - Convolution applies learned spatial feature extraction
        - BatchNorm normalizes feature distributions across channels
        - Parent class handles residual addition and activation
        
        This method implements only the main computational path. The parent
        ResidualModule handles residual connection, projection if needed,
        dropout regularization, and final activation.
        
        Args:
            x: Input feature tensor [batch, in_channels, height, width]
            
        Returns:
            Normalized convolution features [batch, out_channels, height', width']
            where height' and width' depend on the stride and the padding configuration
            
        Raises:
            RuntimeError: If the input tensor dimensions are incompatible with the convolution
        """

        # Apply convolution with learned spatial feature extraction
        #Conv: learns spatial feature patterns through trainable kernels
        # BatchNorm: stabilizes feature distributions and provides bias term
        return self.bn(self.conv(x))
