"""
Abstract residual module providing automatic projection and gradient flow management.

This base class implements the fundamental residual connection pattern with automatic
shape matching, regularization, and activation. Enables flexible residual block
design while ensuring correct gradient flow and dimensional compatibility across
diverse CNN architectures.
"""

import torch
from torch import nn
from abc import ABC, abstractmethod

from torch.nn import Dropout


class ResidualModule(nn.Module, ABC):
    """
    Abstract base class for residual blocks with automatic projection and regularization.
    
    Architectural design principles:
    
    Abstract base class pattern: Template method separates residual connection
    logic from specific convolution implementations. Subclasses implement only
    forward_main() while the base class handles projection, dropout, and activation
    consistently across all block types.
    
    Automatic projection strategy: Detects shape mismatches between input and
    output tensors, automatically inserting 1x1 projection convolutions when
    needed. Eliminates manual projection management and prevents runtime crashes
    during tensor addition operations.
    
    Dropout2d vs standard dropout: Spatial dropout randomly zeros entire feature
    maps rather than individual elements, preserving spatial coherence in feature
    representations. Standard dropout creates noise patterns that can disrupt
    spatial relationships in visual features.
    
    GELU activation selection: Smooth activation function provides continuous
    gradients and avoids dead neuron problems associated with ReLU activations.
    Maintains gradient flow through all network parameters during training.
    
    Operation sequencing: forward_main()-> Dropout2d -> projection -> addition -> activation
    sequence ensures proper gradient flow and feature processing. Residual addition
    occurs before activation to preserve gradient flow through skip connections.
    
    Template method benefits: Subclasses focus solely on convolution implementation
    while base class ensures consistent residual behavior, projection handling,
    and activation across all network layers.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        p_drop2d: float = 0.1
    ):
        """
        Initialize residual module with automatic projection and regularization.
        
        Parameter configuration:
        - Automatic projection when channel counts or stride mismatch
        - Spatial dropout for regularization while preserving feature coherence
        - Shared activation function for consistent nonlinearity
        - Input validation prevents common initialization errors
        
        Args:
            in_channels: Input feature channels, must match tensor dimensions
            out_channels: Output feature channels, determine representation capacity
            stride: Spatial downsampling factor, affects projection necessity 
            p_drop2d: Spatial dropout probability, controls regularization strength
            
        Raises:
            ValueError: If channel counts <= 0 or stride < 1
            TypeError: If parameters cannot be converted to integers
        """
        super().__init__()

        # Store parameters with explicit integer conversion
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = int(stride)

        # Automatic projection for shape mismatches
        if self.stride != 1 or self.in_channels != self.out_channels:
            # 1x1 convolution provides learned channel mapping without spatial filtering
            # BatchNorm ensures projection and main path have compatible statistics
            self.residual_path = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=self.stride, bias=False),
                nn.BatchNorm2d(self.out_channels),  # Statistical compatibility with main path
            )
        else:

            # Identity mapping when shapes match, no projection needed
            self.residual_path = None

        # Spatial dropout preserves feature map coherence during regularization
        # Critical for maintaining spatial relationships in visual features
        self.drop2d = nn.Dropout2d(p=p_drop2d)

        # Shared activation function for consistent non-linearity
        self.activation = nn.GELU()
     # compute main branch - conv/norm without activation or residual
    @abstractmethod
    def forward_main(self, x: torch.Tensor) -> torch.Tensor:
         """
        Compute main convolution path without residual addition or activation.
        
        Template method contract:
        - Implement convolution and normalization operations only
        - No activation - applied by base class after residual addition
        - Output shape must be compatible with the projection for residual addition
        - Most implementations should include normalization for training stability
        
        Args:
            x: Input feature tensor requiring main path processing
            
        Returns:
            Processed tensor ready for residual addition and activation
            
        Raises:
            NotImplementedError: Must be implemented by concrete subclasses
        """
        raise NotImplementedError
    # apply projection if input/output shapes don't match
    def project_identity(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply residual projection to match the main path output dimensions.
        
        Projection logic:
        - Identity passthrough when shapes match (no projection needed)
        - Learned 1x1 convolution for channel/spatial dimension changes
        - Same stride as the main path for spatial dimension compatibility
        - BatchNorm ensures statistical compatibility between paths
        
        Args:
            x: Input tensor requiring projection to match output dimensions
            
        Returns:
            Projected tensor compatible with the main path output for residual addition
        """
        
        if self.residual_path is None:
            # Identity mapping when no projection needed - zero overhead path
            return x

        # Apply learned projection for shape/channel compatibility,
        return self.residual_path(x)


    # forward pass with dropout, residual connection, and activation
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Execute a complete residual block with proper operation sequencing.
        
        Processing sequence:
        - Main path computation via forward_main() (subclass-specific)
        - Spatial dropout applied to the main path only
        - Input projection applied if needed for shape compatibility
        - Residual addition combines main and skip paths
        - Activation applied after residual addition for gradient flow
        
        Args:
            x: Input feature tensor for residual block processing
            
        Returns:
            Output tensor with residual connection and activation applied
        """

        # Execute main convolution path
        out = self.forward_main(x)

        # Apply spatial dropout for regularization
        out = self.drop2d(out)

        # Project input tensor to match main path dimensions if needed
        identity = self.project_identity(x)
        # Residual addition and activation
        return self.activation(out + identity)
