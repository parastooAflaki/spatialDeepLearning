import math
from typing import List

import torch
from ray_utils import RayBundle
from pytorch3d.renderer.cameras import CamerasBase


# Sampler which implements stratified (uniform) point sampling along rays
class StratifiedRaysampler(torch.nn.Module):
    def __init__(
        self,
        cfg
    ):
        super().__init__()

        self.n_pts_per_ray = cfg.n_pts_per_ray
        self.min_depth = cfg.min_depth
        self.max_depth = cfg.max_depth

    def forward(self, ray_bundle):
        # TODO (Q1.4): Compute z values for self.n_pts_per_ray points uniformly sampled between [near, far]
        z_vals = torch.linspace(
            self.min_depth, 
            self.max_depth, 
            self.n_pts_per_ray, 
            device=ray_bundle.origins.device
        )  # shape: [n_pts_per_ray]
        
        # TODO (Q1.4): Sample points from z values
        # origins: [N, 3] → [N, 1, 3]
        # directions: [N, 3] → [N, 1, 3]  
        # z_vals: [n_pts] → [1, n_pts, 1]
        
        rays_o = ray_bundle.origins.unsqueeze(1)       # [N, 1, 3]
        rays_d = ray_bundle.directions.unsqueeze(1)   # [N, 1, 3]
        z_vals_expanded = z_vals.view(1, -1, 1)        # [1, n_pts, 1]
        
        # point = origin + z * direction
        sample_points = rays_o + rays_d * z_vals_expanded  # [N, n_pts, 3]
        
        # Return
        return ray_bundle._replace(
            sample_points=sample_points,
            sample_lengths=z_vals_expanded.expand(sample_points.shape[0], -1, 1),
        )

sampler_dict = {
    'stratified': StratifiedRaysampler
}