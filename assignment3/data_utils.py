from matplotlib import pyplot as plt
from pytorch3d.renderer import (
    PerspectiveCameras,
    look_at_view_transform
)

import numpy as np
import torch


# Basic data loading
def dataset_from_config(
    cfg,
    ):
    dataset = []

    for cam_idx, cam_key in enumerate(cfg.cameras.keys()):
        cam_cfg = cfg.cameras[cam_key]

        # Create camera parameters
        R, T = look_at_view_transform(
            eye=(cam_cfg.eye,),
            at=(cam_cfg.scene_center,),
            up=(cam_cfg.up,),
        )
        focal = torch.tensor([cam_cfg.focal])[None]
        principal_point = torch.tensor(cam_cfg.principal_point)[None]

        # Assemble the dataset
        image = None
        if 'image' in cam_cfg and cam_cfg.image is not None:
            image = torch.tensor(np.load(cam_cfg.image))[None]

        dataset.append(
            {
                "image": image,
                "camera": PerspectiveCameras(
                    focal_length=focal,
                    principal_point=principal_point,
                    R=R,
                    T=T,
                ),
                "camera_idx": cam_idx,
            }
        )

    return dataset


# Spiral cameras looking at the origin
def create_surround_cameras(radius, n_poses=20, up=(0.0, 1.0, 0.0), focal_length=1.0):
    cameras = []

    for theta in np.linspace(0, 2 * np.pi, n_poses + 1)[:-1]:

        if np.abs(up[1]) > 0:
            eye = [np.cos(theta + np.pi / 2) * radius, 0, -np.sin(theta + np.pi / 2) * radius]
        else:
            eye = [np.cos(theta + np.pi / 2) * radius, np.sin(theta + np.pi / 2) * radius, 2.0]

        R, T = look_at_view_transform(
            eye=(eye,),
            at=([0.0, 0.0, 0.0],),
            up=(up,),
        )

        cameras.append(
            PerspectiveCameras(
                focal_length=torch.tensor([focal_length])[None],
                principal_point=torch.tensor([0.0, 0.0])[None],
                R=R,
                T=T,
            )
        )
    
    return cameras



def vis_grid(xy_grid, image_size):
    xy_vis = (xy_grid + 1) / 2.001
    xy_vis = torch.cat([xy_vis, torch.zeros_like(xy_vis[..., :1])], -1)
    xy_vis = xy_vis.view(image_size[1], image_size[0], 3)
    xy_vis = np.array(xy_vis.detach().cpu())

    return xy_vis


def vis_rays(ray_bundle, image_size):
    rays = torch.abs(ray_bundle.directions)
    rays = rays.view(image_size[1], image_size[0], 3)
    rays = np.array(rays.detach().cpu())

    return rays


def plot_training_metrics(losses, centers, side_lengths):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Loss
    axes[0].plot(losses)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].set_yscale('log')
    
    # Plot 2: Box Center
    centers = np.array(centers).squeeze()
    axes[1].plot(centers[:, 0], label='x')
    axes[1].plot(centers[:, 1], label='y')
    axes[1].plot(centers[:, 2], label='z')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Position')
    axes[1].set_title('Box Center')
    axes[1].legend()
    
    # Plot 3: Side Lengths
    side_lengths = np.array(side_lengths).squeeze()
    axes[2].plot(side_lengths[:, 0], label='sx')
    axes[2].plot(side_lengths[:, 1], label='sy')
    axes[2].plot(side_lengths[:, 2], label='sz')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Length')
    axes[2].set_title('Box Side Lengths')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('images/training_metrics.png')
    plt.close()