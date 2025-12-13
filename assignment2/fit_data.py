import argparse
import os
import time
import json
from datetime import datetime

import losses
from pytorch3d.utils import ico_sphere
from r2n2_custom import R2N2
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes
import dataset_location
import torch

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pytorch3d.vis.plotly_vis import plot_scene
from pytorch3d.structures import Pointclouds
import numpy as np

def setup_output_dir(args):
    """Create output directory with timestamp: {type}/fit/run_YYYYMMDD_HHMMSS/"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.type, 'fit', f'run_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def save_args(args, output_dir):
    """Save arguments in both .txt (human-readable) and .json (machine-readable) formats"""
    args_dict = vars(args)
    
    # Save as readable text file
    txt_path = os.path.join(output_dir, 'args.txt')
    with open(txt_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("EXPERIMENT ARGUMENTS\n")
        f.write("="*60 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Type: {args.type}\n")
        f.write("="*60 + "\n\n")
        
        for key, value in sorted(args_dict.items()):
            f.write(f"{key:.<30} {value}\n")
    
    print(f"Arguments saved to: {txt_path}")
    
    # Save as JSON for easy parsing
    json_path = os.path.join(output_dir, 'args.json')
    with open(json_path, 'w') as f:
        json.dump(args_dict, f, indent=4)
    
    print(f"Arguments saved to: {json_path}")
    
    # Save as markdown for nice viewing
    md_path = os.path.join(output_dir, 'args.md')
    with open(md_path, 'w') as f:
        f.write(f"# Experiment Configuration\n\n")
        f.write(f"**Run Type:** `{args.type}`\n\n")
        f.write(f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"## Arguments\n\n")
        f.write("| Parameter | Value |\n")
        f.write("|-----------|-------|\n")
        for key, value in sorted(args_dict.items()):
            f.write(f"| `{key}` | `{value}` |\n")
        
        f.write(f"\n## Directory Structure\n\n")
        f.write("```\n")
        f.write(f"{output_dir}/\n")
        f.write("├── args.txt           # Human-readable arguments\n")
        f.write("├── args.json          # Machine-readable arguments\n")
        f.write("├── args.md            # This file\n")
        f.write("├── input_source.png   # Initial random state\n")
        f.write("├── target.png         # Ground truth\n")
        f.write("├── output_fitted.png  # Final optimized result\n")
        f.write("└── loss_curve.png     # Training loss curve\n")
        f.write("```\n")
    
    print(f"Arguments saved to: {md_path}")

def save_loss_plot(losses_history, output_dir, filename='loss_curve.png'):
    """Plot and save loss curve"""
    plt.figure(figsize=(10, 6))
    plt.plot(losses_history, linewidth=2, color='blue')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Add statistics text box
    final_loss = losses_history[-1]
    min_loss = min(losses_history)
    textstr = f'Final Loss: {final_loss:.6f}\nMin Loss: {min_loss:.6f}\nIterations: {len(losses_history)}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss plot saved to: {save_path}")
    
    # Also save loss values as CSV for further analysis
    csv_path = os.path.join(output_dir, 'loss_history.csv')
    with open(csv_path, 'w') as f:
        f.write("iteration,loss\n")
        for i, loss in enumerate(losses_history):
            f.write(f"{i},{loss}\n")
    print(f"Loss history saved to: {csv_path}")

def visualize_voxels(voxels, output_dir, filename):
    """Visualize and save voxel grid"""
    voxels_np = voxels.detach().cpu().numpy()
    
    if len(voxels_np.shape) == 4:
        voxels_np = voxels_np[0]
    
    voxels_binary = (voxels_np > 0.5).astype(int)
    occupied = np.where(voxels_binary > 0)
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(occupied[0], occupied[1], occupied[2], c='blue', marker='s', s=1, alpha=0.8)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(filename.replace('.png', '').replace('_', ' ').title())
    ax.view_init(elev=20, azim=45)
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Voxel visualization saved to: {save_path}")

def visualize_pointcloud(points, output_dir, filename):
    """Visualize and save point cloud"""
    points_np = points.detach().cpu().numpy()
    
    if len(points_np.shape) == 3:
        points_np = points_np[0]
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], 
               c='blue', marker='o', s=1, alpha=0.6)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(filename.replace('.png', '').replace('_', ' ').title())
    
    max_range = np.array([points_np[:, 0].max()-points_np[:, 0].min(),
                          points_np[:, 1].max()-points_np[:, 1].min(),
                          points_np[:, 2].max()-points_np[:, 2].min()]).max() / 2.0
    mid_x = (points_np[:, 0].max()+points_np[:, 0].min()) * 0.5
    mid_y = (points_np[:, 1].max()+points_np[:, 1].min()) * 0.5
    mid_z = (points_np[:, 2].max()+points_np[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    ax.view_init(elev=20, azim=45)
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Point cloud visualization saved to: {save_path}")

def visualize_mesh(mesh, output_dir, filename):
    """Visualize mesh with actual triangular faces rendered"""
    verts = mesh.verts_packed().detach().cpu().numpy()
    faces = mesh.faces_packed().detach().cpu().numpy()
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create collection of triangles
    triangles = verts[faces]
    
    # Create mesh collection with faces
    mesh_collection = Poly3DCollection(triangles, alpha=0.7, 
                                       facecolor='cyan', 
                                       edgecolor='blue', 
                                       linewidth=0.1)
    ax.add_collection3d(mesh_collection)
    
    # Set limits
    max_range = np.array([verts[:, 0].max()-verts[:, 0].min(),
                          verts[:, 1].max()-verts[:, 1].min(),
                          verts[:, 2].max()-verts[:, 2].min()]).max() / 2.0
    mid_x = (verts[:, 0].max()+verts[:, 0].min()) * 0.5
    mid_y = (verts[:, 1].max()+verts[:, 1].min()) * 0.5
    mid_z = (verts[:, 2].max()+verts[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(filename.replace('.png', '').replace('_', ' ').title())
    ax.view_init(elev=20, azim=45)
    
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Mesh visualization saved to: {save_path}")

def get_args_parser():
    parser = argparse.ArgumentParser('Model Fit', add_help=False)
    parser.add_argument('--lr', default=4e-4, type=float, help='Learning rate')
    parser.add_argument('--max_iter', default=10000, type=int, help='Maximum iterations')
    parser.add_argument('--log_freq', default=100, type=int, help='Logging frequency')
    parser.add_argument('--type', default='vox', choices=['vox', 'point', 'mesh'], type=str, help='Fitting type')
    parser.add_argument('--n_points', default=5000, type=int, help='Number of points for sampling')
    parser.add_argument('--w_chamfer', default=1.0, type=float, help='Chamfer loss weight')
    parser.add_argument('--w_smooth', default=0.1, type=float, help='Smoothness loss weight')
    parser.add_argument('--device', default='cuda', type=str, help='Device (cuda/cpu)')
    return parser

def fit_mesh(mesh_src, mesh_tgt, args):
    start_iter = 0
    start_time = time.time()
    losses_history = []
    
    deform_vertices_src = torch.zeros(mesh_src.verts_packed().shape, requires_grad=True, device='cuda')
    optimizer = torch.optim.Adam([deform_vertices_src], lr=args.lr)
    print("Starting training !")
    
    for step in range(start_iter, args.max_iter):
        iter_start_time = time.time()

        new_mesh_src = mesh_src.offset_verts(deform_vertices_src)

        sample_trg = sample_points_from_meshes(mesh_tgt, args.n_points)
        sample_src = sample_points_from_meshes(new_mesh_src, args.n_points)

        loss_reg = losses.chamfer_loss(sample_src, sample_trg)
        loss_smooth = losses.smoothness_loss(new_mesh_src)

        loss = args.w_chamfer * loss_reg + args.w_smooth * loss_smooth

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()        

        total_time = time.time() - start_time
        iter_time = time.time() - iter_start_time
        loss_vis = loss.cpu().item()
        losses_history.append(loss_vis)

        if step % args.log_freq == 0:
            print("[%4d/%4d]; ttime: %.0f (%.2f); loss: %.3f" % (step, args.max_iter, total_time, iter_time, loss_vis))        
    
    mesh_src.offset_verts_(deform_vertices_src)
    print('Done!')
    
    return losses_history, mesh_src

def fit_pointcloud(pointclouds_src, pointclouds_tgt, args):
    start_iter = 0
    start_time = time.time()
    losses_history = []
    
    optimizer = torch.optim.Adam([pointclouds_src], lr=args.lr)
    
    for step in range(start_iter, args.max_iter):
        iter_start_time = time.time()

        loss = losses.chamfer_loss(pointclouds_src, pointclouds_tgt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()        

        total_time = time.time() - start_time
        iter_time = time.time() - iter_start_time
        loss_vis = loss.cpu().item()
        losses_history.append(loss_vis)

        if step % args.log_freq == 0:
            print("[%4d/%4d]; ttime: %.0f (%.2f); loss: %.3f" % (step, args.max_iter, total_time, iter_time, loss_vis))
    
    print('Done!')
    return losses_history, pointclouds_src

def fit_voxel(voxels_src, voxels_tgt, args):
    start_iter = 0
    start_time = time.time()
    losses_history = []
    
    optimizer = torch.optim.Adam([voxels_src], lr=args.lr)
    
    for step in range(start_iter, args.max_iter):
        iter_start_time = time.time()

        loss = losses.voxel_loss(voxels_src, voxels_tgt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()        

        total_time = time.time() - start_time
        iter_time = time.time() - iter_start_time
        loss_vis = loss.cpu().item()
        losses_history.append(loss_vis)

        if step % args.log_freq == 0:
            print("[%4d/%4d]; ttime: %.0f (%.2f); loss: %.3f" % (step, args.max_iter, total_time, iter_time, loss_vis))
    
    print('Done!')
    return losses_history, voxels_src

def train_model(args):
    # Setup output directory with timestamp
    output_dir = setup_output_dir(args)
    print(f"\n{'='*60}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    # Save arguments
    save_args(args, output_dir)
    
    r2n2_dataset = R2N2("train", dataset_location.SHAPENET_PATH, dataset_location.R2N2_PATH, 
                         dataset_location.SPLITS_PATH, return_voxels=True)

    feed = r2n2_dataset[0]

    feed_cuda = {}
    for k in feed:
        if torch.is_tensor(feed[k]):
            feed_cuda[k] = feed[k].to(args.device).float()

    if args.type == "vox":
        voxels_src_init = torch.rand(feed_cuda['voxels'].shape, requires_grad=True, device=args.device)
        voxels_tgt = feed_cuda['voxels']
        voxels_src_initial = voxels_src_init.detach().clone()

        losses_history, voxels_src_final = fit_voxel(voxels_src_init, voxels_tgt, args)
        
        print("\nSaving visualizations...")
        visualize_voxels(voxels_src_initial, output_dir, 'input_source.png')
        visualize_voxels(voxels_tgt, output_dir, 'target.png')
        visualize_voxels(voxels_src_final, output_dir, 'output_fitted.png')
        save_loss_plot(losses_history, output_dir, 'loss_curve.png')

    elif args.type == "point":
        pointclouds_src_init = torch.randn([1, args.n_points, 3], requires_grad=True, device=args.device)
        mesh_tgt = Meshes(verts=[feed_cuda['verts']], faces=[feed_cuda['faces']])
        pointclouds_tgt = sample_points_from_meshes(mesh_tgt, args.n_points)
        pointclouds_src_initial = pointclouds_src_init.detach().clone()

        losses_history, pointclouds_src_final = fit_pointcloud(pointclouds_src_init, pointclouds_tgt, args)
        
        print("\nSaving visualizations...")
        visualize_pointcloud(pointclouds_src_initial, output_dir, 'input_source.png')
        visualize_pointcloud(pointclouds_tgt, output_dir, 'target.png')
        visualize_pointcloud(pointclouds_src_final, output_dir, 'output_fitted.png')
        save_loss_plot(losses_history, output_dir, 'loss_curve.png')
    
    elif args.type == "mesh":
        mesh_src = ico_sphere(4, args.device)
        mesh_tgt = Meshes(verts=[feed_cuda['verts']], faces=[feed_cuda['faces']])
        mesh_src_initial = mesh_src.clone()

        losses_history, mesh_src_final = fit_mesh(mesh_src, mesh_tgt, args)
        
        print("\nSaving visualizations...")
        visualize_mesh(mesh_src_initial, output_dir, 'input_source.png')
        visualize_mesh(mesh_tgt, output_dir, 'target.png')
        visualize_mesh(mesh_src_final, output_dir, 'output_fitted.png')
        save_loss_plot(losses_history, output_dir, 'loss_curve.png')

    print(f"\n{'='*60}")
    print(f"✓ All outputs saved to: {output_dir}")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Model Fit', parents=[get_args_parser()])
    args = parser.parse_args()
    train_model(args)