from torchvision import models as torchvision_models
from torchvision import transforms
import time
import torch.nn as nn
import torch
import torch.nn.functional as F
from pytorch3d.utils import ico_sphere
import pytorch3d

class SingleViewto3D(nn.Module):
    def __init__(self, args):
        super(SingleViewto3D, self).__init__()
        self.device = args.device
        if not args.load_feat:
            vision_model = torchvision_models.__dict__[args.arch](pretrained=True)
            self.encoder = torch.nn.Sequential(*(list(vision_model.children())[:-1]))
            self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])

        # define decoder
        if args.type == "vox":
            # Input: b x 512
            # Output: b x 32 x 32 x 32
            self.decoder = VoxelDecoder(args)
            
        elif args.type == "point":
            # Input: b x 512
            # Output: b x args.n_points x 3  
            self.n_point = args.n_points
            self.decoder = PointCloudDecoder(args)
            
        elif args.type == "mesh":
            # Input: b x 512
            # Output: b x mesh_pred.verts_packed().shape[0] x 3  
            # try different mesh initializations
            mesh_pred = ico_sphere(4, self.device)
            self.mesh_pred = pytorch3d.structures.Meshes(mesh_pred.verts_list()*args.batch_size, mesh_pred.faces_list()*args.batch_size)
            self.decoder = MeshDecoder(args, mesh_pred)

    def forward(self, images, args):
        results = dict()

        total_loss = 0.0
        start_time = time.time()

        B = images.shape[0]

        if not args.load_feat:
            images_normalize = self.normalize(images.permute(0,3,1,2))
            encoded_feat = self.encoder(images_normalize).squeeze(-1).squeeze(-1) # b x 512
        else:
            encoded_feat = images # in case of args.load_feat input images are pretrained resnet18 features of b x 512 size

        # call decoder
        if args.type == "vox":
            voxels_pred = self.decoder(encoded_feat)
            return voxels_pred

        elif args.type == "point":
            pointclouds_pred = self.decoder(encoded_feat)
            return pointclouds_pred

        elif args.type == "mesh":
            deform_vertices_pred = self.decoder(encoded_feat)
            mesh_pred = self.mesh_pred.offset_verts(deform_vertices_pred.reshape([-1,3]))
            return mesh_pred


# ======================== VOXEL DECODER ========================
class VoxelDecoder(nn.Module):
    """
    Decoder for voxel prediction.
    Two architecture options provided.
    """
    def __init__(self, args):
        super(VoxelDecoder, self).__init__()
        
        # Choose architecture style
        self.arch_style = getattr(args, 'voxel_arch', '3dconv')  # '3dconv' or 'fc'
        
        if self.arch_style == 'fc':
            # Option 1: Simple Fully Connected (faster but lower quality)
            self.decoder = nn.Sequential(
                nn.Linear(512, 1024),
                nn.ReLU(inplace=True),
                nn.Linear(1024, 2048),
                nn.ReLU(inplace=True),
                nn.Linear(2048, 4096),
                nn.ReLU(inplace=True),
                nn.Linear(4096, 32*32*32),
            )
        else:
            # Option 2: 3D Transposed Convolutions (better quality)
            # Start small (2x2x2) and progressively upsample to 32x32x32
            self.fc = nn.Linear(512, 2*2*2*512)
            
            # 2x2x2 -> 4x4x4
            self.deconv1 = nn.ConvTranspose3d(512, 256, kernel_size=4, stride=2, padding=1)
            self.bn1 = nn.BatchNorm3d(256)
            
            # 4x4x4 -> 8x8x8
            self.deconv2 = nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1)
            self.bn2 = nn.BatchNorm3d(128)
            
            # 8x8x8 -> 16x16x16
            self.deconv3 = nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1)
            self.bn3 = nn.BatchNorm3d(64)
            
            # 16x16x16 -> 32x32x32
            self.deconv4 = nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1)
            self.bn4 = nn.BatchNorm3d(32)
            
            # Final layer to get 1 channel
            self.deconv5 = nn.Conv3d(32, 1, kernel_size=3, stride=1, padding=1)
    
    def forward(self, features):
        """
        Args:
            features: (B, 512) encoded image features
        Returns:
            voxels: (B, 32, 32, 32) voxel grid
        """
        if self.arch_style == 'fc':
            x = self.decoder(features)  # (B, 32768)
            x = x.view(-1, 32, 32, 32)  # (B, 32, 32, 32)
        else:
            x = self.fc(features)  # (B, 2*2*2*512)
            x = x.view(-1, 512, 2, 2, 2)  # (B, 512, 2, 2, 2)
            
            x = F.relu(self.bn1(self.deconv1(x)))  # (B, 256, 4, 4, 4)
            x = F.relu(self.bn2(self.deconv2(x)))  # (B, 128, 8, 8, 8)
            x = F.relu(self.bn3(self.deconv3(x)))  # (B, 64, 16, 16, 16)
            x = F.relu(self.bn4(self.deconv4(x)))  # (B, 32, 32, 32, 32)
            x = self.deconv5(x)  # (B, 1, 32, 32, 32)
            x = x.squeeze(1)  # (B, 32, 32, 32)
        
        return x


# ======================== POINT CLOUD DECODER ========================
class PointCloudDecoder(nn.Module):
    """
    Decoder for point cloud prediction.
    Simple MLP that outputs N x 3 point coordinates.
    """
    def __init__(self, args):
        super(PointCloudDecoder, self).__init__()
        self.n_points = args.n_points
        
        # MLP architecture
        self.decoder = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, self.n_points * 3),
        )
    
    def forward(self, features):
        """
        Args:
            features: (B, 512) encoded image features
        Returns:
            points: (B, n_points, 3) point cloud coordinates
        """
        x = self.decoder(features)  # (B, n_points*3)
        x = x.view(-1, self.n_points, 3)  # (B, n_points, 3)
        
        # Apply tanh to bound coordinates to [-1, 1]
        x = torch.tanh(x)
        
        return x


# ======================== MESH DECODER ========================
class MeshDecoder(nn.Module):
    """
    Decoder for mesh prediction.
    Predicts vertex offsets to deform an icosphere.
    """
    def __init__(self, args, ico_sphere_mesh):
        super(MeshDecoder, self).__init__()
        
        # Get number of vertices from icosphere
        self.n_verts = ico_sphere_mesh.verts_packed().shape[0]
        
        # MLP to predict vertex offsets
        self.decoder = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, self.n_verts * 3),
        )
    
    def forward(self, features):
        """
        Args:
            features: (B, 512) encoded image features
        Returns:
            offsets: (B, n_verts, 3) vertex offset predictions
        """
        x = self.decoder(features)  # (B, n_verts*3)
        x = x.view(-1, self.n_verts, 3)  # (B, n_verts, 3)
        
        # Apply tanh to bound offsets
        x = torch.tanh(x)
        
        return x