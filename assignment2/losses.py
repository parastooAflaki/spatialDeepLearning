import torch

# define losses
def voxel_loss(voxel_src,voxel_tgt):
	# for each voxel grid, compute binary cross entropy loss
	criterion = torch.nn.BCEWithLogitsLoss()
	loss = criterion(voxel_src, voxel_tgt)
	return loss

def chamfer_loss(point_cloud_src,point_cloud_tgt):
	# point_cloud_src, point_cloud_src: b x n_points x 3  
	dist_src_to_tgt = torch.cdist(point_cloud_src, point_cloud_tgt)  # b x n_points x n_points
	dist_tgt_to_src = torch.cdist(point_cloud_tgt, point_cloud_src)
	min_dist_src_to_tgt, _ = torch.min(dist_src_to_tgt, dim=2)  # b x n_points
	min_dist_tgt_to_src, _ = torch.min(dist_tgt_to_src, dim=2)
	loss_chamfer = torch.mean(min_dist_src_to_tgt) + torch.mean(min_dist_tgt_to_src)
	return loss_chamfer

def smoothness_loss(mesh_src):
	"""
    smoothness_loss penalizes meshes that have sharp edges, jagged surfaces, or irregular geometry 
    by measuring how much neighboring faces differ in orientation or how far vertices deviate from their neighbors' average position
    """
	# loss_laplacian = 
	# implement laplacian smoothening loss 
	# Penalizes vertices that are far from the average of their neighbors:
	from pytorch3d.loss import mesh_laplacian_smoothing
	return mesh_laplacian_smoothing(mesh_src, method="uniform")


# Normal Consistency Loss (Most Common)
# Penalizes neighboring faces that point in very different directions:
# def smoothness_loss(meshes):
#     """
#     Measures how much neighboring face normals differ
#     """
#     # Get all faces and their neighbors
#     faces = meshes.faces_packed()  # (F, 3) vertex indices
#     verts = meshes.verts_packed()  # (V, 3) positions
    
#     # Compute face normals
#     v0 = verts[faces[:, 0]]
#     v1 = verts[faces[:, 1]]
#     v2 = verts[faces[:, 2]]
    
#     # Normal = cross product of two edges
#     normals = torch.cross(v1 - v0, v2 - v0, dim=1)
#     normals = F.normalize(normals, dim=1)
    
#     # For each face, find neighboring faces (sharing an edge)
#     # Compute: 1 - dot(normal_i, normal_j) for neighbors
#     # Higher loss = more different normals = less smooth
    
#     loss = 0
#     for face_idx, neighbors in enumerate(face_adjacency):
#         for neighbor_idx in neighbors:
#             # Dot product close to 1 = similar normals = smooth
#             # Dot product close to -1 = opposite normals = sharp edge
#             loss += (1 - (normals[face_idx] @ normals[neighbor_idx]))
    
#     return loss / num_edges
