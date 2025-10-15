import numpy as np
from scipy.spatial import KDTree
import os
import shutil

# Initial cube (unstretched):
#    +-----------+
#   /|          /|
#  / |         / |
# +-----------+  |
# |  |        |  |
# |  +--------|--+
# | /         | /
# |/          |/
# +-----------+
#
# Cube stretched along x-axis (initial displacement):
#    +---------------+
#   /|              /|
#  / |             / |
# +---------------+  |
# |  |            |  |
# |  +------------|--+
# | /             | /
# |/              |/
# +---------------+
# The cube should return to its original shape.

# Simulation parameters
dx = 1.0                # Grid spacing 
horizon = 3.015 * dx    # Nonlocal interaction distance 
dt = 0.1                # Time step size
c = 0.5                 # Viscious damping coefficient

# Linear elastic model for stress
density = 1.0           # Density
E = 1.0                 # Young's modulus
nu = 0.3                # Poisson's ratio
G = E / (2 * (1 + nu))  # Shear modulus
K = np.array([
    [1/E,   -nu/E,  -nu/E,  0,    0,    0   ],
    [-nu/E,  1/E,   -nu/E,  0,    0,    0   ],
    [-nu/E, -nu/E,   1/E,   0,    0,    0   ],
    [0,      0,      0,     1/G,  0,    0   ],
    [0,      0,      0,     0,    1/G,  0   ],
    [0,      0,      0,     0,    0,    1/G ]
])                      # Tangential compliance tensor
C = np.linalg.inv(K)    # Tangential stiffness tensor

# Critical stretch failure criteria
critical_stretch = 0.005

def main():
    # Delete contents of output folder
    output_dir = 'output'
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)


    # ============================
    #       INITIALIZATION
    # ============================

    # Create a grid of points
    grid_dimensions = (5, 5, 5)
    x = np.linspace(0, grid_dimensions[0] - 1, grid_dimensions[0])
    y = np.linspace(0, grid_dimensions[1] - 1, grid_dimensions[1])
    z = np.linspace(0, grid_dimensions[2] - 1, grid_dimensions[2])
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    # An array of shape (N, 3) where N is the number of points
    positions = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    # displacements = np.zeros_like(positions)
    intitial_displacements = positions * [0.001, 0.0, 0.0]
    displacements = intitial_displacements.copy()
    velocities = np.zeros_like(positions)
    net_forces = np.zeros_like(positions)
    num_points = positions.shape[0]

    # An array of shape (N,) for scalar properties
    volumes = np.ones(positions.shape[0]) * dx**3

    # A jagged array of shape (N, M) for neighbors, where M is the number of neighbors for each point
    neighbors = find_neighbors(positions)
    bonds = [np.ones(len(neighbor_list), dtype=bool) for neighbor_list in neighbors]

    # An array of shape (N, 3, 3)
    # Shape tensors only change if bonds break
    shape_tensors = compute_shape_tensors(positions, neighbors, bonds, volumes)
    deformation_gradients = np.zeros_like(shape_tensors)
    stress_tensors = np.zeros_like(shape_tensors)
    
    # ============================
    #        TIME STEPPING
    # ============================
    for step in range(250):
        print(f"Time step {step}")

        # Find deformation gradients and stress tensors
        for i in range(num_points):
            F = np.zeros((3, 3))
            for idx, j in enumerate(neighbors[i]):
                if not bonds[i][idx]:
                    continue
                xi = positions[j] - positions[i]
                eta = displacements[j] - displacements[i]
                w = weight(xi)
                F += w * np.outer(xi+eta, xi) @ shape_tensors[i] * volumes[j] 
            deformation_gradients[i] = F
            stress_tensors[i] = linear_elastic_stress(F)

        # Find net forces once all the stress tensors are known
        for i in range(num_points):
            f = np.zeros(3)
            for idx, j in enumerate(neighbors[i]):
                if not bonds[i][idx]:
                    continue
                xi = positions[j] - positions[i]
                w = weight(xi)
                t_i = stress_tensors[i] @ shape_tensors[i] @ xi
                t_j = stress_tensors[j] @ shape_tensors[j] @ -xi
                f += w * (t_i - t_j) * volumes[j]
            net_forces[i] = f * volumes[i]

        # Integrate displacements with damping (2nd order central difference with viscous damping)
        # Equation 11 in:
            # Kilic, Bahattin, and Erdogan Madenci. 
            # "An adaptive dynamic relaxation method for quasi-static simulations using the peridynamic theory."
            # Theoretical and Applied Fracture Mechanics 53, no. 3 (2010): 194-204.
        velocities = ((2-c*dt)*velocities + 2*dt*net_forces/density) / (2+c*dt)
        displacements += velocities * dt

        if break_bonds(positions, displacements, neighbors, bonds):
            shape_tensors = compute_shape_tensors(positions, neighbors, bonds, volumes)

        # Write to extended XYZ files (readable by OVITO)
        if step % 5 == 0:
            with open(f'{output_dir}/output_step_{step:04d}.xyz', 'w') as f:
                f.write(f"{num_points}\n")
                f.write(f"Properties=pos:R:3:disp:R:3:velo:R:3:force:R:3:def_grad:R:9:stress:R:6\n")
                for i in range(num_points):
                    x, y, z = positions[i]
                    ux, uy, uz = displacements[i]
                    vx, vy, vz = velocities[i]
                    fx, fy, fz = net_forces[i]
                    def_grad = deformation_gradients[i].ravel()
                    stress = stress_tensors[i]
                    stress_vals = [stress[0,0], stress[1,1], stress[2,2], stress[1,2], stress[0, 2], stress[0,1]]
                    f.write(f"{x:.6f} {y:.6f} {z:.6f} {ux:.6f} {uy:.6f} {uz:.6f} {vx:.6f} {vy:.6f} {vz:.6f} {fx:.6f} {fy:.6f} {fz:.6f} " + " ".join(f"{val:.6f}" for val in def_grad) + " " + " ".join(f"{val:.6f}" for val in stress_vals) + "\n")

def weight(xi):
    """Gaussian weight function"""
    re = np.linalg.norm(xi)
    return np.exp(-4 * (re**2 / horizon**2))

def find_neighbors(positions: np.ndarray):
    """Find neighbors within the horizon and store their index in `neighbors`"""
    # Build KDTree for efficient neighbor searching
    tree = KDTree(positions)
    neighbors = tree.query_ball_tree(tree, horizon)
    # Remove self from neighbor lists
    for i, neighbor_list in enumerate(neighbors):
        if i in neighbor_list:
            neighbor_list.remove(i)

    # Calculate neighbor statistics
    neighbor_counts = [len(neighbor_list) for neighbor_list in neighbors]
    max_neighbors = max(neighbor_counts)
    min_neighbors = min(neighbor_counts)
    avg_neighbors = np.mean(neighbor_counts)

    print(f"Maximum neighbors per point: {max_neighbors}")
    print(f"Minimum neighbors per point: {min_neighbors}")
    print(f"Average neighbors per point: {avg_neighbors:.2f}")

    return neighbors

def compute_shape_tensors(positions: np.ndarray, neighbors: list, bonds: list, volumes: np.ndarray):
    shape_tensors = np.zeros((positions.shape[0], 3, 3))
    for i in range(positions.shape[0]):
        k = np.zeros((3, 3))
        for idx, j in enumerate(neighbors[i]):
            if not bonds[i][idx]:
                continue
            xi = positions[j] - positions[i]
            w = weight(xi)
            k += w * np.outer(xi, xi) * volumes[j]
        
        if np.linalg.det(k) == 0:
            print(f"Warning: Singular shape tensor at point {i}, at position ({positions[i]})")
            raise ValueError("Singular shape tensor encountered.")
        else:
            k_inv = np.linalg.inv(k)
            shape_tensors[i] = k_inv
    return shape_tensors

def linear_elastic_stress(deformation_gradient):
    infinitesimal_strain = 0.5 * (deformation_gradient + deformation_gradient.T) - np.eye(3)
    # Convert to Voigt notation
    strain_voigt = np.array([
        infinitesimal_strain[0, 0],
        infinitesimal_strain[1, 1],
        infinitesimal_strain[2, 2],
        infinitesimal_strain[1, 2],
        infinitesimal_strain[0, 2],
        infinitesimal_strain[0, 1]
    ])
    stress_voigt = C @ strain_voigt
    # Convert back to tensor form
    stress_tensor = np.array([
        [stress_voigt[0], stress_voigt[5], stress_voigt[4]],
        [stress_voigt[5], stress_voigt[1], stress_voigt[3]],
        [stress_voigt[4], stress_voigt[3], stress_voigt[2]]
    ])
    return stress_tensor


def break_bonds(positions: np.ndarray, displacements: np.ndarray, neighbors: list, bonds: list):
    any_broken = False
    for i in range(positions.shape[0]):
        for idx, j in enumerate(neighbors[i]):
            if not bonds[i][idx]:
                continue
            xi = positions[j] - positions[i]
            eta = displacements[j] - displacements[i]
            stretch = (np.linalg.norm(xi + eta) - np.linalg.norm(xi) / np.linalg.norm(xi))
            if stretch > critical_stretch:
                bonds[i][idx] = False
                # Also break the bond in the opposite direction
                if i in neighbors[j]:
                    j_idx = neighbors[j].index(i)
                    bonds[j][j_idx] = False
                any_broken = True
    return any_broken


if __name__ == "__main__":
    main()