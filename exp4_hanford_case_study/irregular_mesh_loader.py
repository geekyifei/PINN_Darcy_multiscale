"""
Mesh loader for the Hanford irregular-domain PINN.
Produces a `MeshData` dataclass holding torch tensors
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import h5py

# ----------------------------- BC kind codes ----------------------------- #
KIND_DIRICHLET = 68  # ASCII 'D' for Dirichlet
KIND_NEUMANN_FLUX = 78  # ASCII 'N' for Neumann

# ----------------------------- MeshData (nodes / cells / faces) ----------------------------- #
@dataclass
class Nodes:
    """Node registry."""
    coords: torch.Tensor               # (N_node, 2)
    # Loop classification (cyclic walk order)
    outer_loop: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    void_loops: list = field(default_factory=list)  #one per internal void ring

@dataclass
class Cells:
    """Cell registry"""
    centroids: torch.Tensor            # (N_cell, 2)
    volumes: torch.Tensor              # (N_cell,)  polygon areas
    log_T: torch.Tensor                # (N_cell,)  ln(T) at centroids
    u: Optional[torch.Tensor]          # (N_cell,)  reference head at centroids (None if absent)
    vertexes: torch.Tensor = field(    # (N_cell, max_v) vertex ids per cell, -1 padded
        default_factory=lambda: torch.empty(0, dtype=torch.long)
    )

@dataclass
class Faces:
    """Face registry. 
    The `bnd_*` dicts give the boundary subset, keyed by BC group name
    ('dirichlet' | 'neumann'); each value is a (N_group, ...) tensor.
    """
    # Per-face arrays (all N_face faces, interior + boundary)
    endpoints: torch.Tensor            # (N_face, 2)  endpoint node ids
    midpoints: torch.Tensor            # (N_face, 2)  midpoint coordinate
    areas: torch.Tensor                # (N_face,)    face lengths 
    normals: torch.Tensor              # (N_face, 2)  unit; boundary normals pointing outward
    neighbors: torch.Tensor            # (N_face, 2)  0-based cell ids, -1 = outside-of-domain
    int_ext: torch.Tensor              # (N_face,)    True = interior face
    num_interior: int = 0              # scalar count of interior faces

    # Boundary subset, grouped by BC kind
    bnd_endpoints: dict = field(default_factory=dict)    # group -> (N_g, 2) endpoint node ids
    bnd_midpoints: dict = field(default_factory=dict)    # group -> (N_g, 2) midpoint coordinate 
    bnd_normals: dict = field(default_factory=dict)      # group -> (N_g, 2) outward unit vector
    bnd_lengths: dict = field(default_factory=dict)      # group -> (N_g,)
    bnd_values: dict = field(default_factory=dict)       # group -> (N_g,) prescribed u_D or q_N
    bnd_on_void: dict = field(default_factory=dict)      # group -> (N_g,) bool
    bnd_owner_cell: dict = field(default_factory=dict)   # group -> (N_g,) interior cell id that owns it

@dataclass
class MeshData:
    """
    Container for everything PINN needs for the irregular domain.

    Three nested registries:
        mesh.nodes   -> Nodes  
        mesh.cells   -> Cells 
        mesh.faces   -> Faces 
    """

    nodes: Nodes
    cells: Cells
    faces: Faces
    bbox: Tuple[float, float, float, float] = (-1.0, 1.0, -1.0, 1.0)  # xmin, xmax, ymin, ymax

    def _domain_paths(self):
        """Build matplotlib Path objects for the outer ring and each void ring."""
        from matplotlib.path import Path as MplPath
        nodes_np = self.nodes.coords.cpu().numpy()
        outer = MplPath(nodes_np[self.nodes.outer_loop.cpu().numpy()])
        voids = [MplPath(nodes_np[v.cpu().numpy()]) for v in self.nodes.void_loops]
        return outer, voids

    def _in_domain(self, pts: np.ndarray, outer_path, void_paths) -> np.ndarray:
        inside = outer_path.contains_points(pts)
        for vp in void_paths:
            inside &= ~vp.contains_points(pts)
        return inside

    def sample_interior(self, n_sample: int, seed: Optional[int] = None) -> torch.Tensor:
        """
        Sample `n_sample` interior points by rejection sampling against the
        outer ring and every void ring.
        """
        rng = np.random.default_rng(seed)
        centroids = self.cells.centroids
        xmin, xmax, ymin, ymax = self.bbox
        outer_path, void_paths = self._domain_paths()

        accepted = []
        target = n_sample
        probe = rng.uniform([xmin, ymin], [xmax, ymax], size=(min(2 * n_sample, 1000), 2))
        acc_rate = max(self._in_domain(probe, outer_path, void_paths).mean(), 0.01)

        while target > 0:
            batch = int(np.ceil(target / acc_rate) * 1.2)
            pts = rng.uniform([xmin, ymin], [xmax, ymax], size=(batch, 2))
            ok = self._in_domain(pts, outer_path, void_paths)
            kept = pts[ok][:target]
            accepted.append(kept)
            target -= kept.shape[0]

        xy_np = np.concatenate(accepted, axis=0)[:n_sample]
        return torch.as_tensor(xy_np, device=centroids.device, dtype=centroids.dtype)

    def sample_boundary(
        self,
        bc_type: str,
        n_sample: Optional[int] = None,
        seed: Optional[int] = None,
        weight_by_length: bool = True,
        replace: bool = True,
    ) -> dict:
        """
        Sample `n_sample` points along boundary edges of the given BC type.

        bc_type: 'dirichlet' | 'neumann'.
        If `n_sample` is None, returns ALL edges of that group.
        Returns a dict: xy, nxny, value, on_void, length, owner.
        Neumann ``value`` is the TOTAL flux across the edge (inflow positive).
        """
        mids = self.faces.bnd_midpoints[bc_type]
        nrms = self.faces.bnd_normals[bc_type]
        lens = self.faces.bnd_lengths[bc_type]
        vals = self.faces.bnd_values[bc_type]
        voids = self.faces.bnd_on_void[bc_type]
        owner = self.faces.bnd_owner_cell[bc_type]

        N = mids.shape[0]
        if N == 0:
            empty = mids.new_zeros((0, 2))
            return dict(
                xy=empty,
                nxny=empty,
                value=mids.new_zeros((0,)),
                on_void=torch.zeros(0, dtype=torch.bool, device=mids.device),
                length=mids.new_zeros((0,)),
                owner=torch.zeros(0, dtype=torch.long, device=mids.device),
            )

        if n_sample is None:
            idx_t = torch.arange(N, device=mids.device)
        else:
            rng = np.random.default_rng(seed)
            if weight_by_length:
                p = lens.detach().cpu().numpy()
                p = p / p.sum()
                idx = rng.choice(N, size=n_sample, replace=replace, p=p)
            else:
                idx = rng.choice(N, size=n_sample, replace=replace)
            idx_t = torch.as_tensor(idx, device=mids.device, dtype=torch.long)

        return dict(
            xy=mids[idx_t],
            nxny=nrms[idx_t],
            value=vals[idx_t],
            on_void=voids[idx_t],
            length=lens[idx_t],
            owner=owner[idx_t],
        )

# ----------------------------- Loop classification ----------------------------- #
def classify_loops(
    node_coords: np.ndarray,
    edges: np.ndarray,
) -> Tuple[np.ndarray, list]:
    """
    Find connected loops in the boundary edge graph, return (outer_nodes, [void_nodes,...]).
    """
    adj = defaultdict(list)
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))

    visited = set()
    loops_ordered: list[np.ndarray] = []
    for start in adj:
        if start in visited:
            continue
        ordered = [start]
        visited.add(start)
        prev = None
        cur = start
        while True:
            nbrs = adj[cur]
            nxt = None
            for cand in nbrs:
                if cand != prev and cand not in visited:
                    nxt = cand
                    break
            if nxt is None:
                # try to close the loop (the only remaining neighbor is the start)
                break
            ordered.append(nxt)
            visited.add(nxt)
            prev = cur
            cur = nxt
        loops_ordered.append(np.asarray(ordered, dtype=np.int64))

    def shoelace_abs(node_ids: np.ndarray) -> float:
        p = node_coords[node_ids]
        x, y = p[:, 0], p[:, 1]
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))

    areas = [shoelace_abs(c) for c in loops_ordered]
    outer_idx = int(np.argmax(areas))
    outer = loops_ordered[outer_idx]
    voids = [c for i, c in enumerate(loops_ordered) if i != outer_idx]
    return outer, voids

# ----------------------------- Cell connectivity reconstruction ----------------------------- #
def cell_vertices_from_faces(
    face_nodes: np.ndarray,
    face_node_pos: np.ndarray,
    face_neighbors: np.ndarray,
    n_cells: int,
) -> np.ndarray:
    """
    Rebuild cell -> vertex connectivity from MRST face data.

    face_nodes     : (2*Nf,) node ids of all faces (0-based), 2 per face
    face_node_pos  : (Nf+1,) CSR start of each face in `face_nodes` (0-based)
    face_neighbors : (Nf, 2) neighbouring cell ids (1-based MRST, 0 = outside)
    n_cells        : number of cells

    Returns (Nc, max_v) vertex ids in cyclic order, padded with -1.
    Assumes 2D faces (2 nodes each) forming one closed ring per cell.
    """
    cell_faces: list = [[] for _ in range(n_cells)]
    for fi in range(face_neighbors.shape[0]):
        a, b = face_neighbors[fi]
        if a > 0:
            cell_faces[a - 1].append(fi)
        if b > 0:
            cell_faces[b - 1].append(fi)

    cell_verts: list = []
    max_v = 0
    for faces in cell_faces:
        adj: dict = defaultdict(list)
        for fi in faces:
            a = int(face_nodes[face_node_pos[fi]])
            b = int(face_nodes[face_node_pos[fi] + 1])
            adj[a].append(b)
            adj[b].append(a)
        start = int(face_nodes[face_node_pos[faces[0]]])
        verts = [start]
        prev = -1
        cur = start
        while True:
            nxt = next((n for n in adj[cur] if n != prev), None)
            if nxt is None or nxt == start:
                break
            verts.append(nxt)
            prev = cur
            cur = nxt
        cell_verts.append(verts)
        max_v = max(max_v, len(verts))

    out = np.full((n_cells, max_v), -1, dtype=np.int64)
    for c, verts in enumerate(cell_verts):
        out[c, :len(verts)] = verts
    return out

def load_mesh(
    data_dir: str | Path = "data",
    resolution: str = "1x",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    prefix: str = "hanford",
) -> MeshData:
    """
    End-to-end loader: {prefix}_{resolution}.h5 -> MeshData object.
    prefix="hanford" (cell ln T) or "hanford_gp" (GP-interpolated ln T).
    """

    data_dir = Path(data_dir)
    h5_path = data_dir / f"{prefix}_{resolution}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(
            f"{h5_path} not found. Run `python data/mat_to_h5py.py {'--gp ' if prefix.endswith('gp') else ''}{resolution}` "
            "to build it from the source .mat files."
        )

    # ---------- 1. Raw data arrays from HDF5 ---------- #
    with h5py.File(h5_path, "r") as f:
        node_coords = np.array(f["geom/nodes/coords"]).T            # (Nn, 2)
        cell_centroids = np.array(f["geom/cells/centroids"]).T      # (Nc, 2)
        cell_volumes = np.array(f["geom/cells/volumes"]).ravel()    # (Nc,) 2D areas
        face_nodes = np.array(f["geom/faces/nodes"]).ravel().astype(np.int64) - 1 # 0-based
        face_node_pos = np.array(f["geom/faces/nodePos"]).ravel().astype(np.int64) - 1 #0-based
        face_neighbors = np.array(f["geom/faces/neighbors"]).T.astype(np.int64)  # (Nf, 2), 1-based
        face_areas = np.array(f["geom/faces/areas"]).ravel()        # edge lengths
        bc_index = np.array(f["bc/index"]).ravel().astype(np.int64) - 1  # 0-based face ids
        bc_kind = np.array(f["bc/kind"]).ravel().astype(np.int64)
        bc_value = np.array(f["bc/value"]).ravel().astype(np.float64)
        log_T = np.array(f["conduct_log"]).ravel().astype(np.float64)
        u = np.array(f["u"]).ravel().astype(np.float64) if "u" in f else None

    # ---------- 2. Per-face arrays for ALL faces ---------- #
    Nf = face_neighbors.shape[0]

    # Endpoint node ids for every face (each 2D face has exactly 2 nodes).
    # `face_node_pos` is CSR-style with Nf+1 entries; we only need the first Nf
    # start positions (the trailing entry is an end-of-data sentinel).
    fnp = face_node_pos[:Nf]
    all_face_nodes = np.column_stack([face_nodes[fnp], face_nodes[fnp + 1]])  # (Nf, 2)

    # Per-face midpoints and tangents
    all_midpoints = 0.5 * (node_coords[all_face_nodes[:, 0]] + node_coords[all_face_nodes[:, 1]])
    all_tangents = node_coords[all_face_nodes[:, 1]] - node_coords[all_face_nodes[:, 0]]
    all_normals = np.column_stack((all_tangents[:, 1], -all_tangents[:, 0]))
    all_normals /= np.maximum(np.linalg.norm(all_normals, axis=1, keepdims=True), 1e-30)
    all_areas = face_areas  # alias for symmetry with the other all_* arrays

    # Neighbors: 1-based MRST with 0=outside -> 0-based with -1=outside
    all_neighbors = face_neighbors - 1  # (Nf, 2)
    int_ext = (all_neighbors >= 0).all(axis=1)        # True if both neighbors are real cells
    num_interior = int(int_ext.sum())

    # Orient normals:
    #   - Interior faces: point from neighbor[0] to neighbor[1]
    #   - Boundary faces: point outward from the owner cell (the non-sentinel neighbor)
    bnd_face_mask = ~int_ext
    bnd_face_ids = np.where(bnd_face_mask)[0]

    # Per-face "reference centroid" used to orient the normal
    ref_centroid = np.empty_like(all_midpoints)
    # Interior: from cell a (= neighbors[:, 0]) to cell b (= neighbors[:, 1])
    ref_centroid[int_ext] = cell_centroids[all_neighbors[int_ext, 0]]
    # Boundary: from the owner cell outward
    owner_full = np.where(all_neighbors[:, 0] >= 0, all_neighbors[:, 0], all_neighbors[:, 1])
    ref_centroid[bnd_face_mask] = cell_centroids[owner_full[bnd_face_mask]]
    flip = np.sum(all_normals * (all_midpoints - ref_centroid), axis=1) < 0.0
    all_normals[flip] *= -1.0

    # Boundary subset (for the BC group dicts later)
    edges = all_face_nodes[bnd_face_ids]
    owner = owner_full[bnd_face_ids]
    lengths = all_areas[bnd_face_ids]
    midpoints = all_midpoints[bnd_face_ids]
    normals = all_normals[bnd_face_ids]

    # ---------- 3. Distribute BC labels onto boundary edges ---------- #
    pos_in_bnd = -np.ones(Nf, dtype=np.int64)
    pos_in_bnd[bnd_face_ids] = np.arange(bnd_face_ids.size)
    label = np.zeros(bnd_face_ids.size, dtype=np.int64)        # 0 = unlabeled (no-flow)
    label_value = np.zeros(bnd_face_ids.size, dtype=np.float64)
    p = pos_in_bnd[bc_index]
    if (p < 0).any():
        bad = int(bc_index[p < 0][0])
        raise ValueError(f"BC references face {bad} that is not on the boundary.")
    label[p] = bc_kind
    label_value[p] = bc_value

    # ---------- 4. Cell-vertex connectivity ---------- #
    cell_vertexes = cell_vertices_from_faces(
        face_nodes, face_node_pos, face_neighbors, cell_centroids.shape[0]
    )

    # ---------- 5. Loop classification + on-void mask ---------- #
    outer_nodes, void_nodes_list = classify_loops(node_coords, edges)
    if void_nodes_list:
        void_nodes_arr = np.concatenate([v for v in void_nodes_list]).astype(np.int64)
    else:
        void_nodes_arr = np.empty(0, dtype=np.int64)
    on_void = (
        np.isin(edges[:, 0], void_nodes_arr)
        | np.isin(edges[:, 1], void_nodes_arr)
    )

    # ---------- 6. Group edges into dirichlet / neumann ---------- #

    is_dir = label == KIND_DIRICHLET
    is_neu = ~is_dir
    groups = {"dirichlet": is_dir, "neumann": is_neu}

    # ---------- 7. Turn to tensors ----------
    def to_t(x, dt=dtype):
        return torch.as_tensor(x, device=device, dtype=dt)

    def to_long(x):
        return torch.as_tensor(x, device=device, dtype=torch.long)

    def to_bool(x):
        return torch.as_tensor(x, device=device, dtype=torch.bool)

    bnd_midpoints = {g: to_t(midpoints[m]) for g, m in groups.items()}
    bnd_normals = {g: to_t(normals[m]) for g, m in groups.items()}
    bnd_lengths = {g: to_t(lengths[m]) for g, m in groups.items()}
    bnd_values = {g: to_t(label_value[m]) for g, m in groups.items()}
    bnd_on_void = {g: to_bool(on_void[m]) for g, m in groups.items()}
    bnd_endpoints = {g: to_long(edges[m]) for g, m in groups.items()}
    bnd_owner_cell = {g: to_long(owner[m]) for g, m in groups.items()}

    # ---------- 8. bbox + final MeshData ---------- #
    xmin, ymin = node_coords.min(axis=0)
    xmax, ymax = node_coords.max(axis=0)
    bbox = (float(xmin), float(xmax), float(ymin), float(ymax))

    nodes_obj = Nodes(
        coords=to_t(node_coords),
        outer_loop=to_long(outer_nodes),
        void_loops=[to_long(v) for v in void_nodes_list],
    )
    cells_obj = Cells(
        centroids=to_t(cell_centroids),
        volumes=to_t(cell_volumes),
        log_T=to_t(log_T),
        u=to_t(u) if u is not None else None,
        vertexes=to_long(cell_vertexes),
    )
    faces_obj = Faces(
        endpoints=to_long(all_face_nodes),
        midpoints=to_t(all_midpoints),
        areas=to_t(all_areas),
        normals=to_t(all_normals),
        neighbors=to_long(all_neighbors),
        int_ext=to_bool(int_ext),
        num_interior=num_interior,
        bnd_midpoints=bnd_midpoints,
        bnd_normals=bnd_normals,
        bnd_lengths=bnd_lengths,
        bnd_values=bnd_values,
        bnd_on_void=bnd_on_void,
        bnd_endpoints=bnd_endpoints,
        bnd_owner_cell=bnd_owner_cell,
    )
    return MeshData(
        nodes=nodes_obj,
        cells=cells_obj,
        faces=faces_obj,
        bbox=bbox,
    )
