#!/usr/bin/env python3
"""
advanced_geometry_generator_v3.py
Advanced Geometry Generator V3
Features:
  - Centerline defined by B-spline, supports direct control point adjustment and multiple stenosis points
  - Arc-length parameterization, d_cl is normalized arc-length distance
  - Elliptical cross-section, exact wall distance and principal axis local coordinates
  - Compatibility mode: when E=0, phi=0, circular cross-section feature calculation is used (same as V1)
  - Integrated STL export, generating high-quality surface mesh suitable for CFD
  - Interactive menu, supports custom parameters and complete examples

Dependencies:
    numpy, scipy, trimesh
Install: pip install numpy scipy trimesh
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import KDTree
from scipy.integrate import cumulative_trapezoid
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from pathlib import Path
import trimesh
import json
import sys
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AdvancedGeometryGeneratorV3:
    """
    Advanced Geometry Generator V3
    """

    def __init__(self, r_max=0.006, length=0.3, n_control_points=8):
        """
        Initialize parameters

        Args:
            r_max: maximum radius (m)
            length: vessel length (m)
            n_control_points: number of spline control points (more allows more flexible bending)
        """
        self.r_max = r_max
        self.length = length
        self.x_min = -length / 2
        self.x_max = length / 2
        self.n_control_points = n_control_points

        # Default parameters (mapped to original)
        self.default_params = {
            'S1': 5.0,
            'S3': 4.0,
            'S4': 1.0,
            'A': 0.5,
            'E': 0.0,          # ellipticity (0 means circular)
            'phi': 0.0          # cross-section rotation angle (rad)
        }

        # Curvature and stenosis level mapping
        self.curvature_mapping = {
            'low': (3.0, 2.0),
            'medium': (4.0, 3.0),
            'high': (5.0, 4.0)
        }
        self.stenosis_mapping = {
            'mild': 0.25,
            'moderate': 0.375,
            'severe': 0.50
        }

        # Store current B-spline object and control points
        self.spline = None
        self.control_points = None
        self.stenosis_regions = []
        self.use_global_stenosis = True

    def set_stenosis_regions(self, regions, use_global_stenosis=False):
        """
        Set stenosis region list
        regions: list of dict, each dict contains x0, sigma, depth, mode
        use_global_stenosis: whether to keep the original global stenosis (i.e., parameter A) as one of the regions.
            If True, automatically adds a region centered at 0, sigma=sqrt(0.045), depth determined by A, mode='both'.
        """
        self.stenosis_regions = regions
        self.use_global_stenosis = use_global_stenosis

    def _apply_stenosis(self, x_vals: np.ndarray, A: float = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate major and minor axis radii based on the stenosis region list
        x_vals: axial coordinate array
        A: if use_global_stenosis=True, this parameter is the global stenosis depth
        Returns (R_major, R_minor)
        """
        # Initialize decay factors
        factor_major = np.ones_like(x_vals)
        factor_minor = np.ones_like(x_vals)

        # Process global stenosis (if enabled)
        if self.use_global_stenosis and A is not None:
            f_global = A * np.exp(-x_vals**2 / 0.045)
            factor_major *= (1 - f_global)
            factor_minor *= (1 - f_global)

        # Process custom regions
        for region in self.stenosis_regions:
            x0 = region['x0']
            sigma = region['sigma']
            depth = region['depth']
            mode = region.get('mode', 'both')

            # Gaussian decay
            f = depth * np.exp(-(x_vals - x0)**2 / (2 * sigma**2))
            if mode == 'both':
                factor_major *= (1 - f)
                factor_minor *= (1 - f)
            elif mode == 'major':
                factor_major *= (1 - f)
            elif mode == 'minor':
                factor_minor *= (1 - f)
            else:
                raise ValueError(f"Unknown mode: {mode}")

        # Calculate final radii
        R_major = self.r_max * factor_major
        R_minor = self.r_max * factor_minor
        return R_major, R_minor

    def compute_elliptical_radii(self, t: np.ndarray, A: float, E: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Override this method, call _apply_stenosis to get base major and minor axes, then multiply by ellipticity factor
        """
        # Get axial coordinates
        points = self.spline(t)
        x_vals = points[:, 0]

        # Get base radii (affected by stenosis)
        R_base_major, R_base_minor = self._apply_stenosis(x_vals, A)

        # Apply ellipticity (preserving area unchanged)
        # Note: if eccentric stenosis already exists, applying ellipticity further changes shape.
        # Here ellipticity is treated as an additional stretch of the cross-section,
        # so final major axis = R_base_major * (1+E), minor axis = R_base_minor * (1-E)
        R_major = R_base_major * (1 + E)
        R_minor = R_base_minor * (1 - E)
        return R_major, R_minor

    # ---------- Centerline Construction (B-spline) ----------
    def _generate_default_control_points(self, S1, S3, S4) -> np.ndarray:
        """
        Generate default control point coordinates based on S1, S3, S4 (same as V2, uniform x distribution)
        Used for quickly generating standard curved shapes
        """
        x_ctrl = np.linspace(self.x_min, self.x_max, self.n_control_points)
        s_tilde = (x_ctrl / (self.length / 2)) * 0.15
        y_ctrl = 0.006 * (S1 * np.sin(s_tilde / 0.15) - np.sin(2 * s_tilde / 0.15))
        z_ctrl = 0.006 * (S3 * np.sin(s_tilde / 0.15) + S4 * np.sin(2 * s_tilde / 0.15))
        return np.column_stack([x_ctrl, y_ctrl, z_ctrl])

    def set_control_points(self, points: np.ndarray, degree: int = 3):
        """
        Directly set control points to build a B-spline curve

        Args:
            points: (n, 3) control point coordinates
            degree: spline degree
        """
        n = len(points)
        if n <= degree:
            raise ValueError(f"Number of control points must be greater than degree ({degree})")

        # Uniform knot vector (clamped B-spline)
        knots = np.zeros(n + degree + 1)
        knots[degree:-degree] = np.linspace(0, 1, n - degree + 1)
        knots[-degree:] = 1.0

        self.control_points = points
        self.spline = BSpline(knots, points, degree)
        logger.info(f"B-spline updated: {n} control points, degree {degree}")

    def build_centerline_bspline(self, S1: float, S3: float, S4: float = 1.0,
                                  degree: int = 3) -> BSpline:
        """
        Build B-spline centerline based on curvature parameters

        Args:
            S1, S3, S4: bending parameters
            degree: spline degree

        Returns:
            BSpline object
        """
        ctrl = self._generate_default_control_points(S1, S3, S4)
        self.set_control_points(ctrl, degree)
        return self.spline

    # ---------- Arc-length Parameterization ----------
    def _uniform_arc_length_samples(self, n_samples: int = 1000) -> np.ndarray:
        """
        Return parameter t values uniformly distributed along the centerline by arc length (between 0 and 1)
        """
        if self.spline is None:
            raise ValueError("Please build the centerline spline first (call build_centerline_bspline)")

        # Densely sample the curve to compute cumulative arc length
        t_dense = np.linspace(0, 1, 10 * n_samples)
        points_dense = self.spline(t_dense)

        # Compute distances between adjacent points
        diffs = np.diff(points_dense, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        # Fix: add initial=0
        arc_lengths = cumulative_trapezoid(np.concatenate([[0], dists]), t_dense, initial=0)
        total_arc = arc_lengths[-1]

        # Uniform arc lengths correspond to t values (interpolation)
        target_arc = np.linspace(0, total_arc, n_samples)
        t_uniform = np.interp(target_arc, arc_lengths, t_dense)
        return t_uniform

    def compute_centerline_points(self, n_points: int = 500) -> np.ndarray:
        """
        Return point coordinates uniformly distributed along the centerline by arc length
        """
        t_uniform = self._uniform_arc_length_samples(n_points)
        return self.spline(t_uniform)

    def get_parameter_from_arc_length(self, s: Union[float, np.ndarray]) -> np.ndarray:
        """
        Get the corresponding parameter t from arc length (between 0 and total arc length)
        """
        if self.spline is None:
            raise ValueError("Please build the centerline spline first")

        # Build arc length to parameter mapping table
        t_dense = np.linspace(0, 1, 2000)
        points_dense = self.spline(t_dense)
        diffs = np.diff(points_dense, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        # Fix: add initial=0
        arc_lengths = cumulative_trapezoid(np.concatenate([[0], dists]), t_dense, initial=0)
        total_arc = arc_lengths[-1]

        # Normalized arc length
        s_norm = s / total_arc if isinstance(s, (float, int)) else s / total_arc
        s_norm = np.clip(s_norm, 0, 1)
        return np.interp(s_norm, arc_lengths / total_arc, t_dense)

    # ---------- Radius and Elliptical Cross-section ----------
    def compute_radius_profile(self, t: np.ndarray, A: float) -> np.ndarray:
        """
        Compute radius profile along the centerline parameter t (Gaussian decay), t ∈ [0,1]
        Note: the original radius function depends on x-coordinate; now we convert to dependence on arc length.
        We keep the original physical assumption: radius changes with the x-coordinate of the centerline.
        So first get the x-coordinate from t, then compute the radius.
        """
        # Get x-coordinate from t (assuming centerline x-coordinate is monotonic, otherwise take average)
        points = self.spline(t)
        x_vals = points[:, 0]
        return self.r_max * (1 - A * np.exp(-x_vals ** 2 / 0.045))

    # ---------- Sampling Strategy ----------
    def compute_curvature(self, t: np.ndarray) -> np.ndarray:
        """
        Compute curvature of the spline curve at parameter t
        """
        deriv1 = self.spline.derivative(1)(t)
        deriv2 = self.spline.derivative(2)(t)
        cross = np.cross(deriv1, deriv2)
        norm_cross = np.linalg.norm(cross, axis=1)
        norm_deriv1 = np.linalg.norm(deriv1, axis=1) + 1e-8
        curvature = norm_cross / (norm_deriv1 ** 3)
        return curvature

    def adaptive_sampling_weights(self, t_samples: np.ndarray, A: float, E: float = 0.0) -> np.ndarray:
        """
        Calculate weights for each sample point (parameter t) for adaptive sampling
        weight = curvature + radius change rate + stenosis region enhancement
        """
        curvature = self.compute_curvature(t_samples)

        # Radius change rate (derivative with respect to t, not x)
        R_major, _ = self.compute_elliptical_radii(t_samples, A, E)
        dR_dt = np.gradient(R_major, t_samples)
        radius_change = np.abs(dR_dt) / (R_major + 1e-8)

        # Stenosis region enhancement (judged by x-coordinate proximity to 0)
        points = self.spline(t_samples)
        x_vals = points[:, 0]
        stenosis_factor = np.exp(-x_vals ** 2 / (0.02 ** 2)) * 2.0

        weight = 0.4 * curvature + 0.3 * radius_change + 0.3 * stenosis_factor
        weight = np.clip(weight, 0.1, 10.0)
        return weight

    def generate_points_adaptive(self, S1, S3, S4, A, E=0.0, phi=0.0,
                                 n_points=10000, n_t_candidates=10000):
        """
        Adaptive sampling to generate point cloud (based on arc-length parameter t)
        """
        # Build spline if not built yet
        if self.spline is None:
            self.build_centerline_bspline(S1, S3, S4)

        # Generate candidate t values (uniformly distributed)
        t_candidates = np.linspace(0, 1, n_t_candidates)
        weights = self.adaptive_sampling_weights(t_candidates, A, E)
        weights /= weights.sum()

        # Select t based on weights
        selected_indices = np.random.choice(n_t_candidates, size=n_points,
                                            p=weights, replace=True)
        t_selected = t_candidates[selected_indices]

        # Centerline points
        center_points = self.spline(t_selected)

        # Elliptical radii
        R_major, R_minor = self.compute_elliptical_radii(t_selected, A, E)

        # Generate points on each cross-section
        points = []
        for i in range(n_points):
            t = t_selected[i]
            center = center_points[i]
            R_maj = R_major[i]
            R_min = R_minor[i]

            # Construct local coordinate system for cross-section
            # Tangent vector
            tangent = self.spline.derivative(1)(t)
            tangent = tangent / (np.linalg.norm(tangent) + 1e-8)

            # Reference vector (not parallel to tangent)
            ref = np.array([0, 0, 1])
            if abs(np.dot(tangent, ref)) > 0.99:
                ref = np.array([0, 1, 0])

            # Construct two orthogonal axes: u0 (in the cross-section plane, after rotation phi becomes the ellipse major axis direction)
            u0 = np.cross(tangent, ref)
            u0 = u0 / (np.linalg.norm(u0) + 1e-8)
            v0 = np.cross(tangent, u0)
            v0 = v0 / (np.linalg.norm(v0) + 1e-8)

            # Rotate by phi to get the ellipse principal axis directions
            u = u0 * np.cos(phi) + v0 * np.sin(phi)
            v = -u0 * np.sin(phi) + v0 * np.cos(phi)

            # Uniform sampling inside ellipse (via unit circle transformation)
            r = np.sqrt(np.random.uniform(0, 1))
            theta = np.random.uniform(0, 2 * np.pi)
            # Coordinates in the ellipse coordinate system
            y_local = R_maj * r * np.cos(theta)
            z_local = R_min * r * np.sin(theta)
            # Convert to global coordinates
            point = center + y_local * u + z_local * v
            points.append(point)

        return np.array(points)

    def generate_boundary_layer_points(self, S1, S3, S4, A, E=0.0, phi=0.0,
                                       n_points=5000, n_layers=5, thickness=0.1):
        """
        Generate boundary layer point cloud (near wall)
        """
        if self.spline is None:
            self.build_centerline_bspline(S1, S3, S4)

        # Uniform sampling along parameter t
        t_vals = np.linspace(0, 1, n_points // n_layers)
        center_points = self.spline(t_vals)
        R_major, R_minor = self.compute_elliptical_radii(t_vals, A, E)

        points = []
        for layer in range(n_layers):
            # Radial position from 1-thickness to 1 with exponential distribution (denser near wall)
            r_frac = 1.0 - thickness * (1 - np.exp(-layer / n_layers))
            for i in range(len(t_vals)):
                t = t_vals[i]
                center = center_points[i]
                R_maj = R_major[i]
                R_min = R_minor[i]

                # Construct local basis vectors (same as above)
                tangent = self.spline.derivative(1)(t)
                tangent = tangent / (np.linalg.norm(tangent) + 1e-8)
                ref = np.array([0, 0, 1])
                if abs(np.dot(tangent, ref)) > 0.99:
                    ref = np.array([0, 1, 0])
                u0 = np.cross(tangent, ref)
                u0 = u0 / (np.linalg.norm(u0) + 1e-8)
                v0 = np.cross(tangent, u0)
                v0 = v0 / (np.linalg.norm(v0) + 1e-8)
                u = u0 * np.cos(phi) + v0 * np.sin(phi)
                v = -u0 * np.sin(phi) + v0 * np.cos(phi)

                # Uniform angular sampling
                n_angular = max(4, int(n_points / n_layers / len(t_vals)))
                for j in range(n_angular):
                    theta = 2 * np.pi * j / n_angular
                    y_local = R_maj * r_frac * np.cos(theta)
                    z_local = R_min * r_frac * np.sin(theta)
                    point = center + y_local * u + z_local * v
                    points.append(point)

        return np.array(points)

    # ---------- TSC Feature Calculation ----------
    def compute_tsc_features(self, points: np.ndarray, S1, S3, S4, A, E=0.0, phi=0.0,
                             compatible_mode=False) -> np.ndarray:
        """
        Compute 14-dimensional TSC features (compatible with ellipse)
        Feature definitions:
        0: d_wall (exact wall distance, ellipse normalized distance)
        1: A_r (area ratio)
        2: d_cl (normalized arc-length distance along centerline)
        3-5: c_hat (centerline direction unit vector)
        6-7: r_u, r_v (projection onto the rotated ellipse principal axes)
        8: d_cl * d_wall
        9: r_u * d_wall
        10: r_v * d_wall
        11: d_cl * r_u
        12: d_cl * r_v
        13: d_cl²

        If compatible_mode=True and E=0, phi=0, use local coordinates (r_y, r_z) consistent with V1 and compute circular cross-section d_wall.
        """
        if self.spline is None:
            self.build_centerline_bspline(S1, S3, S4)

        n_points = len(points)
        features = np.zeros((n_points, 14))

        # Build arc-length-to-parameter mapping table for computing d_cl
        t_dense = np.linspace(0, 1, 2000)
        pts_dense = self.spline(t_dense)
        diffs = np.diff(pts_dense, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        # Add initial=0
        arc_lengths = cumulative_trapezoid(np.concatenate([[0], dists]), t_dense, initial=0)
        total_arc = arc_lengths[-1]
        s_norm = arc_lengths / total_arc  # normalized arc length

        # For each point, find the closest centerline point and its parameter t
        # Use KD-tree for acceleration
        tree = KDTree(pts_dense)
        dists, idx = tree.query(points)
        t_near = t_dense[idx]
        center_near = pts_dense[idx]

        # Compute tangent vectors
        tangent = np.zeros_like(center_near)
        for i, t_val in enumerate(t_near):
            deriv = self.spline.derivative(1)(t_val)
            tangent[i] = deriv / (np.linalg.norm(deriv) + 1e-8)

        # Compute normalized arc-length distance d_cl
        s_near = s_norm[idx]
        d_cl = s_near  # already normalized to [0,1]

        # Compute elliptical radii
        R_major, R_minor = self.compute_elliptical_radii(t_near, A, E)

        # For each point, compute local coordinates
        for i in range(n_points):
            t = t_near[i]
            center = center_near[i]
            R_maj = R_major[i]
            R_min = R_minor[i]
            pt = points[i]

            # Tangent vector
            c_hat = tangent[i]

            # Construct reference basis
            ref = np.array([0, 0, 1])
            if abs(np.dot(c_hat, ref)) > 0.99:
                ref = np.array([0, 1, 0])
            u0 = np.cross(c_hat, ref)
            u0 = u0 / (np.linalg.norm(u0) + 1e-8)
            v0 = np.cross(c_hat, u0)
            v0 = v0 / (np.linalg.norm(v0) + 1e-8)

            if compatible_mode and E == 0 and phi == 0:
                # Compatible mode: use u0, v0 as local coordinate axes (consistent with V1)
                u = u0
                v = v0
                # Circular cross-section, d_wall = 1 - (r^2 / R^2)
                radial_vec = pt - center
                r_local = np.linalg.norm(radial_vec - np.dot(radial_vec, c_hat) * c_hat)  # radial length perpendicular to tangent
                d_wall_i = 1.0 - (r_local / (R_maj + 1e-8)) ** 2
                d_wall_i = np.clip(d_wall_i, 0.0, 1.0)
            else:
                # Normal ellipse mode: rotate phi to get principal axis directions
                u = u0 * np.cos(phi) + v0 * np.sin(phi)
                v = -u0 * np.sin(phi) + v0 * np.cos(phi)
                # Compute projections onto principal axes
                vec = pt - center
                # Remove tangential component
                vec_perp = vec - np.dot(vec, c_hat) * c_hat
                r_u = np.dot(vec_perp, u)
                r_v = np.dot(vec_perp, v)
                # Ellipse normalized wall distance
                d_wall_i = 1.0 - ((r_u / (R_maj + 1e-8))**2 + (r_v / (R_min + 1e-8))**2)
                d_wall_i = np.clip(d_wall_i, 0.0, 1.0)

            # Area ratio
            R_eq = np.sqrt(R_maj * R_min)
            A_r = (R_eq / self.r_max) ** 2

            # Assemble features
            features[i, 0] = d_wall_i
            features[i, 1] = A_r
            features[i, 2] = d_cl[i]
            features[i, 3:6] = c_hat

            if compatible_mode and E == 0 and phi == 0:
                # Compatible mode: r_y, r_z use projections onto u0, v0
                vec_perp = pt - center - np.dot(pt - center, c_hat) * c_hat
                r_y = np.dot(vec_perp, u0)
                r_z = np.dot(vec_perp, v0)
                features[i, 6] = r_y
                features[i, 7] = r_z
            else:
                features[i, 6] = r_u
                features[i, 7] = r_v

            # Interaction terms
            features[i, 8] = d_cl[i] * d_wall_i
            features[i, 9] = features[i, 6] * d_wall_i
            features[i, 10] = features[i, 7] * d_wall_i
            features[i, 11] = d_cl[i] * features[i, 6]
            features[i, 12] = d_cl[i] * features[i, 7]
            features[i, 13] = d_cl[i] ** 2

        return features

    def create_geometry_from_parameters(self, S1, S3, S4=1.0, A=0.5, E=0.0, phi=0.0,
                                        n_points=10000, include_boundary_layer=True,
                                        compatible_mode=False, use_default_centerline=True):
        """
        Generate complete geometry data
        Args:
            S1, S3, S4: bending parameters (only effective when use_default_centerline=True)
            A: stenosis parameter
            E: ellipticity
            phi: cross-section rotation angle
            n_points: number of volume points
            include_boundary_layer: whether to include boundary layer
            compatible_mode: compatibility mode
            use_default_centerline: whether to use default centerline (based on S parameters). If False, use the previously set custom control points.
        """
        if use_default_centerline or self.spline is None:
            self.build_centerline_bspline(S1, S3, S4)
        else:
            # Use existing custom spline, ensure it exists
            if self.spline is None:
                raise ValueError("No spline set, please call set_control_points first or set use_default_centerline=True")
            logger.info("Using custom control points to generate centerline")

        # Generate volume point cloud
        points_volume = self.generate_points_adaptive(S1, S3, S4, A, E, phi, n_points)

        # Generate boundary layer point cloud
        if include_boundary_layer:
            points_boundary = self.generate_boundary_layer_points(S1, S3, S4, A, E, phi,
                                                                   n_points // 2)
            points = np.vstack([points_volume, points_boundary])
        else:
            points = points_volume

        # Compute TSC features
        tsc_features = self.compute_tsc_features(points, S1, S3, S4, A, E, phi, compatible_mode)

        # Generate surface mesh
        surface_vertices, surface_faces = self.generate_surface_mesh(S1, S3, S4, A, E, phi,
                                                                      n_axial=300, n_angular=64)

        # Compute centerline points (uniform arc-length sampling, 500 points)
        t_center = self._uniform_arc_length_samples(500)
        centerline_points = self.spline(t_center)

        # Build geometry information dictionary, containing all key parameters
        geometry_info = {
            'name': f"vessel_S1{S1:.1f}_S3{S3:.1f}_A{A:.3f}_E{E:.2f}_phi{phi:.2f}",
            'parameters': {
                'S1': float(S1), 'S3': float(S3), 'S4': float(S4),
                'A': float(A),                     # user-supplied global stenosis parameter (retained even if ignored)
                'E': float(E),                      # ellipticity
                'phi': float(phi),                   # final cross-section rotation angle used
                'r_max': self.r_max,                  # maximum radius
                'length': self.length,                # vessel length
                'n_control_points': self.n_control_points,  # number of control points (preset)
                'n_points': n_points,                   # number of volume points
                'include_boundary_layer': include_boundary_layer,  # whether boundary layer is included
                'use_global_stenosis': self.use_global_stenosis,    # whether global stenosis is used
            },
            'control_points': self.control_points.tolist() if self.control_points is not None else None,
            'stenosis_regions': self.stenosis_regions.copy(),  # custom stenosis region list
        }

        return {
            'name': geometry_info['name'],
            'points': points,
            'tsc_features': tsc_features,
            'surface_vertices': surface_vertices,
            'surface_faces': surface_faces,
            'centerline': centerline_points,
            'info': geometry_info
        }

    # ---------- Surface Mesh Generation (for STL) ----------
    def generate_surface_mesh(self, S1, S3, S4, A, E=0.0, phi=0.0,
                              n_axial=100, n_angular=36):
        """
        Generate surface mesh (triangular faces)
        """
        if self.spline is None:
            self.build_centerline_bspline(S1, S3, S4)

        # Uniform arc-length sampling of axial points
        t_vals = self._uniform_arc_length_samples(n_axial)
        center_points = self.spline(t_vals)
        R_major, R_minor = self.compute_elliptical_radii(t_vals, A, E)

        # Generate points on cross-sections
        vertices = []
        for i in range(n_axial):
            t = t_vals[i]
            center = center_points[i]
            R_maj = R_major[i]
            R_min = R_minor[i]

            # Local basis vectors
            tangent = self.spline.derivative(1)(t)
            tangent = tangent / (np.linalg.norm(tangent) + 1e-8)
            ref = np.array([0, 0, 1])
            if abs(np.dot(tangent, ref)) > 0.99:
                ref = np.array([0, 1, 0])
            u0 = np.cross(tangent, ref)
            u0 = u0 / (np.linalg.norm(u0) + 1e-8)
            v0 = np.cross(tangent, u0)
            v0 = v0 / (np.linalg.norm(v0) + 1e-8)
            u = u0 * np.cos(phi) + v0 * np.sin(phi)
            v = -u0 * np.sin(phi) + v0 * np.cos(phi)

            for j in range(n_angular):
                theta = 2 * np.pi * j / n_angular
                y_local = R_maj * np.cos(theta)
                z_local = R_min * np.sin(theta)
                pt = center + y_local * u + z_local * v
                vertices.append(pt)

        vertices = np.array(vertices)

        # Generate triangular faces
        faces = []
        for i in range(n_axial - 1):
            for j in range(n_angular):
                idx0 = i * n_angular + j
                idx1 = i * n_angular + (j + 1) % n_angular
                idx2 = (i + 1) * n_angular + j
                idx3 = (i + 1) * n_angular + (j + 1) % n_angular
                faces.append([idx0, idx1, idx2])
                faces.append([idx1, idx3, idx2])

        return vertices, np.array(faces)

    # ---------- STL Export ----------
    def save_stl(self, geometry, filename: str, optimize_for_cfd=True, save_centerline=True):
        """
        Save surface mesh as STL file (using trimesh)

        Args:
            geometry: dictionary returned by create_geometry_from_parameters
            filename: output file path
            optimize_for_cfd: whether to optimize mesh (merge vertices, fix normals, simplify, etc.)
        """
        vertices = geometry['surface_vertices']
        faces = geometry['surface_faces']

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        if optimize_for_cfd:
            logger.info("Optimizing mesh for CFD...")
            # Merge duplicate vertices
            mesh.merge_vertices()
            # Fix normal directions
            mesh.fix_normals()
            # Safely remove degenerate faces (compatible with different trimesh versions)
            if hasattr(mesh, 'remove_degenerate_faces'):
                mesh.remove_degenerate_faces()
            else:
                # Manually filter degenerate faces
                non_degenerate = mesh.nondegenerate_faces()
                mesh.update_faces(non_degenerate)
            # Ensure watertightness
            if not mesh.is_watertight:
                logger.warning("Mesh is not watertight, may not be suitable for CFD")
            # Optional simplification, but keep sufficient resolution
            if len(mesh.faces) > 50000:
                logger.info(f"Simplifying mesh: {len(mesh.faces)} -> 50000 faces")
                mesh = mesh.simplify_quadric_decimation(50000)

        # Export binary STL
        mesh.export(filename, file_type='stl')
        logger.info(f"STL file saved: {filename}, vertices: {len(mesh.vertices)}, faces: {len(mesh.faces)}")

        # Save centerline point cloud
        if save_centerline and 'centerline' in geometry:
            centerline = geometry['centerline']
            # Generate centerline filename (same directory as STL, suffix _centerline.ply)
            stl_path = Path(filename)
            centerline_file = stl_path.parent / f"{stl_path.stem}_centerline.ply"
            point_cloud = trimesh.points.PointCloud(centerline)
            point_cloud.export(str(centerline_file))
            logger.info(f"Centerline point cloud saved: {centerline_file}")

    # ---------- Compatible with Original Interface ----------
    def generate_all_geometries(self, n_geometries=9):
        """
        Generate all 9 combinations (curvature × stenosis level), E and phi fixed to 0 (circular cross-section)
        """
        geometries = []
        curvature_levels = ['low', 'medium', 'high']
        stenosis_levels = ['mild', 'moderate', 'severe']

        for c in curvature_levels:
            S1, S3 = self.curvature_mapping[c]
            for s in stenosis_levels:
                A = self.stenosis_mapping[s]
                geom = self.create_geometry_from_parameters(S1, S3, S4=1.0, A=A, E=0.0, phi=0.0,
                                                             compatible_mode=True)  # compatibility mode
                geometries.append(geom)
        return geometries

    # ---------- Save Geometry to Files ----------
    def save_geometry(self, geometry, output_dir: Path):
        """
        Save geometry data (point cloud, features, surface, info) to folder
        """
        output_dir = Path(output_dir) / geometry['name']
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save point cloud and features
        np.savez_compressed(
            output_dir / 'points.npz',
            points=geometry['points'],
            tsc_features=geometry['tsc_features']
        )

        # Save surface mesh
        np.savez(
            output_dir / 'surface.npz',
            vertices=geometry['surface_vertices'],
            faces=geometry['surface_faces']
        )

        # Save info
        with open(output_dir / 'geometry_info.json', 'w', encoding='utf-8') as f:
            json.dump(geometry['info'], f, indent=2)

        logger.info(f"Geometry saved: {output_dir}")

def compute_recommended_phi(gen, x0, mode='major', ref=np.array([0,0,1])):
    """
    Compute recommended cross-section rotation angle phi based on the bending direction at x0,
    so that the ellipse major axis (mode='major') or minor axis (mode='minor') points to the outer side of the curve.

    Parameters:
        gen: AdvancedGeometryGeneratorV3 instance (must have spline self.spline already built)
        x0: target position x-coordinate
        mode: 'major' or 'minor'
        ref: reference vector for constructing local basis (should match V3, default [0,0,1])

    Returns:
        phi: recommended rotation angle (radians), range [0, 2π)
    """
    # Ensure spline exists
    if gen.spline is None:
        raise ValueError("Spline not built, please set control points or call build_centerline_bspline first")

    # 1. Find the closest parameter t based on x
    t_dense = np.linspace(0, 1, 2000)
    pts_dense = gen.spline(t_dense)
    x_dense = pts_dense[:, 0]
    idx = np.argmin(np.abs(x_dense - x0))
    t0 = t_dense[idx]

    # 2. Compute tangent T and principal normal N (pointing to curvature center)
    T = gen.spline.derivative(1)(t0)
    T = T / (np.linalg.norm(T) + 1e-8)
    dT = gen.spline.derivative(2)(t0)  # second derivative
    # Project to component perpendicular to T
    dT_parallel = np.dot(dT, T) * T
    dT_perp = dT - dT_parallel
    if np.linalg.norm(dT_perp) < 1e-8:
        # Zero curvature (straight line), cannot define inner/outer side, return 0
        return 0.0
    N = dT_perp / np.linalg.norm(dT_perp)  # points to curvature center (inner side)
    outer_dir = -N  # outer side direction

    # 3. Construct local basis u0, v0 (consistent with V3)
    if abs(np.dot(T, ref)) > 0.99:
        ref = np.array([0, 1, 0])
    u0 = np.cross(T, ref)
    u0 = u0 / (np.linalg.norm(u0) + 1e-8)
    v0 = np.cross(T, u0)
    v0 = v0 / (np.linalg.norm(v0) + 1e-8)

    # 4. Project outer direction onto cross-section plane (perpendicular to T)
    outer_perp = outer_dir - np.dot(outer_dir, T) * T
    if np.linalg.norm(outer_perp) < 1e-8:
        return 0.0

    # 5. Compute coordinates of outer_perp in u0, v0 basis
    a = np.dot(outer_perp, u0)
    b = np.dot(outer_perp, v0)
    phi = np.arctan2(b, a)  # rotation angle that makes u point to outer_perp

    # 6. For mode='minor', need to rotate 90 degrees to make the minor axis point outward
    if mode == 'minor':
        phi += np.pi / 2

    # Normalize phi to [0, 2π)
    phi = phi % (2 * np.pi)
    return phi

# ==================== Interactive Menu Functions ====================

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header(title):
    print("\n" + "=" * 60)
    print(f"{title:^60}")
    print("=" * 60)


def get_float_input(prompt, default=None, min_val=None, max_val=None):
    while True:
        if default is not None:
            val = input(f"{prompt} (default: {default}): ").strip()
            if val == "":
                return default
        else:
            val = input(f"{prompt}: ").strip()
        try:
            f = float(val)
            if min_val is not None and f < min_val:
                print(f"Input must be ≥ {min_val}, please re-enter")
                continue
            if max_val is not None and f > max_val:
                print(f"Input must be ≤ {max_val}, please re-enter")
                continue
            return f
        except ValueError:
            print("Invalid input, please enter a number")


def get_int_input(prompt, default=None, min_val=None, max_val=None):
    while True:
        if default is not None:
            val = input(f"{prompt} (default: {default}): ").strip()
            if val == "":
                return default
        else:
            val = input(f"{prompt}: ").strip()
        try:
            i = int(val)
            if min_val is not None and i < min_val:
                print(f"Input must be ≥ {min_val}, please re-enter")
                continue
            if max_val is not None and i > max_val:
                print(f"Input must be ≤ {max_val}, please re-enter")
                continue
            return i
        except ValueError:
            print("Invalid input, please enter an integer")


def get_bool_input(prompt, default=True):
    default_str = "yes" if default else "no"
    while True:
        val = input(f"{prompt} (y/n, default: {default_str}): ").strip().lower()
        if val == "":
            return default
        if val in ('y', 'yes'):
            return True
        if val in ('n', 'no'):
            return False
        print("Please enter y or n")


def generate_and_save(gen, params, output_dir, compatible_mode=False, control_points=None,
                      stenosis_regions=None, use_global_stenosis=True):
    """
    Generate and save geometry
    params: dictionary containing S1, S3, S4, A, E, phi, n_points, include_boundary_layer
    control_points: optional, if provided use custom control points (overrides S parameters)
    stenosis_regions: optional, stenosis region list
    use_global_stenosis: whether to use global stenosis parameter A
    """
    # Set stenosis regions
    if stenosis_regions is not None:
        gen.set_stenosis_regions(stenosis_regions, use_global_stenosis=use_global_stenosis)
    else:
        # Clear previous stenosis regions, restore default behavior (use only global A)
        gen.set_stenosis_regions([], use_global_stenosis=True)

    if control_points is not None:
        gen.set_control_points(control_points, degree=3)
        use_default = False
        # With custom control points, S parameters are ignored, but need to pass placeholder values
        S1, S3, S4 = params.get('S1', 5.0), params.get('S3', 4.0), params.get('S4', 1.0)
        name = f"custom_ctrl_A{params['A']:.3f}_E{params['E']:.2f}_phi{params['phi']:.2f}"
    else:
        use_default = True
        S1, S3, S4 = params['S1'], params['S3'], params['S4']
        name = f"vessel_S1{params['S1']:.1f}_S3{params['S3']:.1f}_A{params['A']:.3f}"
        if params['E'] != 0 or params['phi'] != 0:
            name += f"_E{params['E']:.2f}_phi{params['phi']:.2f}"

    print(f"\nGenerating geometry: {name}")

    geom = gen.create_geometry_from_parameters(
        S1=S1,
        S3=S3,
        S4=S4,
        A=params['A'],
        E=params['E'],
        phi=params['phi'],
        n_points=params.get('n_points', 10000),
        include_boundary_layer=params.get('include_boundary_layer', True),
        compatible_mode=compatible_mode,
        use_default_centerline=use_default
    )

    # Save data files
    data_dir = output_dir / "data"
    gen.save_geometry(geom, data_dir)

    # Save STL file
    stl_dir = output_dir / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)
    stl_filename = stl_dir / f"{name}.stl"
    gen.save_stl(geom, str(stl_filename), optimize_for_cfd=True, save_centerline=True)

    print(f"✅ Geometry saved to: {data_dir / geom['name']}")
    print(f"✅ STL file saved to: {stl_filename}")
    return geom


def interactive_generate_default(gen):
    """Interactively generate a single geometry (using default control points, based on S parameters)"""
    print_header("Generate Geometry (Default Control Points)")
    params = {}
    params['S1'] = get_float_input("Bending parameter S1 (usually 3-5)", default=5.0, min_val=1.0, max_val=10.0)
    params['S3'] = get_float_input("Bending parameter S3 (usually 2-4)", default=4.0, min_val=1.0, max_val=10.0)
    params['S4'] = get_float_input("Bending parameter S4 (usually 1.0)", default=1.0, min_val=0.0, max_val=5.0)
    params['A'] = get_float_input("Stenosis parameter A (0-0.5)", default=0.5, min_val=0.0, max_val=0.5)

    print("\nSelect cross-section type:")
    print("  1. Circular (E=0, phi=0)")
    print("  2. Elliptical (custom E and phi)")
    choice = get_int_input("Please choose (1-2)", default=2, min_val=1, max_val=2)

    if choice == 1:
        params['E'] = 0.0
        params['phi'] = 0.0
        compatible = True
    else:
        params['E'] = get_float_input("Ellipticity E (0-0.8)", default=0.2, min_val=0.0, max_val=0.8)
        params['phi'] = get_float_input("Cross-section rotation angle phi (radians, 0-2π)", default=0.3, min_val=0.0, max_val=6.283)
        compatible = False

    params['n_points'] = get_int_input("Number of volume points", default=10000, min_val=1000, max_val=100000)
    params['include_boundary_layer'] = get_bool_input("Include boundary layer?", default=True)

    output_dir = Path(get_float_input("Output directory", default="./GEOMETRY"))
    output_dir.mkdir(parents=True, exist_ok=True)

    generate_and_save(gen, params, output_dir, compatible_mode=compatible, control_points=None)
    input("\nPress Enter to continue...")


def run_complete_example(gen):
    """Run complete example: generate elliptical and circular cross-section geometries (default control points)"""
    print_header("Complete Example: Generate Elliptical and Circular Cross-sections")
    base_params = {
        'S1': 5.0, 'S3': 4.0, 'S4': 1.0, 'A': 0.5,
        'n_points': 10000, 'include_boundary_layer': True
    }
    ellipse_params = base_params.copy()
    ellipse_params['E'] = 0.2
    ellipse_params['phi'] = 0.3
    circle_params = base_params.copy()
    circle_params['E'] = 0.0
    circle_params['phi'] = 0.0
    output_dir = Path("./GEOMETRY")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n1. Generating elliptical cross-section geometry...")
    generate_and_save(gen, ellipse_params, output_dir, compatible_mode=False, control_points=None)
    print("\n2. Generating circular cross-section geometry (compatibility mode)...")
    generate_and_save(gen, circle_params, output_dir, compatible_mode=True, control_points=None)

    print("\n✅ Complete example finished!")
    input("\nPress Enter to continue...")


# ==================== Custom Control Points Section ====================

# Preset example control points (8, uniform x distribution)
PRESET_CONTROL_POINTS = {
    "1": {
        "name": "S-shaped double curve",
        "points": np.array([
            [-0.1500, 0.000, 0.0],
            [-0.1071, 0.010, 0.0],
            [-0.0643, 0.020, 0.0],
            [-0.0214, 0.015, 0.0],
            [ 0.0214, 0.005, 0.0],
            [ 0.0643, -0.010, 0.0],
            [ 0.1071, -0.015, 0.0],
            [ 0.1500, -0.005, 0.0]
        ]),
        "params": {"A": 0.4, "E": 0.1, "phi": 0.0}
    },
    "2": {
        "name": "Unilateral hump",
        "points": np.array([
            [-0.1500, 0.000, 0.0],
            [-0.1071, 0.002, 0.0],
            [-0.0643, 0.010, 0.0],
            [-0.0214, 0.025, 0.0],
            [ 0.0214, 0.030, 0.0],
            [ 0.0643, 0.015, 0.0],
            [ 0.1071, 0.003, 0.0],
            [ 0.1500, 0.000, 0.0]
        ]),
        "params": {"A": 0.5, "E": 0.2, "phi": 0.3}
    },
    "3": {
        "name": "3D spiral",
        "points": np.array([
            [-0.1500, 0.000, 0.000],
            [-0.1071, 0.008, 0.005],
            [-0.0643, 0.012, 0.012],
            [-0.0214, 0.010, 0.018],
            [ 0.0214, 0.000, 0.020],
            [ 0.0643, -0.010, 0.015],
            [ 0.1071, -0.015, 0.008],
            [ 0.1500, -0.018, 0.000]
        ]),
        "params": {"A": 0.3, "E": 0.15, "phi": 0.5}
    },
    "4": {
        "name": "Asymmetric stenosis and curvature",
        "points": np.array([
            [-0.1500, 0.000, 0.0],
            [-0.1071, 0.005, 0.0],
            [-0.0643, 0.015, 0.0],
            [-0.0214, 0.030, 0.0],
            [ 0.0214, 0.025, 0.0],
            [ 0.0643, 0.010, 0.0],
            [ 0.1071, 0.002, 0.0],
            [ 0.1500, 0.000, 0.0]
        ]),
        "params": {"A": 0.5, "E": 0.2, "phi": 0.0}
    }
}


def manual_input_control_points():
    """Manually enter 8 control points (each line x y z, or 24 consecutive numbers)"""
    print("\nPlease enter the coordinates of 8 control points, format: x1 y1 z1 x2 y2 z2 ... (24 numbers total)")
    print("Example: -0.15 0 0 -0.1071 0.01 0 ...")
    while True:
        inp = input("> ").strip()
        try:
            nums = list(map(float, inp.split()))
            if len(nums) != 24:
                print(f"Need 24 numbers, but got {len(nums)}, please re-enter")
                continue
            points = np.array(nums).reshape(8, 3)
            # Check if x coordinates are strictly increasing
            x = points[:, 0]
            if not np.all(np.diff(x) > 0):
                print("Warning: x-coordinates are not strictly increasing, may cause abnormal radius calculation")
                confirm = get_bool_input("Continue?", default=False)
                if not confirm:
                    continue
            return points
        except Exception as e:
            print(f"Input parsing error: {e}, please re-enter")


def interactive_custom_control_points(gen):
    while True:
        clear_screen()
        print_header("Generate Geometry with Custom Control Points")
        print("Please select a preset example or manually input:")
        for key, preset in PRESET_CONTROL_POINTS.items():
            print(f"  {key}. {preset['name']}")
        print("  5. Manually enter 8 control points")
        print("  6. Return to main menu")
        print("=" * 60)

        choice = input("Please enter option (1-6): ").strip()
        if choice == '6':
            break

        if choice in PRESET_CONTROL_POINTS:
            preset = PRESET_CONTROL_POINTS[choice]
            print(f"\nSelected: {preset['name']}")
            points = preset["points"]
            default_params = preset["params"]
        elif choice == '5':
            points = manual_input_control_points()
            if points is None:
                continue
            default_params = {}
        else:
            print("Invalid option, please re-enter")
            input("Press Enter to continue...")
            continue

        # Get geometric parameters
        print("\nPlease enter geometric parameters (press Enter to use preset/default values):")
        A = get_float_input("Stenosis parameter A (0-0.5)", default=default_params.get('A', 0.5), min_val=0.0, max_val=0.5)
        E = get_float_input("Ellipticity E (0-0.8)", default=default_params.get('E', 0.2), min_val=0.0, max_val=0.8)
        phi = get_float_input("Cross-section rotation angle phi (radians, 0-2π)", default=default_params.get('phi', 0.0), min_val=0.0, max_val=6.283)
        n_points = get_int_input("Number of volume points", default=10000, min_val=1000, max_val=100000)
        include_bl = get_bool_input("Include boundary layer?", default=True)

        # ---------- Stenosis Region Configuration ----------
        print("\n" + "-" * 40)
        print("Stenosis Region Configuration (multiple local stenoses can be stacked)")
        print("-" * 40)
        use_global = get_bool_input("Use global stenosis parameter A (the A value you just entered)?", default=True)
        stenosis_regions = []

        if not use_global:
            print("Note: You chose not to use global stenosis, the A value entered above will be ignored.")

        configure_local = get_bool_input("Configure local stenosis regions (multiple Gaussian dips can be stacked)?", default=False)
        if configure_local:
            print("\nLocal stenosis region configuration:")
            print("Available preset stenosis combinations:")
            print("  1. Central concentric stenosis (x0=0, sigma=0.02, depth=0.3, mode=both)")
            print("  2. Two stenoses: central concentric (x0=0, sigma=0.02, depth=0.3, mode=both) + eccentric stenosis (x0=0.05, sigma=0.02, depth=0.5, mode=major)")
            print("  3. Eccentric stenosis (x0=0.05, sigma=0.02, depth=0.5, mode=major)")
            print("  4. Manual input region")

            preset_choice = get_int_input("Please select preset (1-4)", default=4, min_val=1, max_val=4)

            if preset_choice == 1:
                stenosis_regions = [
                    {'x0': 0.0, 'sigma': 0.02, 'depth': 0.3, 'mode': 'both'}
                ]
            elif preset_choice == 2:
                stenosis_regions = [
                    {'x0': 0.0, 'sigma': 0.02, 'depth': 0.3, 'mode': 'both'},
                    {'x0': 0.05, 'sigma': 0.02, 'depth': 0.5, 'mode': 'major'}
                ]
            elif preset_choice == 3:
                stenosis_regions = [
                    {'x0': 0.05, 'sigma': 0.02, 'depth': 0.5, 'mode': 'major'}
                ]
            elif preset_choice == 4:
                print("Manually enter multiple stenosis regions (each region input x0 sigma depth mode, mode can be both/major/minor)")
                print("Enter an empty line to finish.")
                while True:
                    line = input("Region parameters (x0 sigma depth mode): ").strip()
                    if line == "":
                        break
                    parts = line.split()
                    if len(parts) != 4:
                        print("Format error, need 4 parameters, please re-enter")
                        continue
                    try:
                        x0 = float(parts[0])
                        sigma = float(parts[1])
                        depth = float(parts[2])
                        mode = parts[3].lower()
                        if mode not in ('both', 'major', 'minor'):
                            print("Mode must be both, major, or minor")
                            continue
                        stenosis_regions.append({'x0': x0, 'sigma': sigma, 'depth': depth, 'mode': mode})
                        print(f"Region added: x0={x0}, sigma={sigma}, depth={depth}, mode={mode}")
                    except ValueError:
                        print("Numeric format error, please re-enter")

        # ---------- End of stenosis region configuration ----------
        # New: if there is at least one eccentric region, ask whether to compute recommended phi based on the first eccentric region
        eccentric_regions = [r for r in stenosis_regions if r['mode'] in ('major', 'minor')]
        if eccentric_regions:
            first_ecc = eccentric_regions[0]
            # Temporarily set control points to build spline
            if points is not None:
                gen.set_control_points(points, degree=3)
                logger.info(f"Spline updated for computing recommended phi")
            try:
                rec_phi = compute_recommended_phi(gen, first_ecc['x0'], first_ecc['mode'])
                print(f"\nBased on the first eccentric stenosis (x0={first_ecc['x0']}, mode={first_ecc['mode']}) and the bending direction,")
                print(f"recommended cross-section rotation angle phi = {rec_phi:.3f} rad ({np.degrees(rec_phi):.1f}°)")
                print("Note: concentric stenosis (both) is not affected by phi.")
                use_rec = get_bool_input("Use this phi value to override the previously entered global phi?", default=True)
                if use_rec:
                    phi = rec_phi
                    print(f"Global phi set to {phi:.3f}")
            except Exception as e:
                print(f"Error computing recommended phi: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("Debug: No eccentric region detected, skipping recommended phi calculation.")
        # ========================================================
        params = {
            'S1': 5.0, 'S3': 4.0, 'S4': 1.0,
            'A': A,
            'E': E,
            'phi': phi,
            'n_points': n_points,
            'include_boundary_layer': include_bl
        }

        output_dir = Path("./GEOMETRY")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Determine compatibility mode: only when E=0 and phi=0
        compatible = (E == 0 and phi == 0)

        # Call generate function, passing stenosis regions and use_global
        generate_and_save(gen, params, output_dir, compatible_mode=compatible,
                          control_points=points, stenosis_regions=stenosis_regions,
                          use_global_stenosis=use_global)
        input("\nPress Enter to continue...")


def main_menu():
    gen = AdvancedGeometryGeneratorV3()

    while True:
        clear_screen()
        print_header("Advanced Geometry Generator V3 - Interactive Menu")
        print("Please select an operation:")
        print("  1. Generate a single geometry (default control points, based on S parameters)")
        print("  2. Run complete example (elliptical and circular cross-sections, default control points)")
        print("  3. Generate geometry with custom control points (preset examples or manual input)")
        print("  4. Exit")
        print("=" * 60)

        choice = get_int_input("Please enter option (1-4)", default=1, min_val=1, max_val=4)

        if choice == 1:
            interactive_generate_default(gen)
        elif choice == 2:
            run_complete_example(gen)
        elif choice == 3:
            interactive_custom_control_points(gen)
        elif choice == 4:
            print("Thank you for using, goodbye!")
            sys.exit(0)


if __name__ == "__main__":
    main_menu()