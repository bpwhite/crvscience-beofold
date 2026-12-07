// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Essential Dynamics (Horn-superimposed Cartesian C-alpha PCA), Hess (2000) Cosine Content
//! sampling convergence diagnostic, Brüschweiler (1995) Mode Collectivity (`kappa`),
//! Schlitter (1993) Quasiharmonic Configurational Entropy (`S_qh`), and per-macrostate
//! `PC1`/`PC2` projection centroids.

use crate::clustering::{ConformationalFrame, MicrostateClustering, MsmError};
use crate::rmsf::horn_align_coords;
use crate::transition::{cyclic_jacobi_symmetric_eigen, ReversibleMsmModel};
use fold_physics::ProteinTopology;
use fold_proto::ProjectManifest;
use std::f64::consts::{E, PI};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Summary metrics for one collective Cartesian C-alpha Principal Component (`PC_k`).
#[derive(Debug, Clone)]
pub struct PrincipalModeSummary {
    /// 1-based principal mode index (`1` = PC1, `2` = PC2, ...).
    pub mode_index: usize,
    /// Variance along this mode (`Å^2`).
    pub eigenvalue_ang2: f64,
    /// Fraction of total Cartesian C-alpha variance explained by this mode (`[0.0, 1.0]`).
    pub variance_fraction: f64,
    /// Cumulative explained variance fraction through this mode (`[0.0, 1.0]`).
    pub cumulative_variance: f64,
    /// Hess (2000) cosine content `c_k` in `[0.0, 1.0]` (`c_1 < 0.5` indicates converged basin sampling).
    pub cosine_content: f64,
    /// Brüschweiler (1995) collectivity index `kappa` in `[1/N, 1.0]` (fraction of residues moving coherently).
    pub collectivity_kappa: f64,
    /// Residue label with the largest squared displacement weight in this mode.
    pub top_contributing_residue: String,
}

/// Per-macrostate centroid and spread in the `(PC1, PC2)` essential subspace.
#[derive(Debug, Clone)]
pub struct MacrostatePcProjection {
    pub macro_id: usize,
    pub biophysical_label: String,
    pub frame_count: usize,
    pub mean_pc1_ang: f64,
    pub std_pc1_ang: f64,
    pub mean_pc2_ang: f64,
    pub std_pc2_ang: f64,
}

/// Complete Essential Dynamics (PCA), Convergence & Quasiharmonic Entropy Audit.
#[derive(Debug, Clone)]
pub struct MsmEssentialDynamicsAudit {
    pub project_name: String,
    pub residue_count: usize,
    pub frame_count: usize,
    pub ref_temp_kelvin: f64,
    /// Total trace of the C-alpha Cartesian covariance matrix (`Å^2`).
    pub total_variance_ang2: f64,
    pub pc1_variance_fraction: f64,
    pub top3_variance_fraction: f64,
    pub pc1_cosine_content: f64,
    pub pc2_cosine_content: f64,
    pub mean_top3_collectivity: f64,
    /// Schlitter (1993) C-alpha quasiharmonic configurational entropy (`J / (mol * K)`).
    pub schlitter_entropy_j_mol_k: f64,
    /// Entropic free-energy contribution `T * S_qh` (`kcal/mol`) at `ref_temp_kelvin`.
    pub schlitter_ts_kcal_mol: f64,
    pub convergence_verdict: String,
    pub top_modes: Vec<PrincipalModeSummary>,
    pub macrostate_projections: Vec<MacrostatePcProjection>,
}

fn residue_label(topology: &ProteinTopology, ca_atom_idx: usize, fallback_idx: usize) -> String {
    topology
        .atoms
        .get(ca_atom_idx)
        .map(|a| format!("{}{}", a.res_name.trim(), a.res_seq))
        .unwrap_or_else(|| format!("RES{}", fallback_idx + 1))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Computes Hess (2000) cosine content `c_k` for a 1D principal-component time series `proj`.
pub fn compute_hess_cosine_content(proj: &[f64], mode_index: usize) -> f64 {
    let n = proj.len();
    if n < 2 || mode_index == 0 {
        return 0.0;
    }
    let denom: f64 = proj.iter().map(|&p| p * p).sum();
    if denom <= 1e-18 {
        return 0.0;
    }
    let t_max = (n - 1) as f64;
    let k = mode_index as f64;
    let mut num = 0.0f64;
    for (i, &p) in proj.iter().enumerate() {
        let angle = k * PI * (i as f64) / t_max;
        num += angle.cos() * p;
    }
    ((2.0 / (n as f64)) * (num * num) / denom).clamp(0.0, 1.0)
}

/// Computes Brüschweiler (1995) collectivity `kappa` in `[1/N, 1.0]` for a 3N unit eigenvector.
pub fn compute_mode_collectivity(eigenvector_3n: &[f64], n_res: usize) -> f64 {
    if n_res == 0 || eigenvector_3n.len() < 3 * n_res {
        return 0.0;
    }
    let mut weights = Vec::with_capacity(n_res);
    let mut sum_w = 0.0f64;
    for i in 0..n_res {
        let vx = eigenvector_3n[3 * i];
        let vy = eigenvector_3n[3 * i + 1];
        let vz = eigenvector_3n[3 * i + 2];
        let w = vx * vx + vy * vy + vz * vz;
        weights.push(w);
        sum_w += w;
    }
    if sum_w <= 1e-18 {
        return 0.0;
    }
    let mut h = 0.0f64;
    for w in weights {
        let p = w / sum_w;
        if p > 1e-18 {
            h -= p * p.ln();
        }
    }
    (h.exp() / (n_res as f64)).clamp(1.0 / (n_res as f64), 1.0)
}

/// Computes Schlitter (1993) quasiharmonic configurational entropy (`J / (mol * K)`)
/// from C-alpha Cartesian covariance eigenvalues (`Å^2`) at `temp_kelvin`.
pub fn compute_schlitter_entropy_j_mol_k(eigenvalues_ang2: &[f64], temp_kelvin: f64) -> f64 {
    let t = temp_kelvin.max(1.0);
    // Physical constants (SI):
    const R_GAS_J_MOL_K: f64 = 8.314_462_618;
    const K_B_SI: f64 = 1.380_649e-23;
    const HBAR_SI: f64 = 1.054_571_817e-34;
    // C-alpha carbon atomic mass in kg (12.011 u * 1.6605390666e-27 kg/u)
    const M_CA_KG: f64 = 12.011 * 1.660_539_066_6e-27;
    const ANG2_TO_M2: f64 = 1.0e-20;

    let prefactor = (K_B_SI * t * E * E) / (HBAR_SI * HBAR_SI) * M_CA_KG * ANG2_TO_M2;
    let mut sum_ln = 0.0f64;
    for &lam in eigenvalues_ang2 {
        if lam > 1e-12 {
            sum_ln += (1.0 + prefactor * lam).ln();
        }
    }
    0.5 * R_GAS_J_MOL_K * sum_ln
}

/// Computes Essential Dynamics (Cartesian C-alpha PCA), Hess cosine content, Brüschweiler
/// collectivity, Schlitter quasiharmonic entropy, and per-macrostate `(PC1, PC2)` centroids.
pub fn compute_essential_dynamics_audit(
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> MsmEssentialDynamicsAudit {
    let ca_indices: Vec<usize> = topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| if a.is_ca { Some(idx) } else { None })
        .collect();
    let n_res = ca_indices.len();
    let m_frames = frames.len();
    let ref_temp = msm.reference_temp_kelvin.max(1.0);

    if n_res == 0 || m_frames < 2 {
        return MsmEssentialDynamicsAudit {
            project_name: manifest.name.clone(),
            residue_count: n_res,
            frame_count: m_frames,
            ref_temp_kelvin: ref_temp,
            total_variance_ang2: 0.0,
            pc1_variance_fraction: 0.0,
            top3_variance_fraction: 0.0,
            pc1_cosine_content: 0.0,
            pc2_cosine_content: 0.0,
            mean_top3_collectivity: 0.0,
            schlitter_entropy_j_mol_k: 0.0,
            schlitter_ts_kcal_mol: 0.0,
            convergence_verdict: "Insufficient Frames".to_string(),
            top_modes: Vec::new(),
            macrostate_projections: Vec::new(),
        };
    }

    let labels: Vec<String> = ca_indices
        .iter()
        .enumerate()
        .map(|(i, &atom_idx)| residue_label(topology, atom_idx, i))
        .collect();

    let extract_ca = |frame: &ConformationalFrame| -> Vec<[f64; 3]> {
        ca_indices
            .iter()
            .map(|&idx| {
                frame
                    .positions_angstrom
                    .get(idx)
                    .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
                    .unwrap_or([0.0, 0.0, 0.0])
            })
            .collect()
    };

    let ref_ca = extract_ca(&frames[0]);
    let mut aligned: Vec<Vec<[f64; 3]>> = Vec::with_capacity(m_frames);
    for frame in frames {
        let ca = extract_ca(frame);
        aligned.push(horn_align_coords(&ref_ca, &ca));
    }

    let d = 3 * n_res;
    let inv_m = 1.0 / (m_frames as f64);
    let mut mean_vec = vec![0.0f64; d];
    for ca in &aligned {
        for (i, p) in ca.iter().enumerate() {
            mean_vec[3 * i] += p[0];
            mean_vec[3 * i + 1] += p[1];
            mean_vec[3 * i + 2] += p[2];
        }
    }
    for v in &mut mean_vec {
        *v *= inv_m;
    }

    // Centered coordinate matrix X (m_frames x d)
    let mut x_mat = vec![vec![0.0f64; d]; m_frames];
    for (t, ca) in aligned.iter().enumerate() {
        for (i, p) in ca.iter().enumerate() {
            x_mat[t][3 * i] = p[0] - mean_vec[3 * i];
            x_mat[t][3 * i + 1] = p[1] - mean_vec[3 * i + 1];
            x_mat[t][3 * i + 2] = p[2] - mean_vec[3 * i + 2];
        }
    }

    // Exact eigendecomposition via smaller of dual Gram (m x m) or covariance (d x d)
    let (all_evals, mode_evecs, mode_projs) = if m_frames <= d {
        let mut gram = vec![vec![0.0f64; m_frames]; m_frames];
        for i in 0..m_frames {
            for j in i..m_frames {
                let mut dot = 0.0f64;
                for c in 0..d {
                    dot += x_mat[i][c] * x_mat[j][c];
                }
                let val = dot * inv_m;
                gram[i][j] = val;
                gram[j][i] = val;
            }
        }
        let (evals, u_vecs) = cyclic_jacobi_symmetric_eigen(&gram);
        let n_keep = evals.len().min(6);
        let mut evecs = Vec::with_capacity(n_keep);
        let mut projs = Vec::with_capacity(n_keep);
        for k in 0..n_keep {
            let lam = evals[k].max(0.0);
            let mut v_k = vec![0.0f64; d];
            for t in 0..m_frames {
                let ut = u_vecs[t][k];
                for c in 0..d {
                    v_k[c] += x_mat[t][c] * ut;
                }
            }
            let norm = v_k.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm > 1e-12 {
                for x in &mut v_k {
                    *x /= norm;
                }
            }
            let mut p_k = Vec::with_capacity(m_frames);
            for t in 0..m_frames {
                let mut dot = 0.0f64;
                for c in 0..d {
                    dot += x_mat[t][c] * v_k[c];
                }
                p_k.push(dot);
            }
            let _ = lam;
            evecs.push(v_k);
            projs.push(p_k);
        }
        (evals, evecs, projs)
    } else {
        let mut cov = vec![vec![0.0f64; d]; d];
        for i in 0..d {
            for j in i..d {
                let mut dot = 0.0f64;
                for row in &x_mat {
                    dot += row[i] * row[j];
                }
                let val = dot * inv_m;
                cov[i][j] = val;
                cov[j][i] = val;
            }
        }
        let (evals, v_mat) = cyclic_jacobi_symmetric_eigen(&cov);
        let n_keep = evals.len().min(6);
        let mut evecs = Vec::with_capacity(n_keep);
        let mut projs = Vec::with_capacity(n_keep);
        for k in 0..n_keep {
            let mut v_k = vec![0.0f64; d];
            for c in 0..d {
                v_k[c] = v_mat[c][k];
            }
            let mut p_k = Vec::with_capacity(m_frames);
            for row in &x_mat {
                let mut dot = 0.0f64;
                for c in 0..d {
                    dot += row[c] * v_k[c];
                }
                p_k.push(dot);
            }
            evecs.push(v_k);
            projs.push(p_k);
        }
        (evals, evecs, projs)
    };

    let positive_evals: Vec<f64> = all_evals.iter().copied().filter(|&v| v > 1e-12).collect();
    let total_variance_ang2: f64 = positive_evals.iter().sum();

    let mut top_modes = Vec::with_capacity(mode_evecs.len());
    let mut cum_var = 0.0f64;
    for k in 0..mode_evecs.len() {
        let lam = all_evals.get(k).copied().unwrap_or(0.0).max(0.0);
        let var_frac = if total_variance_ang2 > 1e-18 {
            (lam / total_variance_ang2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        cum_var = (cum_var + var_frac).min(1.0);
        let cosine_content = compute_hess_cosine_content(&mode_projs[k], k + 1);
        let collectivity_kappa = compute_mode_collectivity(&mode_evecs[k], n_res);

        // Identify highest-contributing residue in this mode
        let mut best_res = 0usize;
        let mut best_w = -1.0f64;
        for i in 0..n_res {
            let vx = mode_evecs[k][3 * i];
            let vy = mode_evecs[k][3 * i + 1];
            let vz = mode_evecs[k][3 * i + 2];
            let w = vx * vx + vy * vy + vz * vz;
            if w > best_w {
                best_w = w;
                best_res = i;
            }
        }
        let top_contributing_residue = labels
            .get(best_res)
            .cloned()
            .unwrap_or_else(|| format!("RES{}", best_res + 1));

        top_modes.push(PrincipalModeSummary {
            mode_index: k + 1,
            eigenvalue_ang2: lam,
            variance_fraction: var_frac,
            cumulative_variance: cum_var,
            cosine_content,
            collectivity_kappa,
            top_contributing_residue,
        });
    }

    let pc1_variance_fraction = top_modes.first().map(|m| m.variance_fraction).unwrap_or(0.0);
    let top3_variance_fraction = top_modes
        .iter()
        .take(3)
        .map(|m| m.variance_fraction)
        .sum::<f64>()
        .min(1.0);
    let pc1_cosine_content = top_modes.first().map(|m| m.cosine_content).unwrap_or(0.0);
    let pc2_cosine_content = top_modes.get(1).map(|m| m.cosine_content).unwrap_or(0.0);
    let top3_count = top_modes.len().min(3);
    let mean_top3_collectivity = if top3_count > 0 {
        top_modes
            .iter()
            .take(3)
            .map(|m| m.collectivity_kappa)
            .sum::<f64>()
            / (top3_count as f64)
    } else {
        0.0
    };

    let schlitter_entropy_j_mol_k = compute_schlitter_entropy_j_mol_k(&positive_evals, ref_temp);
    let schlitter_ts_kcal_mol = (ref_temp * schlitter_entropy_j_mol_k) / 4184.0;

    let convergence_verdict = if pc1_cosine_content < 0.50 {
        "Converged Basin Sampling"
    } else if pc1_cosine_content < 0.75 {
        "Quasi-Diffusive Sampling"
    } else {
        "Random-Walk Diffusive"
    }
    .to_string();

    // Per-macrostate PC1/PC2 centroids
    let pc1_series = mode_projs.first();
    let pc2_series = mode_projs.get(1);
    let mut macrostate_projections = Vec::with_capacity(msm.macrostates.len());
    for mac in &msm.macrostates {
        let mut pc1_vals = Vec::new();
        let mut pc2_vals = Vec::new();
        for (frame_idx, &orig_micro) in clustering.frame_assignments.iter().enumerate() {
            if let Some(Some(active_idx)) = msm.orig_to_active.get(orig_micro) {
                if msm.microstate_to_macrostate.get(*active_idx).copied() == Some(mac.macro_id) {
                    if let Some(s1) = pc1_series.and_then(|s| s.get(frame_idx)) {
                        pc1_vals.push(*s1);
                    }
                    if let Some(s2) = pc2_series.and_then(|s| s.get(frame_idx)) {
                        pc2_vals.push(*s2);
                    }
                }
            }
        }
        let fc = pc1_vals.len();
        let mean_and_std = |vals: &[f64]| -> (f64, f64) {
            if vals.is_empty() {
                return (0.0, 0.0);
            }
            let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
            let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64);
            (mean, var.sqrt())
        };
        let (mean_pc1_ang, std_pc1_ang) = mean_and_std(&pc1_vals);
        let (mean_pc2_ang, std_pc2_ang) = mean_and_std(&pc2_vals);
        macrostate_projections.push(MacrostatePcProjection {
            macro_id: mac.macro_id,
            biophysical_label: mac.biophysical_label.clone(),
            frame_count: fc,
            mean_pc1_ang,
            std_pc1_ang,
            mean_pc2_ang,
            std_pc2_ang,
        });
    }

    MsmEssentialDynamicsAudit {
        project_name: manifest.name.clone(),
        residue_count: n_res,
        frame_count: m_frames,
        ref_temp_kelvin: ref_temp,
        total_variance_ang2,
        pc1_variance_fraction,
        top3_variance_fraction,
        pc1_cosine_content,
        pc2_cosine_content,
        mean_top3_collectivity,
        schlitter_entropy_j_mol_k,
        schlitter_ts_kcal_mol,
        convergence_verdict,
        top_modes,
        macrostate_projections,
    }
}

/// Formats an [`MsmEssentialDynamicsAudit`] as deterministic JSON.
pub fn format_essential_dynamics_json(audit: &MsmEssentialDynamicsAudit) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("{\n");
    let _ = writeln!(
        out,
        "  \"project_name\": \"{}\",",
        json_escape(&audit.project_name)
    );
    let _ = writeln!(out, "  \"residue_count\": {},", audit.residue_count);
    let _ = writeln!(out, "  \"frame_count\": {},", audit.frame_count);
    let _ = writeln!(out, "  \"ref_temp_kelvin\": {:.2},", audit.ref_temp_kelvin);
    let _ = writeln!(
        out,
        "  \"total_variance_ang2\": {:.6},",
        audit.total_variance_ang2
    );
    let _ = writeln!(
        out,
        "  \"pc1_variance_fraction\": {:.6},",
        audit.pc1_variance_fraction
    );
    let _ = writeln!(
        out,
        "  \"top3_variance_fraction\": {:.6},",
        audit.top3_variance_fraction
    );
    let _ = writeln!(
        out,
        "  \"pc1_cosine_content\": {:.6},",
        audit.pc1_cosine_content
    );
    let _ = writeln!(
        out,
        "  \"pc2_cosine_content\": {:.6},",
        audit.pc2_cosine_content
    );
    let _ = writeln!(
        out,
        "  \"mean_top3_collectivity\": {:.6},",
        audit.mean_top3_collectivity
    );
    let _ = writeln!(
        out,
        "  \"schlitter_entropy_j_mol_k\": {:.4},",
        audit.schlitter_entropy_j_mol_k
    );
    let _ = writeln!(
        out,
        "  \"schlitter_ts_kcal_mol\": {:.4},",
        audit.schlitter_ts_kcal_mol
    );
    let _ = writeln!(
        out,
        "  \"convergence_verdict\": \"{}\",",
        json_escape(&audit.convergence_verdict)
    );
    out.push_str("  \"top_modes\": [\n");
    for (idx, m) in audit.top_modes.iter().enumerate() {
        let comma = if idx + 1 < audit.top_modes.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"mode\": {}, \"eigenvalue_ang2\": {:.6}, \"variance_fraction\": {:.6}, \"cumulative_variance\": {:.6}, \"cosine_content\": {:.6}, \"collectivity_kappa\": {:.6}, \"top_residue\": \"{}\"}}{}",
            m.mode_index,
            m.eigenvalue_ang2,
            m.variance_fraction,
            m.cumulative_variance,
            m.cosine_content,
            m.collectivity_kappa,
            json_escape(&m.top_contributing_residue),
            comma
        );
    }
    out.push_str("  ],\n");
    out.push_str("  \"macrostate_projections\": [\n");
    for (idx, mp) in audit.macrostate_projections.iter().enumerate() {
        let comma = if idx + 1 < audit.macrostate_projections.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "    {{\"macro_id\": {}, \"label\": \"{}\", \"frame_count\": {}, \"mean_pc1_ang\": {:.4}, \"std_pc1_ang\": {:.4}, \"mean_pc2_ang\": {:.4}, \"std_pc2_ang\": {:.4}}}{}",
            mp.macro_id,
            json_escape(&mp.biophysical_label),
            mp.frame_count,
            mp.mean_pc1_ang,
            mp.std_pc1_ang,
            mp.mean_pc2_ang,
            mp.std_pc2_ang,
            comma
        );
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Formats principal mode metrics as a clean CSV table.
pub fn format_essential_dynamics_csv(audit: &MsmEssentialDynamicsAudit) -> String {
    let mut out = String::from(
        "mode_index,eigenvalue_ang2,variance_fraction,cumulative_variance,cosine_content,collectivity_kappa,top_contributing_residue\n",
    );
    for m in &audit.top_modes {
        let _ = writeln!(
            out,
            "{},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            m.mode_index,
            m.eigenvalue_ang2,
            m.variance_fraction,
            m.cumulative_variance,
            m.cosine_content,
            m.collectivity_kappa,
            m.top_contributing_residue
        );
    }
    out
}

/// Computes and exports `essential_dynamics.json` and `essential_dynamics.csv` into `out_dir`.
pub fn export_essential_dynamics_audit(
    out_dir: &Path,
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> Result<(PathBuf, PathBuf, MsmEssentialDynamicsAudit), MsmError> {
    fs::create_dir_all(out_dir)?;
    let audit = compute_essential_dynamics_audit(manifest, topology, frames, clustering, msm);

    let json_path = out_dir.join("essential_dynamics.json");
    let csv_path = out_dir.join("essential_dynamics.csv");

    let mut jf = BufWriter::new(File::create(&json_path)?);
    jf.write_all(format_essential_dynamics_json(&audit).as_bytes())?;
    jf.flush()?;

    let mut cf = BufWriter::new(File::create(&csv_path)?);
    cf.write_all(format_essential_dynamics_csv(&audit).as_bytes())?;
    cf.flush()?;

    Ok((json_path, csv_path, audit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::{cluster_conformations_kmedoids, compute_pairwise_rmsd_matrix};
    use crate::transition::estimate_reversible_msm;
    use fold_proto::WorkUnitId;

    #[test]
    fn essential_dynamics_captures_collective_mode_and_finite_schlitter_entropy() {
        let (topo, base_coords) = ProteinTopology::build_trp_cage_seed();
        let manifest = ProjectManifest {
            project_id: 1,
            name: "TrpCage_PCA_Test".to_string(),
            sequence: topo.sequence_one_letter.clone(),
            topology_blake3: [0u8; 32],
            initial_coords_blake3: [0u8; 32],
            atom_count: topo.atoms.len() as u32,
            residue_count: topo.residue_count,
            temp_ladder_kelvin: vec![300.0],
            dt_fs: 2.0,
            friction_per_ps: 1.0,
            steps_per_gen: 100,
            num_clones_per_run: 1,
            max_generations: 16,
        };

        let mut frames = Vec::new();
        for t in 0..16u32 {
            let mut pos = base_coords.clone();
            // Coherent sinusoidal opening along x on C-terminal half + small y perturbation
            let phase = (t as f32) * 0.65;
            let amp = 2.4 * phase.sin();
            for (idx, a) in topo.atoms.iter().enumerate() {
                if a.res_seq > 10 {
                    pos[idx][0] += amp;
                    pos[idx][1] += 0.35 * (phase * 2.0).cos();
                }
            }
            frames.push(ConformationalFrame {
                frame_idx: t as usize,
                wu_id: WorkUnitId::new(1, 0, 0, t),
                chain_step: t,
                checkpoint_blake3: [t as u8; 32],
                temperature_kelvin: 300.0,
                potential_energy_kcal: -20.0,
                rg_angstrom: 7.5 + 0.2 * (amp.abs() as f64),
                sasa_angstrom2: 1450.0,
                rmsd_to_seed_ang: amp.abs() as f64,
                rmsd_to_lowest_energy_ang: amp.abs() as f64,
                positions_angstrom: pos,
            });
        }

        let rmsd_mat = compute_pairwise_rmsd_matrix(&topo, &frames);
        let clustering = cluster_conformations_kmedoids(&frames, &rmsd_mat, 4, None);
        let msm = estimate_reversible_msm(&frames, &clustering, 1, 0.2, 300.0, 2)
            .expect("synthetic reversible MSM");

        let audit = compute_essential_dynamics_audit(&manifest, &topo, &frames, &clustering, &msm);
        assert_eq!(audit.residue_count, 20);
        assert_eq!(audit.frame_count, 16);
        assert!(audit.total_variance_ang2 > 0.5);
        assert!(audit.pc1_variance_fraction > 0.70);
        assert!(audit.top3_variance_fraction >= audit.pc1_variance_fraction);
        assert!((0.0..=1.0).contains(&audit.pc1_cosine_content));
        assert!((0.05..=1.0).contains(&audit.mean_top3_collectivity));
        assert!(audit.schlitter_entropy_j_mol_k > 0.0 && audit.schlitter_entropy_j_mol_k.is_finite());
        assert!(audit.schlitter_ts_kcal_mol > 0.0 && audit.schlitter_ts_kcal_mol.is_finite());
        assert!(!audit.top_modes.is_empty());

        let json = format_essential_dynamics_json(&audit);
        let csv = format_essential_dynamics_csv(&audit);
        assert!(json.contains("\"schlitter_entropy_j_mol_k\""));
        assert!(json.contains("\"pc1_cosine_content\""));
        assert!(csv.starts_with("mode_index,eigenvalue_ang2,variance_fraction"));
    }

    #[test]
    fn hess_cosine_content_distinguishes_diffusive_drift_from_oscillation() {
        // Pure half-cosine drift has c_1 close to 1.0
        let n = 64;
        let drift: Vec<f64> = (0..n)
            .map(|i| (PI * (i as f64) / ((n - 1) as f64)).cos())
            .collect();
        let c_drift = compute_hess_cosine_content(&drift, 1);
        assert!(c_drift > 0.90, "expected c_1 > 0.90 for cosine drift, got {}", c_drift);

        // High-frequency oscillation has near-zero c_1
        let osc: Vec<f64> = (0..n)
            .map(|i| (8.0 * PI * (i as f64) / ((n - 1) as f64)).sin())
            .collect();
        let c_osc = compute_hess_cosine_content(&osc, 1);
        assert!(c_osc < 0.10, "expected c_1 < 0.10 for fast oscillation, got {}", c_osc);
    }
}
