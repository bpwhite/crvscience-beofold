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

//! Per-residue C-alpha Root-Mean-Square Fluctuation (`RMSF`), crystallographic-equivalent
//! Debye-Waller `B`-factors (`B_i = (8 * pi^2 / 3) * RMSF_i^2`), and per-residue native-contact
//! formation profiles (`Q_res`) with Horn (1987) quaternion optimal superposition.

use crate::clustering::{ConformationalFrame, MicrostateClustering, MsmError};
use crate::transition::{cyclic_jacobi_symmetric_eigen, ReversibleMsmModel};
use fold_physics::{native_ca_contact_pairs, ProteinTopology};
use fold_proto::ProjectManifest;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Per-residue flexibility and folding-core participation metrics.
#[derive(Debug, Clone)]
pub struct ResidueFlexibilityProfile {
    pub residue_index: usize,
    pub chain_id: char,
    pub res_seq: i32,
    pub res_name: String,
    /// Ensemble C-alpha RMSF (`Angstrom`) after Horn quaternion optimal superposition.
    pub ensemble_rmsf_ang: f64,
    /// Crystallographic-equivalent Debye-Waller B-factor (`Angstrom^2`).
    pub b_factor_ang2: f64,
    /// Per-residue native C-alpha contact formation fraction (`[0.0, 1.0]`).
    pub ensemble_q_res: f64,
    /// Number of native C-alpha contact pairs involving this residue.
    pub native_contact_degree: usize,
    /// Per-macrostate C-alpha RMSF (`Angstrom`) aligned to `msm.macrostates`.
    pub macrostate_rmsf_ang: Vec<f64>,
    /// True if residue exhibits high native-contact stability (`Q_res >= 0.70`) and below-average RMSF.
    pub is_folding_core: bool,
}

/// Ensemble-wide per-residue flexibility and folding-core audit report.
#[derive(Debug, Clone)]
pub struct MsmRmsfAudit {
    pub project_name: String,
    pub residue_count: usize,
    pub frame_count: usize,
    pub native_contact_pair_count: usize,
    pub mean_rmsf_ang: f64,
    pub max_rmsf_ang: f64,
    pub mean_b_factor_ang2: f64,
    pub most_flexible_residue: String,
    pub most_rigid_residue: String,
    pub folding_core_count: usize,
    pub residues: Vec<ResidueFlexibilityProfile>,
}

/// Converts C-alpha RMSF (`Angstrom`) to Debye-Waller crystallographic B-factor (`Angstrom^2`).
#[inline]
pub fn rmsf_to_b_factor(rmsf_ang: f64) -> f64 {
    if !rmsf_ang.is_finite() || rmsf_ang <= 0.0 {
        return 0.0;
    }
    (8.0 * PI * PI / 3.0) * rmsf_ang * rmsf_ang
}

fn centroid_3d(pts: &[[f64; 3]]) -> [f64; 3] {
    if pts.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0f64; 3];
    for p in pts {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    let inv = 1.0 / (pts.len() as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

/// Superimposes `mobile` onto `reference` via Horn (1987) 4x4 quaternion eigendecomposition
/// and returns the aligned coordinates in the reference frame.
pub fn horn_align_coords(reference: &[[f64; 3]], mobile: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = reference.len().min(mobile.len());
    if n == 0 {
        return Vec::new();
    }
    let c_ref = centroid_3d(&reference[..n]);
    let c_mob = centroid_3d(&mobile[..n]);

    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut sxz = 0.0;
    let mut syx = 0.0;
    let mut syy = 0.0;
    let mut syz = 0.0;
    let mut szx = 0.0;
    let mut szy = 0.0;
    let mut szz = 0.0;

    for i in 0..n {
        let mx = mobile[i][0] - c_mob[0];
        let my = mobile[i][1] - c_mob[1];
        let mz = mobile[i][2] - c_mob[2];
        let rx = reference[i][0] - c_ref[0];
        let ry = reference[i][1] - c_ref[1];
        let rz = reference[i][2] - c_ref[2];

        sxx += mx * rx;
        sxy += mx * ry;
        sxz += mx * rz;
        syx += my * rx;
        syy += my * ry;
        syz += my * rz;
        szx += mz * rx;
        szy += mz * ry;
        szz += mz * rz;
    }

    // Horn 4x4 symmetric Davenport K-matrix
    let k = vec![
        vec![sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        vec![syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        vec![szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        vec![sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    let (evals, evecs) = cyclic_jacobi_symmetric_eigen(&k);
    let best_col = evals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut q0 = evecs.first().and_then(|row| row.get(best_col)).copied().unwrap_or(1.0);
    let mut q1 = evecs.get(1).and_then(|row| row.get(best_col)).copied().unwrap_or(0.0);
    let mut q2 = evecs.get(2).and_then(|row| row.get(best_col)).copied().unwrap_or(0.0);
    let mut q3 = evecs.get(3).and_then(|row| row.get(best_col)).copied().unwrap_or(0.0);
    let norm = (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt();
    if norm > 1.0e-12 {
        q0 /= norm;
        q1 /= norm;
        q2 /= norm;
        q3 /= norm;
    } else {
        q0 = 1.0;
        q1 = 0.0;
        q2 = 0.0;
        q3 = 0.0;
    }

    let r = [
        [
            1.0 - 2.0 * (q2 * q2 + q3 * q3),
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            1.0 - 2.0 * (q1 * q1 + q3 * q3),
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        ],
    ];

    let mut out = Vec::with_capacity(n);
    for pt in mobile.iter().take(n) {
        let dx = pt[0] - c_mob[0];
        let dy = pt[1] - c_mob[1];
        let dz = pt[2] - c_mob[2];
        out.push([
            r[0][0] * dx + r[0][1] * dy + r[0][2] * dz + c_ref[0],
            r[1][0] * dx + r[1][1] * dy + r[1][2] * dz + c_ref[1],
            r[2][0] * dx + r[2][1] * dy + r[2][2] * dz + c_ref[2],
        ]);
    }
    out
}

fn compute_rmsf_for_subset(
    ca_coords: &[Vec<[f64; 3]>],
    frame_indices: &[usize],
    ref_frame_idx: usize,
) -> Vec<f64> {
    let m = ca_coords.first().map(|v| v.len()).unwrap_or(0);
    if m == 0 || frame_indices.is_empty() {
        return vec![0.0; m];
    }
    let ref_coords = ca_coords
        .get(ref_frame_idx)
        .or_else(|| frame_indices.first().and_then(|&i| ca_coords.get(i)));
    let Some(ref_coords) = ref_coords else {
        return vec![0.0; m];
    };

    let mut aligned: Vec<Vec<[f64; 3]>> = Vec::with_capacity(frame_indices.len());
    let mut mean_pos = vec![[0.0f64; 3]; m];
    for &f_idx in frame_indices {
        if let Some(coords) = ca_coords.get(f_idx) {
            let al = horn_align_coords(ref_coords, coords);
            for (k, p) in al.iter().enumerate() {
                mean_pos[k][0] += p[0];
                mean_pos[k][1] += p[1];
                mean_pos[k][2] += p[2];
            }
            aligned.push(al);
        }
    }
    if aligned.is_empty() {
        return vec![0.0; m];
    }
    let inv_n = 1.0 / (aligned.len() as f64);
    for p in &mut mean_pos {
        p[0] *= inv_n;
        p[1] *= inv_n;
        p[2] *= inv_n;
    }

    let mut rmsf = vec![0.0f64; m];
    for k in 0..m {
        let mut sq = 0.0;
        for al in &aligned {
            let dx = al[k][0] - mean_pos[k][0];
            let dy = al[k][1] - mean_pos[k][1];
            let dz = al[k][2] - mean_pos[k][2];
            sq += dx * dx + dy * dy + dz * dz;
        }
        rmsf[k] = (sq * inv_n).max(0.0).sqrt();
    }
    rmsf
}

/// Computes per-residue C-alpha RMSF, Debye-Waller B-factors, per-macrostate RMSF,
/// and per-residue native-contact formation (`Q_res`) across the MSM ensemble.
pub fn compute_per_residue_rmsf_audit(
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> MsmRmsfAudit {
    let ca_indices: Vec<usize> = topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| if a.is_ca { Some(idx) } else { None })
        .collect();
    let m = ca_indices.len();
    if m == 0 || frames.is_empty() {
        return MsmRmsfAudit {
            project_name: manifest.name.clone(),
            residue_count: m,
            frame_count: frames.len(),
            native_contact_pair_count: 0,
            mean_rmsf_ang: 0.0,
            max_rmsf_ang: 0.0,
            mean_b_factor_ang2: 0.0,
            most_flexible_residue: "N/A".to_string(),
            most_rigid_residue: "N/A".to_string(),
            folding_core_count: 0,
            residues: Vec::new(),
        };
    }

    let native_ref_idx = frames
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.rmsd_to_lowest_energy_ang
                .partial_cmp(&b.rmsd_to_lowest_energy_ang)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.potential_energy_kcal
                        .partial_cmp(&b.potential_energy_kcal)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let ca_coords: Vec<Vec<[f64; 3]>> = frames
        .iter()
        .map(|f| {
            ca_indices
                .iter()
                .map(|&atom_idx| {
                    let p = f
                        .positions_angstrom
                        .get(atom_idx)
                        .copied()
                        .unwrap_or([0.0; 3]);
                    [p[0] as f64, p[1] as f64, p[2] as f64]
                })
                .collect()
        })
        .collect();

    let all_indices: Vec<usize> = (0..frames.len()).collect();
    let ensemble_rmsf = compute_rmsf_for_subset(&ca_coords, &all_indices, native_ref_idx);

    // Map atom_idx -> ca ordinal (0..m) for native contact aggregation
    let mut atom_to_ca = vec![None; topology.atoms.len()];
    for (ca_ord, &atom_idx) in ca_indices.iter().enumerate() {
        if let Some(slot) = atom_to_ca.get_mut(atom_idx) {
            *slot = Some(ca_ord);
        }
    }
    let native_pairs = native_ca_contact_pairs(
        topology,
        &frames[native_ref_idx].positions_angstrom,
        8.0,
    );
    let mut contact_degree = vec![0usize; m];
    let mut q_res_accum = vec![0.0f64; m];
    for &(ai, aj) in &native_pairs {
        let (Some(ci), Some(cj)) = (
            atom_to_ca.get(ai).copied().flatten(),
            atom_to_ca.get(aj).copied().flatten(),
        ) else {
            continue;
        };
        let ref_c = &ca_coords[native_ref_idx];
        let rdx = ref_c[ci][0] - ref_c[cj][0];
        let rdy = ref_c[ci][1] - ref_c[cj][1];
        let rdz = ref_c[ci][2] - ref_c[cj][2];
        let r0 = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt();
        contact_degree[ci] += 1;
        contact_degree[cj] += 1;
        let mut formed_sum = 0.0f64;
        for coords in &ca_coords {
            let dx = coords[ci][0] - coords[cj][0];
            let dy = coords[ci][1] - coords[cj][1];
            let dz = coords[ci][2] - coords[cj][2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            // Best-Hummer-Eaton smooth native contact function (beta = 5.0 A^-1, lambda = 1.8)
            let q_ij = 1.0 / (1.0 + (5.0_f64 * (dist - 1.8 * r0)).exp());
            formed_sum += q_ij;
        }
        let mean_q_ij = formed_sum / (ca_coords.len() as f64);
        q_res_accum[ci] += mean_q_ij;
        q_res_accum[cj] += mean_q_ij;
    }

    // Per-macrostate RMSF
    let mut macro_rmsf_list: Vec<Vec<f64>> = Vec::with_capacity(msm.macrostates.len());
    for mac in &msm.macrostates {
        let mut subset = Vec::new();
        for (f_idx, &micro) in clustering.frame_assignments.iter().enumerate() {
            if mac.member_microstates.contains(&micro) {
                subset.push(f_idx);
            }
        }
        if subset.is_empty() {
            subset.push(mac.representative_frame_idx.min(frames.len() - 1));
        }
        macro_rmsf_list.push(compute_rmsf_for_subset(
            &ca_coords,
            &subset,
            mac.representative_frame_idx,
        ));
    }

    let mean_rmsf_ang = ensemble_rmsf.iter().sum::<f64>() / (m as f64);
    let max_rmsf_ang = ensemble_rmsf
        .iter()
        .copied()
        .fold(0.0f64, |acc, v| acc.max(v));

    let mut residues = Vec::with_capacity(m);
    let mut sum_b = 0.0;
    let mut folding_core_count = 0usize;
    let mut best_flex = (0usize, -1.0f64);
    let mut best_rigid = (0usize, f64::INFINITY);

    for (k, &atom_idx) in ca_indices.iter().enumerate() {
        let atom = &topology.atoms[atom_idx];
        let rmsf_val = ensemble_rmsf[k];
        let b_val = rmsf_to_b_factor(rmsf_val);
        sum_b += b_val;
        let q_res = if contact_degree[k] > 0 {
            (q_res_accum[k] / (contact_degree[k] as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let is_core = contact_degree[k] > 0 && q_res >= 0.70 && rmsf_val <= mean_rmsf_ang * 1.05;
        if is_core {
            folding_core_count += 1;
        }
        if rmsf_val > best_flex.1 {
            best_flex = (k, rmsf_val);
        }
        if rmsf_val < best_rigid.1 {
            best_rigid = (k, rmsf_val);
        }
        let macro_vals: Vec<f64> = macro_rmsf_list
            .iter()
            .map(|mr| mr.get(k).copied().unwrap_or(0.0))
            .collect();
        residues.push(ResidueFlexibilityProfile {
            residue_index: k,
            chain_id: atom.chain_id,
            res_seq: atom.res_seq,
            res_name: atom.res_name.clone(),
            ensemble_rmsf_ang: rmsf_val,
            b_factor_ang2: b_val,
            ensemble_q_res: q_res,
            native_contact_degree: contact_degree[k],
            macrostate_rmsf_ang: macro_vals,
            is_folding_core: is_core,
        });
    }

    let format_res = |idx: usize| -> String {
        residues
            .get(idx)
            .map(|r| format!("{}:{}{}", r.chain_id, r.res_name, r.res_seq))
            .unwrap_or_else(|| "N/A".to_string())
    };

    MsmRmsfAudit {
        project_name: manifest.name.clone(),
        residue_count: m,
        frame_count: frames.len(),
        native_contact_pair_count: native_pairs.len(),
        mean_rmsf_ang,
        max_rmsf_ang,
        mean_b_factor_ang2: sum_b / (m as f64),
        most_flexible_residue: format_res(best_flex.0),
        most_rigid_residue: format_res(best_rigid.0),
        folding_core_count,
        residues,
    }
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

pub fn format_rmsf_audit_json(audit: &MsmRmsfAudit) -> String {
    let mut s = String::with_capacity(2048);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"project_name\": \"{}\",", json_escape(&audit.project_name));
    let _ = writeln!(s, "  \"residue_count\": {},", audit.residue_count);
    let _ = writeln!(s, "  \"frame_count\": {},", audit.frame_count);
    let _ = writeln!(
        s,
        "  \"native_contact_pair_count\": {},",
        audit.native_contact_pair_count
    );
    let _ = writeln!(s, "  \"mean_rmsf_ang\": {:.6},", audit.mean_rmsf_ang);
    let _ = writeln!(s, "  \"max_rmsf_ang\": {:.6},", audit.max_rmsf_ang);
    let _ = writeln!(s, "  \"mean_b_factor_ang2\": {:.6},", audit.mean_b_factor_ang2);
    let _ = writeln!(
        s,
        "  \"most_flexible_residue\": \"{}\",",
        json_escape(&audit.most_flexible_residue)
    );
    let _ = writeln!(
        s,
        "  \"most_rigid_residue\": \"{}\",",
        json_escape(&audit.most_rigid_residue)
    );
    let _ = writeln!(s, "  \"folding_core_count\": {},", audit.folding_core_count);
    let _ = writeln!(s, "  \"residues\": [");
    for (idx, r) in audit.residues.iter().enumerate() {
        let comma = if idx + 1 < audit.residues.len() { "," } else { "" };
        let mac_str: Vec<String> = r
            .macrostate_rmsf_ang
            .iter()
            .map(|v| format!("{:.6}", v))
            .collect();
        let _ = writeln!(
            s,
            "    {{\"residue_index\": {}, \"chain_id\": \"{}\", \"res_seq\": {}, \"res_name\": \"{}\", \"ensemble_rmsf_ang\": {:.6}, \"b_factor_ang2\": {:.6}, \"ensemble_q_res\": {:.6}, \"native_contact_degree\": {}, \"is_folding_core\": {}, \"macrostate_rmsf_ang\": [{}]}}{}",
            r.residue_index,
            r.chain_id,
            r.res_seq,
            json_escape(&r.res_name),
            r.ensemble_rmsf_ang,
            r.b_factor_ang2,
            r.ensemble_q_res,
            r.native_contact_degree,
            r.is_folding_core,
            mac_str.join(", "),
            comma
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

pub fn format_rmsf_audit_csv(audit: &MsmRmsfAudit) -> String {
    let n_mac = audit
        .residues
        .first()
        .map(|r| r.macrostate_rmsf_ang.len())
        .unwrap_or(0);
    let mut s = String::with_capacity(1024);
    let mut header = String::from(
        "residue_index,chain_id,res_seq,res_name,ensemble_rmsf_ang,b_factor_ang2,ensemble_q_res,native_contact_degree,is_folding_core",
    );
    for m in 0..n_mac {
        let _ = write!(header, ",macrostate_{}_rmsf_ang", m);
    }
    let _ = writeln!(s, "{}", header);
    for r in &audit.residues {
        let _ = write!(
            s,
            "{},{},{},{},{:.6},{:.6},{:.6},{},{}",
            r.residue_index,
            r.chain_id,
            r.res_seq,
            r.res_name,
            r.ensemble_rmsf_ang,
            r.b_factor_ang2,
            r.ensemble_q_res,
            r.native_contact_degree,
            r.is_folding_core
        );
        for m in 0..n_mac {
            let v = r.macrostate_rmsf_ang.get(m).copied().unwrap_or(0.0);
            let _ = write!(s, ",{:.6}", v);
        }
        let _ = writeln!(s);
    }
    s
}

/// Computes and writes `rmsf_audit.json` and `rmsf_audit.csv` into `out_dir`.
pub fn export_per_residue_rmsf_audit(
    out_dir: &Path,
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> Result<(PathBuf, PathBuf, MsmRmsfAudit), MsmError> {
    fs::create_dir_all(out_dir)?;
    let audit = compute_per_residue_rmsf_audit(manifest, topology, frames, clustering, msm);
    let json_path = out_dir.join("rmsf_audit.json");
    let csv_path = out_dir.join("rmsf_audit.csv");

    let mut jf = BufWriter::new(File::create(&json_path)?);
    jf.write_all(format_rmsf_audit_json(&audit).as_bytes())?;
    jf.flush()?;

    let mut cf = BufWriter::new(File::create(&csv_path)?);
    cf.write_all(format_rmsf_audit_csv(&audit).as_bytes())?;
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
    fn rmsf_b_factor_and_horn_alignment_are_exact_under_rigid_motion() {
        let base = vec![
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [3.8, 3.8, 0.0],
            [0.0, 3.8, 2.5],
        ];
        // Apply 90-degree rotation around Z + translation [12, -5, 7]
        let moved: Vec<[f64; 3]> = base
            .iter()
            .map(|p| [-p[1] + 12.0, p[0] - 5.0, p[2] + 7.0])
            .collect();
        let aligned = horn_align_coords(&base, &moved);
        for (a, b) in aligned.iter().zip(base.iter()) {
            let err = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(err < 1.0e-6, "rigid alignment residual too high: {err}");
        }
        let b1 = rmsf_to_b_factor(1.0);
        assert!((b1 - 8.0 * PI * PI / 3.0).abs() < 1.0e-12);
        assert_eq!(rmsf_to_b_factor(-0.5), 0.0);
        assert_eq!(rmsf_to_b_factor(f64::NAN), 0.0);
    }

    #[test]
    fn per_residue_rmsf_audit_detects_loop_flexibility_and_formats_outputs() {
        let (topo, base_coords) = ProteinTopology::build_trp_cage_seed();
        let mut frames = Vec::new();
        for g in 0..8u32 {
            let mut pos = base_coords.clone();
            // Perturb C-terminal tail more strongly than rigid helix core
            for (idx, atom) in topo.atoms.iter().enumerate() {
                let amp = if atom.res_seq >= 16 { 0.45 } else { 0.04 };
                let phase = (g as f32) * 0.9 + (atom.res_seq as f32) * 0.3;
                pos[idx][0] += amp * phase.sin();
                pos[idx][1] += amp * phase.cos();
            }
            frames.push(ConformationalFrame {
                frame_idx: g as usize,
                wu_id: WorkUnitId::new(1, 0, 0, g),
                chain_step: g,
                checkpoint_blake3: [g as u8; 32],
                temperature_kelvin: 300.0,
                potential_energy_kcal: -25.0 + (g as f64) * 0.5,
                rg_angstrom: 7.2 + (g as f64) * 0.05,
                sasa_angstrom2: 1450.0,
                rmsd_to_seed_ang: (g as f64) * 0.12,
                rmsd_to_lowest_energy_ang: (g as f64) * 0.12,
                positions_angstrom: pos,
            });
        }
        let manifest = ProjectManifest {
            project_id: 1,
            name: topo.name.clone(),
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
            max_generations: 8,
        };
        let rmsd_mat = compute_pairwise_rmsd_matrix(&topo, &frames);
        let clustering = cluster_conformations_kmedoids(&frames, &rmsd_mat, 3, None);
        let msm = estimate_reversible_msm(&frames, &clustering, 1, 0.2, 300.0, 2)
            .expect("reversible msm");
        let audit = compute_per_residue_rmsf_audit(&manifest, &topo, &frames, &clustering, &msm);
        assert_eq!(audit.residue_count, topo.residue_count as usize);
        assert!(audit.mean_rmsf_ang > 0.0 && audit.max_rmsf_ang >= audit.mean_rmsf_ang);
        let core_avg = audit
            .residues
            .iter()
            .filter(|r| r.res_seq <= 10)
            .map(|r| r.ensemble_rmsf_ang)
            .sum::<f64>()
            / 10.0;
        let tail_avg = audit
            .residues
            .iter()
            .filter(|r| r.res_seq >= 16)
            .map(|r| r.ensemble_rmsf_ang)
            .sum::<f64>()
            / 5.0;
        assert!(
            tail_avg > core_avg * 2.0,
            "expected flexible tail ({tail_avg:.3}) > 2x core ({core_avg:.3})"
        );
        let json = format_rmsf_audit_json(&audit);
        assert!(json.contains("\"mean_b_factor_ang2\""));
        assert!(json.contains("\"folding_core_count\""));
        let csv = format_rmsf_audit_csv(&audit);
        assert!(csv.starts_with("residue_index,chain_id,res_seq,res_name,ensemble_rmsf_ang"));
        assert_eq!(csv.lines().count(), audit.residue_count + 1);
    }
}
