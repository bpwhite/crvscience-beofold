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

//! Per-macrostate and ensemble conformational order parameters:
//! fraction of native contacts (`Q`), backbone `(phi, psi)` + C-alpha secondary-structure
//! composition (`Helix / Sheet / Coil %`), intra-macrostate C-alpha RMSD spread, and SASA/R_g digests.

use crate::clustering::{ConformationalFrame, MicrostateClustering, MsmError};
use crate::transition::ReversibleMsmModel;
use fold_physics::{
    compute_ca_rmsd, fraction_native_contacts, native_ca_contact_pairs, ProteinTopology,
};
use fold_proto::ProjectManifest;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackboneSsClass {
    Helix,
    Sheet,
    Coil,
}

#[derive(Debug, Clone)]
pub struct MacrostateStructuralMetrics {
    pub macro_id: usize,
    pub biophysical_label: String,
    pub frame_count: usize,
    pub stationary_population: f64,
    pub free_energy_kcal: f64,
    pub mean_q_native: f64,
    pub min_q_native: f64,
    pub max_q_native: f64,
    pub rep_q_native: f64,
    pub helix_pct: f64,
    pub sheet_pct: f64,
    pub coil_pct: f64,
    pub mean_intra_rmsd_ang: f64,
    pub mean_rg_ang: f64,
    pub mean_sasa_ang2: f64,
    pub mean_potential_kcal: f64,
    pub mean_committor: f64,
}

#[derive(Debug, Clone)]
pub struct MsmStructuralAudit {
    pub project_name: String,
    pub residue_count: u32,
    pub native_reference_frame_idx: usize,
    pub native_contact_pair_count: usize,
    pub ensemble_mean_q_native: f64,
    pub ensemble_mean_helix_pct: f64,
    pub ensemble_mean_sheet_pct: f64,
    pub ensemble_mean_coil_pct: f64,
    pub macrostates: Vec<MacrostateStructuralMetrics>,
}

#[inline]
fn dist3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dihedral_deg(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> Option<f32> {
    let b0 = [p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]];
    let b1 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let b2 = [p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]];
    let b1_len = (dot3(b1, b1)).sqrt();
    if b1_len < 1.0e-5 {
        return None;
    }
    let b1n = [b1[0] / b1_len, b1[1] / b1_len, b1[2] / b1_len];
    let v = [
        b0[0] - dot3(b0, b1n) * b1n[0],
        b0[1] - dot3(b0, b1n) * b1n[1],
        b0[2] - dot3(b0, b1n) * b1n[2],
    ];
    let w = [
        b2[0] - dot3(b2, b1n) * b1n[0],
        b2[1] - dot3(b2, b1n) * b1n[1],
        b2[2] - dot3(b2, b1n) * b1n[2],
    ];
    let x = dot3(v, w);
    let y = dot3(cross3(b1n, v), w);
    if x.abs() < 1.0e-6 && y.abs() < 1.0e-6 {
        return None;
    }
    Some(y.atan2(x).to_degrees())
}

/// Classifies each C-alpha residue into Helix, Sheet, or Coil using backbone `(phi, psi)`
/// dihedrals and local C-alpha geometry with minimum run-length smoothing (`>= 3` helix, `>= 2` sheet).
pub fn classify_backbone_ss_fractions(
    topology: &ProteinTopology,
    positions: &[[f32; 3]],
) -> (f64, f64, f64) {
    let ca_indices: Vec<usize> = topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| if a.is_ca { Some(idx) } else { None })
        .collect();
    let m = ca_indices.len();
    if m == 0 || positions.len() != topology.atoms.len() {
        return (0.0, 0.0, 100.0);
    }
    if m < 4 {
        return (0.0, 0.0, 100.0);
    }

    let mut n_pos: Vec<Option<[f32; 3]>> = vec![None; m];
    let mut c_pos: Vec<Option<[f32; 3]>> = vec![None; m];
    for (k, &ca_idx) in ca_indices.iter().enumerate() {
        let ca_atom = &topology.atoms[ca_idx];
        let lo = ca_idx.saturating_sub(4);
        let hi = (ca_idx + 5).min(topology.atoms.len());
        for a_idx in lo..hi {
            let a = &topology.atoms[a_idx];
            if a.chain_id == ca_atom.chain_id && a.res_seq == ca_atom.res_seq {
                if a.name == "N" {
                    n_pos[k] = Some(positions[a_idx]);
                } else if a.name == "C" {
                    c_pos[k] = Some(positions[a_idx]);
                }
            }
        }
    }

    let mut raw = vec![BackboneSsClass::Coil; m];
    for k in 0..m {
        let ca_k = positions[ca_indices[k]];
        let phi = if k > 0 {
            match (c_pos[k - 1], n_pos[k], c_pos[k]) {
                (Some(pc), Some(nk), Some(ck)) => dihedral_deg(pc, nk, ca_k, ck),
                _ => None,
            }
        } else {
            None
        };
        let psi = if k + 1 < m {
            match (n_pos[k], c_pos[k], n_pos[k + 1]) {
                (Some(nk), Some(ck), Some(nn)) => dihedral_deg(nk, ca_k, ck, nn),
                _ => None,
            }
        } else {
            None
        };

        let d_i_i2 = if k + 2 < m {
            Some(dist3_f32(ca_k, positions[ca_indices[k + 2]]))
        } else if k >= 2 {
            Some(dist3_f32(positions[ca_indices[k - 2]], ca_k))
        } else {
            None
        };
        let d_i_i3 = if k + 3 < m {
            Some(dist3_f32(ca_k, positions[ca_indices[k + 3]]))
        } else if k >= 3 {
            Some(dist3_f32(positions[ca_indices[k - 3]], ca_k))
        } else {
            None
        };
        let ca_tau = if k >= 1 && k + 2 < m {
            dihedral_deg(
                positions[ca_indices[k - 1]],
                ca_k,
                positions[ca_indices[k + 1]],
                positions[ca_indices[k + 2]],
            )
        } else {
            None
        };

        let rama_helix = matches!(
            (phi, psi),
            (Some(ph), Some(ps)) if (-115.0..=-25.0).contains(&ph) && (-80.0..=-5.0).contains(&ps)
        );
        let geom_helix = matches!(
            (d_i_i2, d_i_i3, ca_tau),
            (Some(d2), Some(d3), Some(tau))
                if (4.5..=6.3).contains(&d2)
                    && (4.3..=6.5).contains(&d3)
                    && (10.0..=95.0).contains(&tau)
        );
        let helix_compact = d_i_i3.map(|d3| d3 < 6.8).unwrap_or(true);
        if geom_helix || (rama_helix && helix_compact) {
            raw[k] = BackboneSsClass::Helix;
            continue;
        }

        let has_beta_partner = (0..m).any(|other| {
            other.abs_diff(k) >= 4
                && dist3_f32(ca_k, positions[ca_indices[other]]) <= 6.2
        });
        let rama_beta = matches!(
            (phi, psi),
            (Some(ph), Some(ps)) if (-175.0..=-60.0).contains(&ph) && (75.0..=175.0).contains(&ps)
        );
        let geom_beta = d_i_i2.map(|d2| (5.9..=7.4).contains(&d2)).unwrap_or(false)
            && d_i_i3.map(|d3| d3 >= 8.2).unwrap_or(true);
        if (rama_beta || geom_beta) && has_beta_partner {
            raw[k] = BackboneSsClass::Sheet;
        }
    }

    let mut smooth = raw.clone();
    let mut i = 0;
    while i < m {
        let cls = raw[i];
        let mut j = i + 1;
        while j < m && raw[j] == cls {
            j += 1;
        }
        let run_len = j - i;
        if (cls == BackboneSsClass::Helix && run_len < 3)
            || (cls == BackboneSsClass::Sheet && run_len < 2)
        {
            for item in &mut smooth[i..j] {
                *item = BackboneSsClass::Coil;
            }
        }
        i = j;
    }

    let mut helix = 0usize;
    let mut sheet = 0usize;
    let mut coil = 0usize;
    for cls in smooth {
        match cls {
            BackboneSsClass::Helix => helix += 1,
            BackboneSsClass::Sheet => sheet += 1,
            BackboneSsClass::Coil => coil += 1,
        }
    }
    let denom = m as f64;
    (
        (helix as f64) * 100.0 / denom,
        (sheet as f64) * 100.0 / denom,
        (coil as f64) * 100.0 / denom,
    )
}

/// Computes per-macrostate and ensemble native-contact fraction (`Q`), backbone secondary-structure
/// percentages (`Helix/Sheet/Coil`), and intra-macrostate conformational spread.
pub fn compute_macrostate_structural_audit(
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> MsmStructuralAudit {
    if frames.is_empty() {
        return MsmStructuralAudit {
            project_name: manifest.name.clone(),
            residue_count: manifest.residue_count,
            native_reference_frame_idx: 0,
            native_contact_pair_count: 0,
            ensemble_mean_q_native: 0.0,
            ensemble_mean_helix_pct: 0.0,
            ensemble_mean_sheet_pct: 0.0,
            ensemble_mean_coil_pct: 100.0,
            macrostates: Vec::new(),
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

    let native_pairs =
        native_ca_contact_pairs(topology, &frames[native_ref_idx].positions_angstrom, 8.5);
    let native_pair_count = native_pairs.len();

    let mut frame_q = Vec::with_capacity(frames.len());
    let mut frame_ss = Vec::with_capacity(frames.len());
    for f in frames {
        let q = if native_pairs.is_empty() {
            1.0
        } else {
            fraction_native_contacts(&native_pairs, &f.positions_angstrom, 8.8)
        };
        frame_q.push(q);
        frame_ss.push(classify_backbone_ss_fractions(topology, &f.positions_angstrom));
    }

    let inv_n = 1.0 / (frames.len() as f64);
    let ensemble_mean_q = frame_q.iter().sum::<f64>() * inv_n;
    let ensemble_mean_helix = frame_ss.iter().map(|s| s.0).sum::<f64>() * inv_n;
    let ensemble_mean_sheet = frame_ss.iter().map(|s| s.1).sum::<f64>() * inv_n;
    let ensemble_mean_coil = frame_ss.iter().map(|s| s.2).sum::<f64>() * inv_n;

    let mut macrostates = Vec::with_capacity(msm.macrostates.len());
    for mac in &msm.macrostates {
        let mut member_frames = Vec::new();
        for (f_idx, &orig_micro) in clustering.frame_assignments.iter().enumerate() {
            if let Some(Some(act_micro)) = msm.orig_to_active.get(orig_micro) {
                if msm.microstate_to_macrostate.get(*act_micro).copied() == Some(mac.macro_id) {
                    member_frames.push(f_idx);
                }
            }
        }
        if member_frames.is_empty() {
            member_frames.push(
                mac.representative_frame_idx
                    .min(frames.len().saturating_sub(1)),
            );
        }

        let cnt = member_frames.len() as f64;
        let mut sum_q = 0.0;
        let mut min_q = f64::INFINITY;
        let mut max_q = f64::NEG_INFINITY;
        let mut sum_h = 0.0;
        let mut sum_e = 0.0;
        let mut sum_c = 0.0;
        let mut sum_rg = 0.0;
        let mut sum_sasa = 0.0;
        let mut sum_pot = 0.0;
        let mut sum_intra_rmsd = 0.0;

        let rep_idx = mac
            .representative_frame_idx
            .min(frames.len().saturating_sub(1));
        let rep_pos = &frames[rep_idx].positions_angstrom;

        for &f_idx in &member_frames {
            let q = frame_q[f_idx];
            sum_q += q;
            min_q = min_q.min(q);
            max_q = max_q.max(q);
            let (h, e, c) = frame_ss[f_idx];
            sum_h += h;
            sum_e += e;
            sum_c += c;
            let f = &frames[f_idx];
            sum_rg += f.rg_angstrom;
            sum_sasa += f.sasa_angstrom2;
            sum_pot += f.potential_energy_kcal;
            if f_idx != rep_idx {
                sum_intra_rmsd += compute_ca_rmsd(topology, rep_pos, &f.positions_angstrom);
            }
        }
        let rmsd_denom = (member_frames.len().saturating_sub(1)).max(1) as f64;

        macrostates.push(MacrostateStructuralMetrics {
            macro_id: mac.macro_id,
            biophysical_label: mac.biophysical_label.clone(),
            frame_count: member_frames.len(),
            stationary_population: mac.stationary_population,
            free_energy_kcal: mac.free_energy_kcal,
            mean_q_native: sum_q / cnt,
            min_q_native: if min_q.is_finite() { min_q } else { 0.0 },
            max_q_native: if max_q.is_finite() { max_q } else { 0.0 },
            rep_q_native: frame_q[rep_idx],
            helix_pct: sum_h / cnt,
            sheet_pct: sum_e / cnt,
            coil_pct: sum_c / cnt,
            mean_intra_rmsd_ang: sum_intra_rmsd / rmsd_denom,
            mean_rg_ang: sum_rg / cnt,
            mean_sasa_ang2: sum_sasa / cnt,
            mean_potential_kcal: sum_pot / cnt,
            mean_committor: mac.mean_committor,
        });
    }

    MsmStructuralAudit {
        project_name: manifest.name.clone(),
        residue_count: manifest.residue_count,
        native_reference_frame_idx: native_ref_idx,
        native_contact_pair_count: native_pair_count,
        ensemble_mean_q_native: ensemble_mean_q,
        ensemble_mean_helix_pct: ensemble_mean_helix,
        ensemble_mean_sheet_pct: ensemble_mean_sheet,
        ensemble_mean_coil_pct: ensemble_mean_coil,
        macrostates,
    }
}

/// Formats [`MsmStructuralAudit`] as deterministic JSON.
pub fn format_structural_audit_json(audit: &MsmStructuralAudit) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "{{");
    let _ = writeln!(
        out,
        "  \"schema_version\": \"beofold-msm-structural-audit/v1\","
    );
    let _ = writeln!(out, "  \"project_name\": \"{}\",", audit.project_name);
    let _ = writeln!(out, "  \"residue_count\": {},", audit.residue_count);
    let _ = writeln!(
        out,
        "  \"native_reference_frame_idx\": {},",
        audit.native_reference_frame_idx
    );
    let _ = writeln!(
        out,
        "  \"native_contact_pair_count\": {},",
        audit.native_contact_pair_count
    );
    let _ = writeln!(
        out,
        "  \"ensemble_mean_q_native\": {:.6},",
        audit.ensemble_mean_q_native
    );
    let _ = writeln!(
        out,
        "  \"ensemble_mean_helix_pct\": {:.3},",
        audit.ensemble_mean_helix_pct
    );
    let _ = writeln!(
        out,
        "  \"ensemble_mean_sheet_pct\": {:.3},",
        audit.ensemble_mean_sheet_pct
    );
    let _ = writeln!(
        out,
        "  \"ensemble_mean_coil_pct\": {:.3},",
        audit.ensemble_mean_coil_pct
    );
    let _ = writeln!(out, "  \"macrostates\": [");
    let n = audit.macrostates.len();
    for (idx, m) in audit.macrostates.iter().enumerate() {
        let comma = if idx + 1 < n { "," } else { "" };
        let _ = writeln!(
            out,
            "    {{\"macro_id\": {}, \"biophysical_label\": \"{}\", \"frame_count\": {}, \"stationary_population\": {:.6}, \"free_energy_kcal\": {:.4}, \"mean_q_native\": {:.6}, \"min_q_native\": {:.6}, \"max_q_native\": {:.6}, \"rep_q_native\": {:.6}, \"helix_pct\": {:.3}, \"sheet_pct\": {:.3}, \"coil_pct\": {:.3}, \"mean_intra_rmsd_ang\": {:.4}, \"mean_rg_ang\": {:.4}, \"mean_sasa_ang2\": {:.3}, \"mean_potential_kcal\": {:.4}, \"mean_committor\": {:.6}}}{}",
            m.macro_id,
            m.biophysical_label,
            m.frame_count,
            m.stationary_population,
            m.free_energy_kcal,
            m.mean_q_native,
            m.min_q_native,
            m.max_q_native,
            m.rep_q_native,
            m.helix_pct,
            m.sheet_pct,
            m.coil_pct,
            m.mean_intra_rmsd_ang,
            m.mean_rg_ang,
            m.mean_sasa_ang2,
            m.mean_potential_kcal,
            m.mean_committor,
            comma
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

/// Formats [`MsmStructuralAudit`] as a tidy CSV table.
pub fn format_structural_audit_csv(audit: &MsmStructuralAudit) -> String {
    let mut out = String::from(
        "macro_id,biophysical_label,frame_count,stationary_population,free_energy_kcal,mean_q_native,min_q_native,max_q_native,rep_q_native,helix_pct,sheet_pct,coil_pct,mean_intra_rmsd_ang,mean_rg_ang,mean_sasa_ang2,mean_potential_kcal,mean_committor\n",
    );
    for m in &audit.macrostates {
        let _ = writeln!(
            out,
            "{},{},{},{:.6},{:.4},{:.6},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3},{:.4},{:.4},{:.3},{:.4},{:.6}",
            m.macro_id,
            m.biophysical_label,
            m.frame_count,
            m.stationary_population,
            m.free_energy_kcal,
            m.mean_q_native,
            m.min_q_native,
            m.max_q_native,
            m.rep_q_native,
            m.helix_pct,
            m.sheet_pct,
            m.coil_pct,
            m.mean_intra_rmsd_ang,
            m.mean_rg_ang,
            m.mean_sasa_ang2,
            m.mean_potential_kcal,
            m.mean_committor,
        );
    }
    out
}

/// Writes `structural_audit.json` and `structural_audit.csv` into `out_dir`.
pub fn export_macrostate_structural_audit(
    out_dir: &Path,
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
    clustering: &MicrostateClustering,
    msm: &ReversibleMsmModel,
) -> Result<(PathBuf, PathBuf, MsmStructuralAudit), MsmError> {
    fs::create_dir_all(out_dir)?;
    let audit = compute_macrostate_structural_audit(manifest, topology, frames, clustering, msm);

    let json_path = out_dir.join("structural_audit.json");
    let mut jw = BufWriter::new(File::create(&json_path)?);
    jw.write_all(format_structural_audit_json(&audit).as_bytes())?;
    jw.flush()?;

    let csv_path = out_dir.join("structural_audit.csv");
    let mut cw = BufWriter::new(File::create(&csv_path)?);
    cw.write_all(format_structural_audit_csv(&audit).as_bytes())?;
    cw.flush()?;

    Ok((json_path, csv_path, audit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clustering::{cluster_conformations_kmedoids, compute_pairwise_rmsd_matrix};
    use crate::transition::estimate_reversible_msm;
    use fold_proto::WorkUnitId;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn structural_audit_computes_native_contacts_ss_fractions_and_exports() {
        let (topo, base) = ProteinTopology::build_trp_cage_seed();
        let mut frames = Vec::new();
        for run in 0..2u32 {
            for step in 0..10u32 {
                let mut pos = base.clone();
                let shift = ((step as f32) - 4.0).abs() * 0.45 + (run as f32) * 0.25;
                for (ai, p) in pos.iter_mut().enumerate() {
                    p[0] += (ai as f32) * 0.04 * shift;
                }
                frames.push(ConformationalFrame {
                    frame_idx: frames.len(),
                    wu_id: WorkUnitId::new(1, run, 0, step),
                    chain_step: step,
                    checkpoint_blake3: [0u8; 32],
                    temperature_kelvin: 300.0,
                    potential_energy_kcal: -40.0 + (shift as f64) * 2.5,
                    rg_angstrom: 7.0 + (shift as f64) * 0.5,
                    sasa_angstrom2: 1400.0,
                    rmsd_to_seed_ang: shift as f64,
                    rmsd_to_lowest_energy_ang: shift as f64,
                    positions_angstrom: pos,
                });
            }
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
            dt_fs: 1.5,
            friction_per_ps: 1.0,
            steps_per_gen: 100,
            num_clones_per_run: 1,
            max_generations: 10,
        };
        let rmsd = compute_pairwise_rmsd_matrix(&topo, &frames);
        let clust = cluster_conformations_kmedoids(&frames, &rmsd, 4, None);
        let msm = estimate_reversible_msm(&frames, &clust, 1, 0.5, 300.0, 2)
            .expect("estimate MSM");

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp =
            std::env::temp_dir().join(format!("beofold_struct_{}_{}", std::process::id(), nanos));
        let (json_path, csv_path, audit) =
            export_macrostate_structural_audit(&tmp, &manifest, &topo, &frames, &clust, &msm)
                .expect("export structural audit");

        assert!(audit.native_contact_pair_count > 0);
        assert!((0.0..=1.0).contains(&audit.ensemble_mean_q_native));
        let ss_sum = audit.ensemble_mean_helix_pct
            + audit.ensemble_mean_sheet_pct
            + audit.ensemble_mean_coil_pct;
        assert!((ss_sum - 100.0).abs() < 1e-4, "SS sum was {ss_sum}");
        assert!(!audit.macrostates.is_empty());
        for m in &audit.macrostates {
            assert!((0.0..=1.0).contains(&m.mean_q_native));
            assert!(m.mean_intra_rmsd_ang >= 0.0);
        }

        let json_txt = fs::read_to_string(&json_path).expect("read structural_audit.json");
        assert!(json_txt.contains("\"schema_version\": \"beofold-msm-structural-audit/v1\""));
        let csv_txt = fs::read_to_string(&csv_path).expect("read structural_audit.csv");
        assert!(csv_txt.starts_with("macro_id,biophysical_label,frame_count,"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
