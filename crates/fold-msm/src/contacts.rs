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

//! Plaxco et al. (1998) Contact Order (`ACO` / `RCO`), ensemble native/non-native C-alpha
//! contact probability maps, and Horn-quaternion superimposed Dynamic Cross-Correlation
//! Matrix (`DCCM`) allosteric coupling analysis.

use crate::clustering::{ConformationalFrame, MsmError};
use crate::rmsf::horn_align_coords;
use fold_physics::{native_ca_contact_pairs, ProteinTopology};
use fold_proto::ProjectManifest;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Summary of a correlated or anti-correlated non-local residue pair (`|i - j| >= 3`).
#[derive(Debug, Clone)]
pub struct ResidueCouplingPair {
    pub res_i: usize,
    pub res_j: usize,
    pub label_i: String,
    pub label_j: String,
    pub seq_separation: usize,
    /// Dynamic cross-correlation coefficient `C_ij` in `[-1.0, 1.0]`.
    pub dccm: f64,
    /// Ensemble contact probability `P(d_ij <= 8.0 A)` in `[0.0, 1.0]`.
    pub contact_probability: f64,
    pub is_native_contact: bool,
}

/// Per-residue contact degree and allosteric DCCM coupling strength.
#[derive(Debug, Clone)]
pub struct ResidueCouplingNode {
    pub residue_index: usize,
    pub label: String,
    pub native_degree: usize,
    pub non_native_contact_sum: f64,
    /// Mean `|C_ij|` over all non-local partners (`|i - j| >= 3`).
    pub mean_abs_dccm: f64,
    /// Sum of `|C_ij|` over non-local partners (`|i - j| >= 3`), ranking allosteric hubs.
    pub allosteric_coupling_strength: f64,
}

/// Complete Contact Order, Contact Map & DCCM Allosteric Coupling Audit.
#[derive(Debug, Clone)]
pub struct MsmContactCouplingAudit {
    pub project_name: String,
    pub residue_count: usize,
    pub frame_count: usize,
    pub native_contact_count: usize,
    /// Plaxco et al. (1998) Absolute Contact Order (`ACO = mean(|i - j|)` over native contacts).
    pub absolute_contact_order: f64,
    /// Plaxco et al. (1998) Relative Contact Order (`RCO = ACO / N_res`).
    pub relative_contact_order: f64,
    /// Mean ensemble formation probability of native contacts (`[0.0, 1.0]`).
    pub mean_native_contact_prob: f64,
    /// Count of non-native non-local pairs (`|i - j| >= 3`) with contact probability `>= 0.20`.
    pub persistent_non_native_pairs: usize,
    /// Mean `|C_ij|` across all unique non-local pairs (`|i - j| >= 3`).
    pub mean_abs_nonlocal_dccm: f64,
    /// Highest-centrality allosteric hub residue label.
    pub top_allosteric_hub: String,
    pub top_positive_pairs: Vec<ResidueCouplingPair>,
    pub top_negative_pairs: Vec<ResidueCouplingPair>,
    pub residue_nodes: Vec<ResidueCouplingNode>,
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

/// Computes Plaxco `ACO`/`RCO`, native/non-native C-alpha contact probabilities, and the
/// Horn-quaternion superimposed Dynamic Cross-Correlation Matrix (`DCCM`) across `frames`.
pub fn compute_contact_coupling_audit(
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
) -> MsmContactCouplingAudit {
    let ca_indices: Vec<usize> = topology
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| if a.is_ca { Some(idx) } else { None })
        .collect();
    let n_res = ca_indices.len();
    if n_res == 0 || frames.is_empty() {
        return MsmContactCouplingAudit {
            project_name: manifest.name.clone(),
            residue_count: n_res,
            frame_count: frames.len(),
            native_contact_count: 0,
            absolute_contact_order: 0.0,
            relative_contact_order: 0.0,
            mean_native_contact_prob: 0.0,
            persistent_non_native_pairs: 0,
            mean_abs_nonlocal_dccm: 0.0,
            top_allosteric_hub: "N/A".to_string(),
            top_positive_pairs: Vec::new(),
            top_negative_pairs: Vec::new(),
            residue_nodes: Vec::new(),
        };
    }

    let labels: Vec<String> = ca_indices
        .iter()
        .enumerate()
        .map(|(i, &atom_idx)| residue_label(topology, atom_idx, i))
        .collect();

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

    // Map atom_idx -> ca ordinal (0..n_res)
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
    let mut native_set: HashSet<(usize, usize)> = HashSet::with_capacity(native_pairs.len());
    let mut native_degree = vec![0usize; n_res];
    let mut sep_sum = 0.0f64;
    for &(ai, aj) in &native_pairs {
        let (Some(ci), Some(cj)) = (
            atom_to_ca.get(ai).copied().flatten(),
            atom_to_ca.get(aj).copied().flatten(),
        ) else {
            continue;
        };
        if ci != cj {
            let pair = if ci < cj { (ci, cj) } else { (cj, ci) };
            if pair.1 - pair.0 >= 3 && native_set.insert(pair) {
                native_degree[pair.0] += 1;
                native_degree[pair.1] += 1;
                sep_sum += (pair.1 - pair.0) as f64;
            }
        }
    }
    let native_contact_count = native_set.len();
    let absolute_contact_order = if native_contact_count > 0 {
        sep_sum / (native_contact_count as f64)
    } else {
        0.0
    };
    let relative_contact_order = absolute_contact_order / (n_res as f64);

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

    let ref_ca = &ca_coords[native_ref_idx];
    let mut aligned_frames: Vec<Vec<[f64; 3]>> = Vec::with_capacity(frames.len());
    for coords in &ca_coords {
        aligned_frames.push(horn_align_coords(ref_ca, coords));
    }
    let n_frames = aligned_frames.len() as f64;

    // Mean structure after optimal Horn superposition
    let mut mean_pos = vec![[0.0f64; 3]; n_res];
    for aligned in &aligned_frames {
        for (i, p) in aligned.iter().enumerate() {
            mean_pos[i][0] += p[0];
            mean_pos[i][1] += p[1];
            mean_pos[i][2] += p[2];
        }
    }
    for m in &mut mean_pos {
        m[0] /= n_frames;
        m[1] /= n_frames;
        m[2] /= n_frames;
    }

    // Per-residue mean squared displacement <|\Delta r_i|^2>
    let mut msd = vec![0.0f64; n_res];
    for aligned in &aligned_frames {
        for i in 0..n_res {
            let dx = aligned[i][0] - mean_pos[i][0];
            let dy = aligned[i][1] - mean_pos[i][1];
            let dz = aligned[i][2] - mean_pos[i][2];
            msd[i] += dx * dx + dy * dy + dz * dz;
        }
    }
    for v in &mut msd {
        *v /= n_frames;
    }

    // Accumulate pairwise dot products <\Delta r_i . \Delta r_j> and contact counts (cutoff 8.0 A)
    let cutoff2 = 64.0f64;
    let mut dot_sum = vec![0.0f64; n_res * n_res];
    let mut contact_hits = vec![0usize; n_res * n_res];
    for aligned in &aligned_frames {
        for i in 0..n_res {
            let dxi = aligned[i][0] - mean_pos[i][0];
            let dyi = aligned[i][1] - mean_pos[i][1];
            let dzi = aligned[i][2] - mean_pos[i][2];
            let pi = aligned[i];
            for j in (i + 1)..n_res {
                let dxj = aligned[j][0] - mean_pos[j][0];
                let dyj = aligned[j][1] - mean_pos[j][1];
                let dzj = aligned[j][2] - mean_pos[j][2];
                dot_sum[i * n_res + j] += dxi * dxj + dyi * dyj + dzi * dzj;

                let pj = aligned[j];
                let rx = pi[0] - pj[0];
                let ry = pi[1] - pj[1];
                let rz = pi[2] - pj[2];
                if rx * rx + ry * ry + rz * rz <= cutoff2 {
                    contact_hits[i * n_res + j] += 1;
                }
            }
        }
    }

    let mut nonlocal_pairs: Vec<ResidueCouplingPair> = Vec::new();
    let mut native_prob_sum = 0.0f64;
    let mut persistent_non_native_pairs = 0usize;
    let mut abs_dccm_sum = 0.0f64;
    let mut nonlocal_count = 0usize;
    let mut node_abs_dccm_sum = vec![0.0f64; n_res];
    let mut node_nonlocal_deg = vec![0usize; n_res];
    let mut node_non_native_sum = vec![0.0f64; n_res];

    for i in 0..n_res {
        for j in (i + 3)..n_res {
            let idx = i * n_res + j;
            let denom = (msd[i] * msd[j]).sqrt();
            let dccm = if denom > 1e-12 {
                ((dot_sum[idx] / n_frames) / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let prob = (contact_hits[idx] as f64) / n_frames;
            let is_native = native_set.contains(&(i, j));

            if is_native {
                native_prob_sum += prob;
            } else if prob >= 0.20 {
                persistent_non_native_pairs += 1;
            }
            if !is_native {
                node_non_native_sum[i] += prob;
                node_non_native_sum[j] += prob;
            }

            let abs_c = dccm.abs();
            abs_dccm_sum += abs_c;
            nonlocal_count += 1;
            node_abs_dccm_sum[i] += abs_c;
            node_abs_dccm_sum[j] += abs_c;
            node_nonlocal_deg[i] += 1;
            node_nonlocal_deg[j] += 1;

            nonlocal_pairs.push(ResidueCouplingPair {
                res_i: i,
                res_j: j,
                label_i: labels[i].clone(),
                label_j: labels[j].clone(),
                seq_separation: j - i,
                dccm,
                contact_probability: prob,
                is_native_contact: is_native,
            });
        }
    }

    let mean_native_contact_prob = if native_contact_count > 0 {
        native_prob_sum / (native_contact_count as f64)
    } else {
        0.0
    };
    let mean_abs_nonlocal_dccm = if nonlocal_count > 0 {
        abs_dccm_sum / (nonlocal_count as f64)
    } else {
        0.0
    };

    let mut pos_pairs = nonlocal_pairs.clone();
    pos_pairs.sort_by(|a, b| b.dccm.total_cmp(&a.dccm));
    pos_pairs.truncate(8);

    let mut neg_pairs = nonlocal_pairs;
    neg_pairs.sort_by(|a, b| a.dccm.total_cmp(&b.dccm));
    neg_pairs.truncate(8);

    let mut residue_nodes: Vec<ResidueCouplingNode> = (0..n_res)
        .map(|i| {
            let deg = node_nonlocal_deg[i];
            ResidueCouplingNode {
                residue_index: i,
                label: labels[i].clone(),
                native_degree: native_degree[i],
                non_native_contact_sum: node_non_native_sum[i],
                mean_abs_dccm: if deg > 0 {
                    node_abs_dccm_sum[i] / (deg as f64)
                } else {
                    0.0
                },
                allosteric_coupling_strength: node_abs_dccm_sum[i],
            }
        })
        .collect();

    let top_allosteric_hub = residue_nodes
        .iter()
        .max_by(|a, b| {
            a.allosteric_coupling_strength
                .total_cmp(&b.allosteric_coupling_strength)
        })
        .map(|n| n.label.clone())
        .unwrap_or_else(|| "N/A".to_string());

    residue_nodes.sort_by_key(|n| n.residue_index);

    MsmContactCouplingAudit {
        project_name: manifest.name.clone(),
        residue_count: n_res,
        frame_count: frames.len(),
        native_contact_count,
        absolute_contact_order,
        relative_contact_order,
        mean_native_contact_prob,
        persistent_non_native_pairs,
        mean_abs_nonlocal_dccm,
        top_allosteric_hub,
        top_positive_pairs: pos_pairs,
        top_negative_pairs: neg_pairs,
        residue_nodes,
    }
}

pub fn format_contact_coupling_json(audit: &MsmContactCouplingAudit) -> String {
    let mut s = String::with_capacity(2048);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"project_name\": \"{}\",", json_escape(&audit.project_name));
    let _ = writeln!(s, "  \"residue_count\": {},", audit.residue_count);
    let _ = writeln!(s, "  \"frame_count\": {},", audit.frame_count);
    let _ = writeln!(s, "  \"native_contact_count\": {},", audit.native_contact_count);
    let _ = writeln!(s, "  \"absolute_contact_order\": {:.6},", audit.absolute_contact_order);
    let _ = writeln!(s, "  \"relative_contact_order\": {:.6},", audit.relative_contact_order);
    let _ = writeln!(s, "  \"mean_native_contact_prob\": {:.6},", audit.mean_native_contact_prob);
    let _ = writeln!(s, "  \"persistent_non_native_pairs\": {},", audit.persistent_non_native_pairs);
    let _ = writeln!(s, "  \"mean_abs_nonlocal_dccm\": {:.6},", audit.mean_abs_nonlocal_dccm);
    let _ = writeln!(s, "  \"top_allosteric_hub\": \"{}\",", json_escape(&audit.top_allosteric_hub));
    let _ = writeln!(s, "  \"top_positive_pairs\": [");
    for (idx, p) in audit.top_positive_pairs.iter().enumerate() {
        let comma = if idx + 1 < audit.top_positive_pairs.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"res_i\": {}, \"res_j\": {}, \"label_i\": \"{}\", \"label_j\": \"{}\", \"seq_separation\": {}, \"dccm\": {:.6}, \"contact_probability\": {:.6}, \"is_native_contact\": {}}}{}",
            p.res_i, p.res_j, json_escape(&p.label_i), json_escape(&p.label_j), p.seq_separation, p.dccm, p.contact_probability, p.is_native_contact, comma
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"top_negative_pairs\": [");
    for (idx, p) in audit.top_negative_pairs.iter().enumerate() {
        let comma = if idx + 1 < audit.top_negative_pairs.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"res_i\": {}, \"res_j\": {}, \"label_i\": \"{}\", \"label_j\": \"{}\", \"seq_separation\": {}, \"dccm\": {:.6}, \"contact_probability\": {:.6}, \"is_native_contact\": {}}}{}",
            p.res_i, p.res_j, json_escape(&p.label_i), json_escape(&p.label_j), p.seq_separation, p.dccm, p.contact_probability, p.is_native_contact, comma
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"residue_nodes\": [");
    for (idx, n) in audit.residue_nodes.iter().enumerate() {
        let comma = if idx + 1 < audit.residue_nodes.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"residue_index\": {}, \"label\": \"{}\", \"native_degree\": {}, \"non_native_contact_sum\": {:.6}, \"mean_abs_dccm\": {:.6}, \"allosteric_coupling_strength\": {:.6}}}{}",
            n.residue_index, json_escape(&n.label), n.native_degree, n.non_native_contact_sum, n.mean_abs_dccm, n.allosteric_coupling_strength, comma
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

pub fn format_contact_coupling_csv(audit: &MsmContactCouplingAudit) -> String {
    let mut s = String::from(
        "residue_index,label,native_degree,non_native_contact_sum,mean_abs_dccm,allosteric_coupling_strength,rco,mean_native_contact_prob\n",
    );
    for n in &audit.residue_nodes {
        let _ = writeln!(
            s,
            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6}",
            n.residue_index,
            n.label,
            n.native_degree,
            n.non_native_contact_sum,
            n.mean_abs_dccm,
            n.allosteric_coupling_strength,
            audit.relative_contact_order,
            audit.mean_native_contact_prob
        );
    }
    s
}

pub fn export_contact_coupling_audit(
    out_dir: &Path,
    manifest: &ProjectManifest,
    topology: &ProteinTopology,
    frames: &[ConformationalFrame],
) -> Result<(PathBuf, PathBuf, MsmContactCouplingAudit), MsmError> {
    fs::create_dir_all(out_dir)?;
    let audit = compute_contact_coupling_audit(manifest, topology, frames);
    let json_path = out_dir.join("contact_coupling.json");
    let csv_path = out_dir.join("contact_coupling.csv");
    {
        let mut f = BufWriter::new(File::create(&json_path)?);
        f.write_all(format_contact_coupling_json(&audit).as_bytes())?;
    }
    {
        let mut f = BufWriter::new(File::create(&csv_path)?);
        f.write_all(format_contact_coupling_csv(&audit).as_bytes())?;
    }
    Ok((json_path, csv_path, audit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fold_proto::WorkUnitId;

    #[test]
    fn contact_order_and_dccm_audit_detects_concerted_and_anticorrelated_motion() {
        let (topo, base_coords) = ProteinTopology::build_trp_cage_seed();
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

        let ca_atoms: Vec<usize> = topo
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(idx, a)| if a.is_ca { Some(idx) } else { None })
            .collect();

        let mut compact_base = base_coords.clone();
        // Arrange C-alpha atoms on a compact 3D helix/hairpin (radius 3.2 A, pitch 1.5 A)
        // so non-local pairs (|i - j| >= 3) form genuine native contacts within 8.0 A.
        for (ord, &atom_idx) in ca_atoms.iter().enumerate() {
            let theta = (ord as f32) * 1.745_329_2; // ~100 deg per residue (alpha-helix)
            let z = (ord as f32) * 1.5;
            compact_base[atom_idx] = [3.2 * theta.cos(), 3.2 * theta.sin(), z];
        }

        let mut frames = Vec::new();
        for g in 0..8u32 {
            let phase = if g % 2 == 0 { 1.0f32 } else { -1.0f32 };
            let mut pos = compact_base.clone();
            // Residues 0 and 5 move in concerted phase; residue 12 moves anti-phase
            pos[ca_atoms[0]][0] += 0.6 * phase;
            pos[ca_atoms[5]][0] += 0.6 * phase;
            pos[ca_atoms[12]][0] -= 0.6 * phase;
            frames.push(ConformationalFrame {
                frame_idx: g as usize,
                wu_id: WorkUnitId::new(1, 0, 0, g),
                chain_step: g,
                checkpoint_blake3: [g as u8; 32],
                temperature_kelvin: 300.0,
                potential_energy_kcal: -25.0 + (g as f64) * 0.25,
                rg_angstrom: 7.2,
                sasa_angstrom2: 1450.0,
                rmsd_to_seed_ang: (g as f64) * 0.08,
                rmsd_to_lowest_energy_ang: (g as f64) * 0.08,
                positions_angstrom: pos,
            });
        }

        let audit = compute_contact_coupling_audit(&manifest, &topo, &frames);
        assert_eq!(audit.residue_count, ca_atoms.len());
        assert_eq!(audit.frame_count, 8);
        assert!(audit.relative_contact_order > 0.0 && audit.relative_contact_order < 1.0);
        assert!(audit.mean_abs_nonlocal_dccm >= 0.0 && audit.mean_abs_nonlocal_dccm <= 1.0);
        assert!(!audit.top_positive_pairs.is_empty());
        assert!(!audit.top_negative_pairs.is_empty());
        assert!(audit.top_positive_pairs[0].dccm > 0.5);
        assert!(audit.top_negative_pairs[0].dccm < -0.3);

        let json = format_contact_coupling_json(&audit);
        assert!(json.contains("\"relative_contact_order\""));
        assert!(json.contains("\"top_allosteric_hub\""));
        let csv = format_contact_coupling_csv(&audit);
        assert_eq!(csv.lines().count(), ca_atoms.len() + 1);
    }
}
