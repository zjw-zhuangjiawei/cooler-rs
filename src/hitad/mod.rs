//! Whole-genome hierarchical domain calling: the TADLib `hitad` pipeline
//! (`tadlib/hitad/genomeLev.py` `Genome` + the hierarchy layer of
//! `tadlib/hitad/chromLev.py`), as run by `scripts/hitad`:
//!
//! 1. [`Genome::new`] loads every non-excluded chromosome of every dataset
//!    (resolution x replicate) as a [`Chrom`] from the balance-corrected
//!    upper-triangle matrix; chromosomes below `min_chrom_size` are excluded
//!    automatically (the CLI `--minimum-chrom-size`);
//! 2. [`Genome::learning`] trains one shared HMM per dataset (Baum-Welch on
//!    the non-zero DI segments of all its chromosomes);
//! 3. [`Genome::call_domains_with_threads`] runs the hierarchical domain
//!    caller per chromosome with a chromosome-local score cache (chromosomes
//!    can run in parallel); this intentionally avoids TADLib Python's mutable
//!    default-cache reuse across chromosomes, so exact domain parity for that
//!    behavior remains unresolved. Replicates are merged through `MultiReps`
//!    in metadata order, and only minimum-resolution results are kept;
//!    [`Genome::call_domains`] is the single-threaded entry point;
//! 4. [`Genome::di_track`] exposes the per-chromosome DI tracks.
//!
//! Not ported: the `bins/DIs` column write-back (the DIs stay in memory,
//! `di_track` reads them out), the pickle caches (everything is in memory)
//! and the `plot` layer.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::cooler::Cooler;
use crate::error::{Error, Result};
use crate::mcool::Mcool;

use crate::domaincaller::aligner::Domain;
use crate::domaincaller::chrom::Chrom;

mod multirep;

/// One dataset row of the hitad metadata file: (resolution, replicate
/// label, path to the `.cool`/`.mcool`).
pub type Dataset = (u64, String, String);
type ChromTasks = BTreeMap<u64, BTreeMap<String, Chrom>>;

/// Default max domain size in bp (`scripts/hitad --maxsize`).
pub const DEFAULT_MAXSIZE: u64 = 4_000_000;
/// Default minimum chromosome size in bp (`--minimum-chrom-size`).
pub const DEFAULT_MIN_CHROM_SIZE: u64 = 1_000_000;

/// Whole-genome hierarchical domain caller with one shared HMM per dataset.
pub struct Genome {
    /// Datasets (resolution, replicate label, path) in metadata order.
    pub datasets: Vec<Dataset>,
    /// Explicitly excluded chromosomes plus the `min_chrom_size` exclusions.
    pub exclude: BTreeSet<String>,
    /// Max domain size in bp (TADLib `maxapart`).
    pub maxsize: u64,
    /// Chromosomes in cooler file order (from the first dataset).
    chrom_order: Vec<String>,
    /// chrom -> resolution -> replicate -> `Chrom`.
    data: BTreeMap<String, ChromTasks>,
    /// (resolution, replicate) -> [(chrom, size)] in cooler order, for
    /// `di_track` (which emits zeros for excluded chromosomes, as the CLI
    /// writes into `bins/DIs`).
    layout: BTreeMap<(u64, String), Vec<(String, u64)>>,
    /// Final consistent domains (chrom, start, end, level) from the minimum
    /// resolution, chromosomes in file order.
    pub results: Vec<Domain>,
}

impl Genome {
    /// `balance` names a `bins` column (e.g. `"weight"`); `"RAW"` in any
    /// case selects raw counts (the CLI `-W RAW`). `exclude` is the explicit
    /// exclusion list; chromosomes with fewer than `min_chrom_size` covered
    /// bp are added to it automatically. `maxsize` is the max domain size.
    pub fn new(
        datasets: &[Dataset],
        balance: Option<&str>,
        exclude: &[&str],
        min_chrom_size: u64,
        maxsize: u64,
    ) -> Result<Self> {
        if datasets.is_empty() {
            return Err(Error::InvalidInput("no datasets given".into()));
        }
        let balance = match balance {
            Some(b) if b.eq_ignore_ascii_case("raw") => None,
            other => other,
        };
        let mut exclude_set: BTreeSet<String> = exclude.iter().map(|s| s.to_string()).collect();

        // Pass 1: chromosome layouts and the min_chrom_size exclusions
        // (union over all datasets, as the CLI builds its exclusion list).
        let mut chrom_order: Vec<String> = Vec::new();
        type Layout = Vec<(String, u64, usize)>;
        let mut layouts: BTreeMap<(u64, String), Layout> = BTreeMap::new();
        for &(res, ref rep, ref path) in datasets {
            let cool = open_dataset(res, path)?;
            let chroms = cool.chroms()?;
            let mut layout = Vec::with_capacity(chroms.len());
            for ch in &chroms {
                // bins covering ch.length at res
                let n = ((ch.length as u64).div_ceil(res)) as usize;
                if (n as u64) * res < min_chrom_size {
                    exclude_set.insert(ch.name.clone());
                }
                layout.push((ch.name.clone(), ch.length as u64, n));
                if !chrom_order.contains(&ch.name) {
                    chrom_order.push(ch.name.clone());
                }
            }
            layouts.insert((res, rep.clone()), layout);
        }

        // Pass 2: load each included chromosome as a `Chrom` (the balanced
        // upper-triangle entries, exactly as TADLib's
        // `triu(matrix(balance=..., sparse=True).fetch(chrom))`).
        let mut data: BTreeMap<String, ChromTasks> = BTreeMap::new();
        for &(res, ref rep, ref path) in datasets {
            let cool = open_dataset(res, path)?;
            let weight = match balance {
                Some(name) => cool.bins_column_f64(name)?.ok_or_else(|| {
                    Error::InvalidInput(format!("no 'bins/{name}' column for balance"))
                })?,
                None => Vec::new(),
            };
            let offsets = cool.chrom_offset()?;
            let layout = &layouts[&(res, rep.clone())];
            for (ci, (name, _size, n)) in layout.iter().enumerate() {
                if exclude_set.contains(name) {
                    continue;
                }
                let first = offsets[ci] as i64;
                let last = first + *n as i64;
                let mut entries = Vec::new();
                for p in cool.pixels_for_bins(first, last)? {
                    let (b1, b2) = (p.bin1_id as usize, p.bin2_id as usize);
                    // drop pixels beyond the chromosome and the lower
                    // triangle, as the CLI does
                    if b2 >= last as usize || b1 > b2 {
                        continue;
                    }
                    let mut v = p.count;
                    if !weight.is_empty() {
                        v *= weight[b1] * weight[b2];
                    }
                    entries.push((b1 - first as usize, b2 - first as usize, v));
                }
                let mut chrom = Chrom::new(name, res, *n, &entries);
                chrom.set_maxapart(maxsize);
                data.entry(name.clone())
                    .or_default()
                    .entry(res)
                    .or_default()
                    .insert(rep.clone(), chrom);
            }
        }

        let layout = layouts
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    v.into_iter().map(|(name, size, _)| (name, size)).collect(),
                )
            })
            .collect();

        Ok(Genome {
            datasets: datasets.to_vec(),
            exclude: exclude_set,
            maxsize,
            chrom_order,
            data,
            layout,
            results: Vec::new(),
        })
    }

    /// TADLib hitad `Genome.learning`: per dataset (resolution x
    /// replicate), one Baum-Welch HMM trained on the concatenated non-zero
    /// DI segments of all its chromosomes, then attached to each of them.
    pub fn learning(&mut self) {
        for &(res, ref rep, _) in &self.datasets {
            let mut seqs = Vec::new();
            for chrom in &self.chrom_order {
                if self.exclude.contains(chrom) {
                    continue;
                }
                let c = self
                    .data
                    .get_mut(chrom)
                    .and_then(|m| m.get_mut(&res))
                    .and_then(|m| m.get_mut(rep))
                    .expect("learning: missing chrom dataset");
                c.compute_di();
                seqs.extend(c.train_data());
            }
            let hmm = Arc::new(Chrom::train_hmm(&seqs));
            for chrom in &self.chrom_order {
                if self.exclude.contains(chrom) {
                    continue;
                }
                self.data
                    .get_mut(chrom)
                    .and_then(|m| m.get_mut(&res))
                    .and_then(|m| m.get_mut(rep))
                    .expect("learning: missing chrom dataset")
                    .set_hmm(Arc::clone(&hmm));
            }
        }
    }

    /// TADLib hitad `Genome.callHierDomain`: hierarchical domain calling on
    /// every chromosome. Each chromosome gets its own private maxCore score
    /// cache shared by its (resolution, replicate) tasks in order; no cache is
    /// shared across chromosomes. Replicates are merged per (chrom,
    /// resolution), and the minimum-resolution results are kept in chromosome
    /// file order. Requires [`Genome::learning`] first. Sets `results`.
    pub fn call_domains(&mut self) -> Result<()> {
        self.call_domains_with_threads(1)
    }

    /// Run every (resolution, replicate) task of one chromosome with a
    /// chromosome-local maxCore score cache, in dataset metadata order.
    fn call_chrom_tasks(by_res: &mut ChromTasks, task_order: &[(u64, String)]) {
        let mut score_cache = BTreeMap::new();
        for (res, rep) in task_order {
            if let Some(chrom) = by_res.get_mut(res).and_then(|by_rep| by_rep.get_mut(rep)) {
                chrom.call_hier_domain_with_cache(&mut score_cache);
            }
        }
    }

    /// TADLib hitad `Genome.callHierDomain` with up to `threads` worker
    /// threads. Chromosomes are independent; the result does not depend on
    /// the thread count.
    pub fn call_domains_with_threads(&mut self, threads: usize) -> Result<()> {
        let threads = threads.max(1);
        let task_order = dataset_order(&self.datasets);
        let pool = if threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| {
                        Error::InvalidInput(format!("could not create HiTAD worker pool: {e}"))
                    })?,
            )
        } else {
            None
        };
        let mut data = std::mem::take(&mut self.data);
        let mut groups: Vec<(String, ChromTasks)> = self
            .chrom_order
            .iter()
            .filter_map(|chrom| data.remove(chrom).map(|by_res| (chrom.clone(), by_res)))
            .collect();

        if let Some(pool) = pool {
            use rayon::prelude::*;
            pool.install(|| {
                groups
                    .par_iter_mut()
                    .for_each(|(_, by_res)| Self::call_chrom_tasks(by_res, &task_order));
            });
        } else {
            for (_, by_res) in groups.iter_mut() {
                Self::call_chrom_tasks(by_res, &task_order);
            }
        }

        for (chrom, by_res) in groups {
            data.insert(chrom, by_res);
        }
        self.data = data;

        let mut results = Vec::new();
        for chrom in &self.chrom_order {
            let Some(by_res) = self.data.get(chrom) else {
                continue;
            };
            let mut min: Option<(u64, Vec<Domain>)> = None;
            for (&res, reps) in by_res {
                let order = replicate_order(&task_order, res);
                let merged = multi_reps(chrom, res, reps, &order);
                if min.as_ref().is_none_or(|(r, _)| res < *r) {
                    min = Some((res, merged));
                }
            }
            if let Some((_, merged)) = min {
                results.extend(merged);
            }
        }
        self.results = results;
        Ok(())
    }

    /// DI track rows (chrom, start, end, DI) for one dataset in cooler
    /// chromosome order, zeros for excluded chromosomes — mirrors what the
    /// hitad CLI writes into the `bins/DIs` column of the cool (that
    /// write-back is not ported; the tracks are exposed here instead).
    /// Requires [`Genome::call_domains`] first.
    pub fn di_track(&self, res: u64, rep: &str) -> Vec<(String, u64, u64, f64)> {
        let empty = Vec::new();
        let layout = self.layout.get(&(res, rep.to_string())).unwrap_or(&empty);
        let mut out = Vec::new();
        for (name, size) in layout {
            let chrom = self
                .data
                .get(name)
                .and_then(|m| m.get(&res))
                .and_then(|m| m.get(rep));
            if let Some(chrom) = chrom {
                for (i, &di) in chrom.dis.iter().enumerate() {
                    let start = i as u64 * res;
                    let end = ((i as u64 + 1) * res).min(*size);
                    out.push((name.clone(), start, end, di));
                }
            } else {
                // excluded chromosome: zeros, as the CLI writes
                let n = (size.div_ceil(res)) as usize;
                for i in 0..n {
                    let start = i as u64 * res;
                    let end = ((i as u64 + 1) * res).min(*size);
                    out.push((name.clone(), start, end, 0.0));
                }
            }
        }
        out
    }
}

/// Unique (resolution, replicate) tasks in metadata order. Ordered maps are
/// used for lookup, but must not reorder either cached scoring or consensus.
fn dataset_order(datasets: &[Dataset]) -> Vec<(u64, String)> {
    let mut seen = BTreeSet::new();
    let mut order = Vec::new();
    for (res, rep, _) in datasets {
        if seen.insert((*res, rep.clone())) {
            order.push((*res, rep.clone()));
        }
    }
    order
}

fn replicate_order(task_order: &[(u64, String)], res: u64) -> Vec<String> {
    task_order
        .iter()
        .filter(|(task_res, _)| *task_res == res)
        .map(|(_, rep)| rep.clone())
        .collect()
}

/// TADLib hitad `MultiReps.callDomain`.
fn multi_reps(
    chrom: &str,
    res: u64,
    reps: &BTreeMap<String, Chrom>,
    order: &[String],
) -> Vec<Domain> {
    multirep::call_domain(chrom, res, reps, order)
}

/// Open the `.cool`/`.mcool` of one dataset row at `res` (a `.mcool` needs
/// the dataset's resolution to select the cooler).
fn open_dataset(res: u64, path: &str) -> Result<Cooler> {
    // Cooler URIs may name a resolution group (path.mcool::resolutions/5000).
    let path = path.split("::").next().unwrap_or(path);
    if path.ends_with(".mcool") {
        let mcool = Mcool::open(path)?;
        mcool.cooler(res)
    } else if path.ends_with(".cool") {
        Cooler::open_any(path)
    } else {
        Err(Error::InvalidInput(format!(
            "dataset path must be a .cool or .mcool file: {path}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::{dataset_order, replicate_order, Dataset};

    #[test]
    fn dataset_order_preserves_metadata_order_and_deduplicates_tasks() {
        let datasets: Vec<Dataset> = vec![
            (5_000, "rep-b".into(), "b.cool".into()),
            (5_000, "rep-a".into(), "a.cool".into()),
            (10_000, "rep-c".into(), "c.cool".into()),
            (5_000, "rep-b".into(), "replacement.cool".into()),
        ];

        let order = dataset_order(&datasets);
        assert_eq!(
            order,
            vec![
                (5_000, "rep-b".to_string()),
                (5_000, "rep-a".to_string()),
                (10_000, "rep-c".to_string()),
            ]
        );
        assert_eq!(
            replicate_order(&order, 5_000),
            vec!["rep-b".to_string(), "rep-a".to_string()]
        );
    }
}
